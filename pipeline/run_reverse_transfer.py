#!/usr/bin/env python3
"""
pipeline/run_reverse_transfer.py — Reverse cross-library label transfer (SS -> EP, Split S2).

Tests whether the cross-library transfer conclusions on RamR Split S1 (EP-PCR -> SS)
hold symmetrically in the reverse direction (Site-Saturation -> EP-PCR, Split S2-REV-01):
  - Constructs a cluster-disjoint frozen EP test set (~30% of EP tau_J=0.7 clusters,
    >= 96 true positives) and held-back EP budget pool (~70% of EP clusters), while
    removing L0 exact protein duplicates and J_pos >= 0.7 cross-links touching EP_test
    from the SS source pool.
  - Never modifies results/labels.parquet or existing S1 registry files; reads raw
    Supplementary Data 1 CSV and computes the exact same margin_1S-TIQ / usable / posA
    definitions as build_labels.py.
  - Evaluates 50 paired budget draws at b in {0, 20, 100, 500} across five arms:
      Arm_A          (target-only Ridge/kNN/HistGB chosen by 5-fold GroupKFold CV)
      Arm_B          (SS source HistGB(120) + 1D affine recalibration / target HistGB(30))
      T_joint_ridge  (exact sample-weighted Woodbury joint one-hot Ridge over SS U budget)
      T_resid_ridge  (SS source Ridge(alpha=10) + EP residual one-hot Ridge)
      T_resid_histgb (SS source HistGB(120) + EP residual one-hot Ridge)
  - Computes static f_H1(SS_source, EP_test), dynamic budget f_H1(draw, EP_test),
    EP_test positional overlap with SS's 18 saturated sites, and paired t-CIs + 10,000-
    permutation log10 budget-curve area p-values vs Arm_A.

Outputs:
  results/runs/R-REV_TRANSFER_S2.json
  results/runs/R-REV_TRANSFER_S2_per_seed.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr, t as student_t
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import arms as A  # noqa: E402  (sets single-thread BLAS/OpenMP and imports sklearn safely)
from run_transfer_strong import (  # noqa: E402
    JointRidgeSolver,
    fit_residual_ridge,
    git_state,
    paired_summary,
    signed_area_perm,
)

DEFAULT_DMS_CSV = ROOT / "data" / "Supplementary Data 1.DMS results.csv"
RUNS = ROOT / "results" / "runs"
OUT_JSON = RUNS / "R-REV_TRANSFER_S2.json"
OUT_CSV = RUNS / "R-REV_TRANSFER_S2_per_seed.csv"

SPLIT_SEED = 2026
BUDGET_SEED = 20261205
N_SEEDS = 50
BUDGETS = (0, 20, 100, 500)
TAU_J = 0.7
TEST_FRAC = 0.30
WT_LEN = 194
SS_SITES = sorted({60, 64, 67, 86, 89, 93, 104, 107, 111, 121, 124, 125, 135, 138, 139, 143, 144, 152})
SS_COLS_0 = np.array([p - 1 for p in SS_SITES], dtype=np.int64)


def _trim_at_stop(s: str) -> str:
    if not isinstance(s, str):
        return ""
    i = s.find("*")
    return s if i < 0 else s[:i]


def _sparse_pm_194(seqs: list[str], wt_arr: np.ndarray):
    buf = "".join(seqs).encode("ascii")
    arr = np.frombuffer(buf, dtype=np.uint8).reshape(-1, WT_LEN)
    diff = arr != wt_arr[None, :]
    r, c = np.nonzero(diff)
    n = len(seqs)
    ones = np.ones(len(r), dtype=np.float32)
    P = csr_matrix((ones, (r, c)), shape=(n, WT_LEN))
    M = csr_matrix((ones, (r, c * 128 + arr[r, c].astype(np.int64))), shape=(n, WT_LEN * 128))
    sz = np.asarray(diff.sum(axis=1), dtype=np.int32).ravel()
    return P, M, sz


def _near_flags_fast(ref_seqs: list[str], query_seqs: list[str], wt_arr: np.ndarray, chunk: int = 2000) -> np.ndarray:
    """Exact boolean mask: True iff query seq has Hamming distance <= 1 to any same-len ref seq."""
    uniq_ref = list(dict.fromkeys(ref_seqs))
    exact = set(uniq_ref)
    near = np.array([q in exact for q in query_seqs], dtype=bool)
    if near.all() or not uniq_ref:
        return near

    # 1. Exact vectorized matrix Hamming for len == WT_LEN
    ref194 = [s for s in uniq_ref if len(s) == WT_LEN]
    q194_idx = [i for i, q in enumerate(query_seqs) if not near[i] and len(q) == WT_LEN]
    if ref194 and q194_idx:
        Pr, Mr, r_sz = _sparse_pm_194(ref194, wt_arr)
        Pq, Mq, q_sz = _sparse_pm_194([query_seqs[i] for i in q194_idx], wt_arr)
        PrT = Pr.T.tocsr()
        MrT = Mr.T.tocsr()
        r_min = int(r_sz.min())
        min_d = q_sz + r_min
        for s in range(0, len(q194_idx), chunk):
            e = min(s + chunk, len(q194_idx))
            Cp = (Pq[s:e] @ PrT).tocoo()
            if Cp.nnz:
                r, c, vp = Cp.row, Cp.col, Cp.data
                Cm = (Mq[s:e] @ MrT).tocsr()
                vm = np.asarray(Cm[r, c]).ravel()
                d = q_sz[r + s] + r_sz[c] - vp.astype(np.int32) - vm.astype(np.int32)
                np.minimum.at(min_d, r + s, d)
        for pos_i, orig_i in enumerate(q194_idx):
            if min_d[pos_i] <= 1:
                near[orig_i] = True

    # 2. Exact check for any remaining non-WT_LEN queries grouped strictly by sequence length
    ref_by_len: dict[int, list[str]] = defaultdict(list)
    for s in uniq_ref:
        if len(s) != WT_LEN:
            ref_by_len[len(s)].append(s)
    for i, q in enumerate(query_seqs):
        if near[i] or len(q) == WT_LEN:
            continue
        for t in ref_by_len.get(len(q), ()):
            diffs = 0
            for a, b in zip(q, t):
                if a != b:
                    diffs += 1
                    if diffs > 1:
                        break
            if diffs <= 1:
                near[i] = True
                break
    return near


def _pair_edges_jpos(Pa: csr_matrix, Pb: csr_matrix, tau: float, same: bool = False, chunk: int = 1000):
    na = Pa.shape[0]
    a_sz = np.asarray(Pa.sum(axis=1)).ravel()
    b_sz = np.asarray(Pb.sum(axis=1)).ravel()
    PbT = Pb.T.tocsr()
    ii, jj = [], []
    for s in range(0, na, chunk):
        e = min(s + chunk, na)
        C = (Pa[s:e] @ PbT).tocoo()
        if C.nnz == 0:
            continue
        r, c, v = C.row, C.col, C.data
        if same:
            keep = (r + s) < c
            r, c, v = r[keep], c[keep], v[keep]
            if len(r) == 0:
                continue
        union = a_sz[r + s] + b_sz[c] - v
        jp = v / np.maximum(union, 1e-9)
        keep = jp >= tau
        if keep.any():
            ii.append(r[keep] + s)
            jj.append(c[keep])
    if not ii:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    return np.concatenate(ii), np.concatenate(jj)


def _pos_matrix_194(seqs: list[str], wt_arr: np.ndarray) -> csr_matrix:
    buf = "".join(seqs).encode("ascii")
    arr = np.frombuffer(buf, dtype=np.uint8).reshape(-1, WT_LEN)
    diff = arr != wt_arr[None, :]
    r, c = np.nonzero(diff)
    return csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(len(seqs), WT_LEN))


def load_ramr_ss_ep(dms_path: Path) -> pd.DataFrame:
    ligands = ["1-DIQ", "1R-TIQ", "1S-TIQ"]
    primary = "1S-TIQ"
    log2 = math.log10(2.0)
    cols = ["variant", "library", "ramR_amino_seq", "total_counts"]
    for L in ligands:
        cols += [f"log_g32_g0_ratio_{L}", f"g32_spec_{L}_err", f"log_g500_{L}", f"hill_invert_prob_{L}"]

    df = pd.read_csv(dms_path, usecols=cols)
    df["seq"] = df["ramR_amino_seq"].map(_trim_at_stop)
    df["seq_len"] = df["seq"].str.len().astype(np.int32)

    usable = (
        (df[f"g32_spec_{primary}_err"] < log2)
        & (df[f"hill_invert_prob_{primary}"] <= 0.5)
        & (df["total_counts"] > 5000)
    )
    others = [o for o in ligands if o != primary]
    margin_raw = np.minimum(
        df[f"log_g32_g0_ratio_{primary}"] - df[f"log_g32_g0_ratio_{others[0]}"],
        df[f"log_g32_g0_ratio_{primary}"] - df[f"log_g32_g0_ratio_{others[1]}"],
    )
    pos_raw = (
        usable
        & (margin_raw > log2)
        & (margin_raw > 2.0 * df[f"g32_spec_{primary}_err"])
        & (df[f"log_g500_{primary}"] > 3.5)
    )

    df["margin_raw"] = margin_raw.astype(np.float64)
    df["positive_raw"] = pos_raw.to_numpy()
    df["dup_group"] = df.groupby("seq", sort=False).ngroup()
    g = df.groupby("dup_group", sort=False)
    df["margin"] = df["dup_group"].map(g["margin_raw"].mean()).astype(np.float64)
    df["positive"] = (df["dup_group"].map(g["positive_raw"].mean()) >= 0.5).to_numpy()

    sub = df[df["library"].isin(["SS", "EP"])].copy().reset_index(drop=True)
    # Within-library L0 representative (max total_counts per (library, dup_group))
    sub = sub.sort_values("total_counts", ascending=False).groupby(["library", "dup_group"], as_index=False).first()
    return sub.reset_index(drop=True)


def fit_joint_ridge_fast(solver: JointRidgeSolver, Xs_b, y_b: np.ndarray, grp_b: np.ndarray, Xs_te, verify_seed0: bool = False):
    from scipy.sparse import hstack as _hs

    n_b = len(y_b)
    ones_b = csr_matrix(np.ones((n_b, 1), dtype=np.float64))
    U_sp = _hs([Xs_b.astype(np.float64), ones_b]).tocsc()
    nz_cols = np.flatnonzero(np.diff(U_sp.indptr) > 0)
    U_act = U_sp[:, nz_cols].toarray()

    uniq = np.unique(grp_b)
    n_splits = int(min(5, len(uniq)))
    splits = (
        list(GroupKFold(n_splits=n_splits).split(np.zeros(n_b), y_b, grp_b))
        if n_splits >= 2 and n_b >= 4
        else [(np.arange(n_b // 2), np.arange(n_b // 2, n_b))]
    )

    best_a, best_w, best_cv = 10.0, 10.0, -1e18
    cache_alpha = {}
    for a in (1.0, 10.0, 100.0):
        invA = solver.invA[a]
        U_invA = U_act @ invA[nz_cols, :]          # (n_b, d+1) computed ONCE per alpha
        M_full = U_invA[:, nz_cols] @ U_act.T       # (n_b, n_b) kernel gram matrix
        q_0 = JointRidgeSolver.predict(solver.beta_src[a], Xs_b)
        cache_alpha[a] = (U_invA, M_full, q_0)
        for w in (1.0, 10.0, 100.0, 1000.0):
            preds = np.full(n_b, np.nan)
            inv_w = 1.0 / w
            for tr, va in splits:
                K_tr = M_full[np.ix_(tr, tr)].copy()
                K_tr.flat[:: len(tr) + 1] += inv_w
                z = np.linalg.solve(K_tr, y_b[tr] - q_0[tr])
                preds[va] = q_0[va] + M_full[np.ix_(va, tr)] @ z
            sc = A.r2(y_b, preds)
            if sc > best_cv:
                best_cv = sc
                best_a, best_w = a, w

    U_invA, M_full, q_0 = cache_alpha[best_a]
    K_all = M_full.copy()
    K_all.flat[:: n_b + 1] += 1.0 / best_w
    z_all = np.linalg.solve(K_all, y_b - q_0)
    beta = solver.beta_src[best_a] + U_invA.T @ z_all
    if verify_seed0:
        beta_ref = solver.solve(best_a, best_w, Xs_b.toarray().astype(np.float64), y_b)
        err = float(np.max(np.abs(beta - beta_ref)))
        assert err < 1e-8, f"Dual Woodbury mismatch: max diff {err}"
    return JointRidgeSolver.predict(beta, Xs_te), {"alpha": best_a, "w": best_w, "cv_r2": best_cv}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Reverse cross-library transfer (SS -> EP, Split S2-REV-01).")
    p.add_argument(
        "--dms-csv",
        type=Path,
        default=DEFAULT_DMS_CSV,
        help="Path to raw 'Supplementary Data 1.DMS results.csv' downloaded from Zenodo (DOI: 10.5281/zenodo.20385893).",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    t0 = time.perf_counter()
    commit, dirty = git_state()
    dms_csv = args.dms_csv
    if not dms_csv.exists():
        raise FileNotFoundError(
            f"Missing DMS CSV at {dms_csv}. Pass --dms-csv /path/to/'Supplementary Data 1.DMS results.csv' "
            "(available from Zenodo record 10.5281/zenodo.20385893)."
        )

    print("1. Loading SS and EP libraries from raw DMS CSV...", flush=True)
    sub = load_ramr_ss_ep(dms_csv)
    wt_seq = A.wild_type_seq()
    wt_arr = np.frombuffer(wt_seq.encode("ascii"), dtype=np.uint8)

    ss_df = sub[sub["library"] == "SS"].reset_index(drop=True)
    ep_df = sub[sub["library"] == "EP"].reset_index(drop=True)
    print(f"   L0-dedup rows: SS={len(ss_df):,} (pos={int(ss_df.positive.sum())}), EP={len(ep_df):,} (pos={int(ep_df.positive.sum())})", flush=True)

    # 2. Cluster EP at tau_J = 0.7 (same single-linkage over full-length sequences; truncated get unique IDs)
    print("2. Clustering EP at tau_J=0.7 and building Split S2-REV-01 (30/70)...", flush=True)
    ep_seqs = ep_df["seq"].tolist()
    ep_194_idx = np.nonzero((ep_df["seq_len"] == WT_LEN).to_numpy())[0]
    ep_P = _pos_matrix_194([ep_seqs[i] for i in ep_194_idx], wt_arr)
    ei, ej = _pair_edges_jpos(ep_P, ep_P, TAU_J, same=True)
    g_ep = csr_matrix((np.ones(len(ei), dtype=np.int8), (ei, ej)), shape=(len(ep_194_idx), len(ep_194_idx)))
    _, cl_194 = connected_components(g_ep, directed=False)

    ep_clusters = np.empty(len(ep_df), dtype=np.int64)
    ep_clusters[ep_194_idx] = cl_194
    trunc_ep = np.nonzero((ep_df["seq_len"] != WT_LEN).to_numpy())[0]
    next_id = int(cl_194.max()) + 1
    ep_clusters[trunc_ep] = np.arange(next_id, next_id + len(trunc_ep), dtype=np.int64)

    ep_df["cluster"] = ep_clusters
    uniq_cl = np.unique(ep_clusters)
    rng_sp = np.random.default_rng(SPLIT_SEED)
    perm_cl = rng_sp.permutation(uniq_cl)
    cl_sizes = ep_df["cluster"].value_counts().to_dict()
    target_test_n = int(round(TEST_FRAC * len(ep_df)))
    test_cl_set: set[int] = set()
    acc = 0
    for c in perm_cl:
        if acc >= target_test_n:
            break
        c_int = int(c)
        test_cl_set.add(c_int)
        acc += int(cl_sizes[c_int])

    is_te = ep_df["cluster"].isin(test_cl_set).to_numpy()
    te_df = ep_df[is_te].reset_index(drop=True)
    pool_df = ep_df[~is_te].reset_index(drop=True)
    n_te_pos = int(te_df["positive"].sum())
    assert n_te_pos >= 96, f"EP_test positives={n_te_pos} < 96 floor"

    # 3. Remove SS source rows duplicating EP_test at L0 or linking at J_pos >= 0.7
    te_seq_set = set(te_df["seq"].tolist())
    ss_l0_overlap = ss_df["seq"].isin(te_seq_set).to_numpy()

    ss_seqs = ss_df["seq"].tolist()
    ss_194_idx = np.nonzero((ss_df["seq_len"] == WT_LEN).to_numpy())[0]
    ss_P = _pos_matrix_194([ss_seqs[i] for i in ss_194_idx], wt_arr)
    te_194_seqs = [s for s in te_df["seq"].tolist() if len(s) == WT_LEN]
    te_P = _pos_matrix_194(te_194_seqs, wt_arr)
    ci, _ = _pair_edges_jpos(ss_P, te_P, TAU_J, same=False)
    ss_link_overlap = np.zeros(len(ss_df), dtype=bool)
    if len(ci):
        ss_link_overlap[ss_194_idx[np.unique(ci)]] = True

    ss_keep = ~(ss_l0_overlap | ss_link_overlap)
    n_ss_dropped = int((~ss_keep).sum())
    src_df = ss_df[ss_keep].reset_index(drop=True)
    print(
        f"   S2-REV-01: SS_src={len(src_df):,} (dropped {n_ss_dropped:,} overlapping EP_test) | "
        f"EP_test={len(te_df):,} (pos={n_te_pos}, base_rate={100.0*n_te_pos/len(te_df):.3f}%) | "
        f"EP_pool={len(pool_df):,} (pos={int(pool_df.positive.sum()):,})",
        flush=True,
    )

    # Positional overlap of EP_test against SS's 18 saturated sites
    te_full_194 = [s for s in te_df["seq"].tolist() if len(s) == WT_LEN]
    te_P_all = _pos_matrix_194(te_full_194, wt_arr)
    touches_ss_194 = np.asarray(te_P_all[:, SS_COLS_0].sum(axis=1)).ravel() > 0
    ep_test_pct_in_ss_sites = 100.0 * float(touches_ss_194.sum()) / len(te_df)
    ep_test_pct_only_outside_ss_194 = 100.0 * float((~touches_ss_194).sum()) / len(te_full_194)

    # Static leakage f_H1(SS_source, EP_test)
    src_seqs = src_df["seq"].tolist()
    te_seqs = te_df["seq"].tolist()
    pool_seqs = pool_df["seq"].tolist()
    static_near = _near_flags_fast(src_seqs, te_seqs, wt_arr)
    static_f_h1_pct = 100.0 * float(static_near.mean())
    src_194_seqs = [s for s in src_seqs if len(s) == WT_LEN]
    te_194_flags = _near_flags_fast(src_194_seqs, te_194_seqs, wt_arr)
    static_f_h1_full_pct = 100.0 * float(te_194_flags.mean())

    # 4. Encode representations
    print("3. Encoding sparse one-hot and dense ordinal matrices...", flush=True)
    Xs_src, Xo_src, _ = A.encode(src_seqs, wt_seq)
    Xs_pool, Xo_pool, _ = A.encode(pool_seqs, wt_seq)
    Xs_te, Xo_te, _ = A.encode(te_seqs, wt_seq)

    data = {
        "Xs_src": Xs_src,
        "Xo_src": Xo_src,
        "y_src": src_df["margin"].to_numpy(dtype=np.float64),
        "Xs_pool": Xs_pool,
        "Xo_pool": Xo_pool,
        "y_pool": pool_df["margin"].to_numpy(dtype=np.float64),
        "grp_pool": pool_df["cluster"].to_numpy(dtype=np.int64),
        "Xs_te": Xs_te,
        "Xo_te": Xo_te,
        "y_te": te_df["margin"].to_numpy(dtype=np.float64),
        "pos_te": te_df["positive"].to_numpy(dtype=bool),
        "base_rate": float(n_te_pos / len(te_df)),
    }

    # 5. Pretrain source models once
    print("4. Pretraining SS source HistGB, Ridge, and JointRidgeSolver...", flush=True)
    pre_hgb = A.pretrain_source(data, max_iter=120, random_state=0)
    s_hgb_pool = pre_hgb.predict(data["Xo_pool"].astype(np.float64))
    s_hgb_te = pre_hgb.predict(data["Xo_te"].astype(np.float64))

    src_ridge = Ridge(alpha=10.0)
    src_ridge.fit(Xs_src, data["y_src"])
    s_ridge_pool = src_ridge.predict(Xs_pool)
    s_ridge_te = src_ridge.predict(Xs_te)

    joint_solver = JointRidgeSolver(Xs_src, data["y_src"], alphas=(1.0, 10.0, 100.0))

    # Build deterministic 50 paired draws per budget
    rng_draw = np.random.default_rng(BUDGET_SEED)
    draws: dict[int, list[np.ndarray]] = {}
    for b in BUDGETS:
        if b == 0:
            draws[b] = [np.zeros(0, dtype=np.int64) for _ in range(N_SEEDS)]
        else:
            draws[b] = [
                rng_draw.choice(len(pool_df), size=b, replace=False)
                for _ in range(N_SEEDS)
            ]

    # Budget-0 evaluations (deterministic across seeds)
    print("5. Evaluating budgets 0, 20, 100, 500 across 50 paired seeds...", flush=True)
    arm_names = ("Arm_A", "Arm_B", "T_joint_ridge", "T_resid_ridge", "T_resid_histgb")
    seed_rows = []
    per_arm_prec: dict[str, dict[int, np.ndarray]] = {arm: {b: np.zeros(N_SEEDS) for b in BUDGETS} for arm in arm_names}
    per_arm_enr: dict[str, dict[int, np.ndarray]] = {arm: {b: np.zeros(N_SEEDS) for b in BUDGETS} for arm in arm_names}
    per_arm_r2: dict[str, dict[int, np.ndarray]] = {arm: {b: np.zeros(N_SEEDS) for b in BUDGETS} for arm in arm_names}
    per_arm_sp: dict[str, dict[int, np.ndarray]] = {arm: {b: np.zeros(N_SEEDS) for b in BUDGETS} for arm in arm_names}
    dyn_fh1_pct: dict[int, list[float]] = {b: [] for b in BUDGETS}

    ev_b0_hgb = A.evaluate(s_hgb_te, data["y_te"], data["pos_te"], data["base_rate"])
    ev_b0_rdg = A.evaluate(s_ridge_te, data["y_te"], data["pos_te"], data["base_rate"])
    s_joint_te0 = JointRidgeSolver.predict(joint_solver.beta_src[10.0], Xs_te)
    ev_b0_jnt = A.evaluate(s_joint_te0, data["y_te"], data["pos_te"], data["base_rate"])

    dyn_fh1_pct[0] = [static_f_h1_pct] * N_SEEDS
    for arm, ev in (
        ("Arm_B", ev_b0_hgb),
        ("T_resid_histgb", ev_b0_hgb),
        ("T_resid_ridge", ev_b0_rdg),
        ("T_joint_ridge", ev_b0_jnt),
    ):
        per_arm_prec[arm][0][:] = ev["precision_at_K"]
        per_arm_enr[arm][0][:] = ev["enrichment_at_K"]
        per_arm_r2[arm][0][:] = ev["R2"]
        per_arm_sp[arm][0][:] = ev["spearman"]

    for b in (20, 100, 500):
        tb = time.perf_counter()
        for s_idx in range(N_SEEDS):
            bidx = draws[b][s_idx]
            draw_seqs = [pool_seqs[i] for i in bidx]
            near_draw = _near_flags_fast(draw_seqs, te_seqs, wt_arr)
            dyn_fh1_pct[b].append(100.0 * float((static_near | near_draw).mean()))

            rng_cv = np.random.default_rng(10_000 * b + s_idx)
            sc_a, _ = A.arm_A(data, bidx, rng_cv)
            sc_b, _ = A.arm_B(data, bidx, pre_hgb, rng_cv)
            sc_jr, _ = fit_joint_ridge_fast(joint_solver, data["Xs_pool"][bidx], data["y_pool"][bidx], data["grp_pool"][bidx], Xs_te, verify_seed0=(b == 20 and s_idx == 0))
            sc_rr, _ = fit_residual_ridge(s_ridge_pool[bidx], s_ridge_te, data["Xs_pool"][bidx], data["y_pool"][bidx], data["grp_pool"][bidx], Xs_te)
            sc_rh, _ = fit_residual_ridge(s_hgb_pool[bidx], s_hgb_te, data["Xs_pool"][bidx], data["y_pool"][bidx], data["grp_pool"][bidx], Xs_te)

            for arm, sc in (
                ("Arm_A", sc_a),
                ("Arm_B", sc_b),
                ("T_joint_ridge", sc_jr),
                ("T_resid_ridge", sc_rr),
                ("T_resid_histgb", sc_rh),
            ):
                ev = A.evaluate(sc, data["y_te"], data["pos_te"], data["base_rate"])
                per_arm_prec[arm][b][s_idx] = ev["precision_at_K"]
                per_arm_enr[arm][b][s_idx] = ev["enrichment_at_K"]
                per_arm_r2[arm][b][s_idx] = ev["R2"]
                per_arm_sp[arm][b][s_idx] = ev["spearman"]
                seed_rows.append({
                    "seed": s_idx,
                    "budget": b,
                    "arm": arm,
                    "precision_at_96": ev["precision_at_K"],
                    "enrichment_at_96": ev["enrichment_at_K"],
                    "r2": ev["R2"],
                    "spearman": ev["spearman"],
                    "union_f_H1_pct": dyn_fh1_pct[b][-1],
                })
        print(f"   budget={b:3d} finished in {time.perf_counter()-tb:.1f}s | Arm_A={per_arm_enr['Arm_A'][b].mean():.2f}x | Arm_B={per_arm_enr['Arm_B'][b].mean():.2f}x | T_joint_ridge={per_arm_enr['T_joint_ridge'][b].mean():.2f}x | T_resid_histgb={per_arm_enr['T_resid_histgb'][b].mean():.2f}x", flush=True)

    # Summarize results
    arms_summary = {}
    for arm in arm_names:
        pb = {}
        for b in BUDGETS:
            if arm == "Arm_A" and b == 0:
                continue
            entry = {
                "mean_precision": float(per_arm_prec[arm][b].mean()),
                "sd_precision": float(per_arm_prec[arm][b].std(ddof=1)) if b > 0 else 0.0,
                "mean_enrichment": float(per_arm_enr[arm][b].mean()),
                "sd_enrichment": float(per_arm_enr[arm][b].std(ddof=1)) if b > 0 else 0.0,
                "mean_r2": float(per_arm_r2[arm][b].mean()),
                "mean_spearman": float(per_arm_sp[arm][b].mean()),
            }
            if arm != "Arm_A" and b > 0:
                entry["vs_arm_A"] = paired_summary(
                    per_arm_prec[arm][b] - per_arm_prec["Arm_A"][b],
                    per_arm_prec[arm][b],
                    per_arm_prec["Arm_A"][b],
                )
            pb[f"b{b}"] = entry
        arm_block = {"per_budget": pb}
        if arm != "Arm_A":
            obs, pval = signed_area_perm(per_arm_prec[arm], per_arm_prec["Arm_A"])
            arm_block["signed_area_vs_A_log10"] = obs
            arm_block["perm_p_vs_A"] = pval
        arms_summary[arm] = arm_block

    dyn_summary = {}
    for b in BUDGETS:
        arr = np.array(dyn_fh1_pct[b], dtype=float)
        dyn_summary[f"b{b}"] = {
            "mean_f_H1_pct": float(arr.mean()),
            "max_f_H1_pct": float(arr.max()),
            "n_over_5pct": int((arr > 5.0).sum()),
        }

    out = {
        "_run_id": "R-REV_TRANSFER_S2",
        "_script": "pipeline/run_reverse_transfer.py",
        "_commit": commit,
        "_dirty_files_at_start": dirty,
        "_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "_wall_seconds": round(time.perf_counter() - t0, 2),
        "split": {
            "id": "S2-REV-01",
            "direction": "SS -> EP",
            "n_source_ss": int(len(src_df)),
            "n_source_dropped_overlap": n_ss_dropped,
            "n_test_ep": int(len(te_df)),
            "pos_test_ep": n_te_pos,
            "base_rate_test_pct": round(100.0 * data["base_rate"], 4),
            "n_pool_ep": int(len(pool_df)),
            "static_f_H1_all_pct": round(static_f_h1_pct, 2),
            "static_f_H1_194_pct": round(static_f_h1_full_pct, 2),
            "ep_test_pct_touching_ss_sites": round(ep_test_pct_in_ss_sites, 2),
            "ep_test_194_pct_only_outside_ss_sites": round(ep_test_pct_only_outside_ss_194, 2),
        },
        "dynamic_f_H1": dyn_summary,
        "arms": arms_summary,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    with OUT_CSV.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(seed_rows[0].keys()))
        w.writeheader()
        w.writerows(seed_rows)

    print(f"Done in {time.perf_counter()-t0:.1f}s -> {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
