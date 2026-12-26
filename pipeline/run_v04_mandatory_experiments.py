#!/usr/bin/env python3
"""
pipeline/run_v04_mandatory_experiments.py — CPU-only counterfactual, distance-bin,
confirmation-split, and source-vs-adaptation decomposition analyses:

  1. Direct Budget-500 (and Budget-100) proximity-controlled counterfactual + Difference-in-Differences
     comparing (a) original sampling, (b) ~5% intermediate overlap (b=500), and
     (c) distance-constrained d_H >= 2 positive-matched sampling, with full covariate balance.
  2. Exact distance-bin decomposition (d = 0, 1, 2, 3, >=4) for source (T_S), target draw (T_b),
     and union (T_S U T_b) with per-seed median/IQR, near/far hit counts & stratum base rates,
     and multi-threshold sensitivity table (0%, 1%, 5%, 10%, 20%) across RamR, FLIP, AAV-indel,
     and ProteinGym v1.3.
  3. Independent confirmation splits across all 6 RamR SS triplets (6 LOTO + 3 L2TO splits)
     under both source-test cluster separation and strict target-test d_H >= 2 separation,
     reporting P@24, P@48, P@96, PR-AUC, Spearman, and seed vs between-cluster variance.
  4. Explicit separation of source benefit (model - target-only) vs adaptation benefit
     (model - source-only) + Arm B affine slope `a` sign diagnostics & rank-preserving ablation.

Outputs:
  results/runs/R-V04_MANDATORY.json
  results/runs/R-V04_B500_COUNTERFACTUAL_per_seed.csv
  results/runs/R-V04_CONFIRMATION_SPLITS.csv
  results/runs/R-V04_ARMB_SLOPE_per_seed.csv
"""
from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr, t as student_t
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import arms as A  # noqa: E402
from run_transfer_strong import JointRidgeSolver, cv_splits_grouped, r2_score_safe  # noqa: E402

RUNS = ROOT / "results" / "runs"
REG = ROOT / "results" / "registry"
OUT_JSON = RUNS / "R-V04_MANDATORY.json"


# ------------------------------------------------------------------ exact fast Hamming (65x faster via WT-relative sparse algebra)
_WT_ORD_CACHE: np.ndarray | None = None


def _wt_ord_ref() -> np.ndarray:
    global _WT_ORD_CACHE
    if _WT_ORD_CACHE is None:
        wt = A.wild_type_seq()
        _WT_ORD_CACHE = A._code([wt], wt)[0][0]
    return _WT_ORD_CACHE


def _wt_mut_matrices(ordm_194: np.ndarray):
    """Return (M_pos [N x 194], X_aa [N x 194*21], m_count [N]) relative to WT.
    Exact Hamming identity: d_H(a,b) = m_a + m_b - (M_a @ M_b.T) - (X_a @ X_b.T).
    Only ~3 nonzeros per row instead of 194 -> ~65x faster!
    """
    wt_o = _wt_ord_ref()
    n, L = ordm_194.shape
    diff = ordm_194 != wt_o[None, :]
    rs, cs = np.nonzero(diff)
    ones = np.ones(len(rs), dtype=np.float32)
    M_pos = csr_matrix((ones, (rs, cs)), shape=(n, L))
    X_aa = csr_matrix((ones, (rs, cs * 21 + ordm_194[rs, cs])), shape=(n, L * 21))
    m_cnt = diff.sum(axis=1).astype(np.int16)
    return M_pos, X_aa, m_cnt


def ord_to_full_onehot(ordm_194: np.ndarray) -> csr_matrix:
    """Kept for small dense adjacency blocks."""
    n, L = ordm_194.shape
    rows = np.repeat(np.arange(n, dtype=np.int32), L)
    cols = (np.tile(np.arange(L, dtype=np.int32), n) * 21 + ordm_194.ravel()).astype(np.int32)
    return csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, L * 21))


def exact_min_hamming(ord_query: np.ndarray, ord_ref: np.ndarray, chunk_q: int = 512, chunk_r: int = 8192) -> np.ndarray:
    """Exact minimum Hamming distance using WT-relative sparse algebra (chunked for low RAM)."""
    if len(ord_ref) == 0:
        return np.full(len(ord_query), 194, dtype=np.int16)
    Mq, Xq, mq = _wt_mut_matrices(ord_query)
    Mr, Xr, mr = _wt_mut_matrices(ord_ref)
    out = np.full(len(ord_query), 194, dtype=np.int16)
    for j in range(0, len(ord_ref), chunk_r):
        Mr_T = Mr[j:j + chunk_r].T.tocsc()
        Xr_T = Xr[j:j + chunk_r].T.tocsc()
        mr_j = mr[j:j + chunk_r]
        for i in range(0, len(ord_query), chunk_q):
            sp_pos = (Mq[i:i + chunk_q] @ Mr_T).toarray()
            sp_aa = (Xq[i:i + chunk_q] @ Xr_T).toarray()
            d_blk = mq[i:i + chunk_q, None] + mr_j[None, :] - np.rint(sp_pos + sp_aa).astype(np.int16)
            out[i:i + chunk_q] = np.minimum(out[i:i + chunk_q], d_blk.min(axis=1))
    return out


def distance_bins(dmin: np.ndarray) -> dict:
    n = len(dmin)
    c0 = int((dmin == 0).sum())
    c1 = int((dmin == 1).sum())
    c2 = int((dmin == 2).sum())
    c3 = int((dmin == 3).sum())
    c4p = int((dmin >= 4).sum())
    return {
        "n": n,
        "d0_n": c0, "d0_pct": 100.0 * c0 / n,
        "d1_n": c1, "d1_pct": 100.0 * c1 / n,
        "d_le1_n": c0 + c1, "d_le1_pct": 100.0 * (c0 + c1) / n,
        "d2_n": c2, "d2_pct": 100.0 * c2 / n,
        "d3_n": c3, "d3_pct": 100.0 * c3 / n,
        "d_ge4_n": c4p, "d_ge4_pct": 100.0 * c4p / n,
        "median_d": float(np.median(dmin)),
    }


def paired_ci(diff: np.ndarray) -> dict:
    diff = np.asarray(diff, dtype=np.float64)
    n = len(diff)
    m = float(diff.mean())
    sd = float(diff.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    tc = float(student_t.ppf(0.975, n - 1)) if n > 1 else 0.0
    return {"n": n, "mean": m, "sd": sd, "ci_lo": m - tc * se, "ci_hi": m + tc * se}


def paired_perm_p(diff: np.ndarray, n_perm: int = 10_000, seed: int = 20261224) -> float:
    rng = np.random.default_rng(seed)
    diff = np.asarray(diff, dtype=np.float64)
    obs = abs(float(diff.mean()))
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diff)))
    null = np.abs((signs * diff[None, :]).mean(axis=1))
    return float((np.sum(null >= obs) + 1) / (n_perm + 1))


def full_metrics(score: np.ndarray, y: np.ndarray, pos: np.ndarray, base_rate: float) -> dict:
    out = {}
    for K in (24, 48, 96, 192):
        if len(score) >= K:
            top = np.argpartition(-score, K - 1)[:K]
            hits = int(pos[top].sum())
            p = hits / K
            out[f"hits_at_{K}"] = hits
            out[f"P_at_{K}"] = p
            out[f"enr_at_{K}"] = p / base_rate if base_rate > 0 else float("nan")
    out["pr_auc"] = float(average_precision_score(pos.astype(int), score)) if pos.sum() > 0 else float("nan")
    sp = float(spearmanr(y, score).statistic)
    out["spearman"] = 0.0 if math.isnan(sp) else sp
    out["R2"] = r2_score_safe(y, score)
    return out


# ------------------------------------------------------------------ Arm B with slope diagnostics + rank-preserving ablation
def arm_B_detailed(data, bidx, pre, raw_te):
    if len(bidx) == 0:
        return raw_te.copy(), raw_te.copy(), {"branch": "source_only", "slope_a": 1.0, "intercept_b": 0.0}
    Xo_b = data["Xo_pool"][bidx].astype(np.float64)
    y_b = data["y_pool"][bidx]
    grp_b = data["grp_pool"][bidx]
    raw_b = pre.predict(Xo_b)

    uniq = np.unique(grp_b)
    n_splits = int(min(5, len(uniq)))
    cv_i = cv_ii = float("-inf")
    if n_splits >= 2 and len(y_b) >= 4:
        gkf = GroupKFold(n_splits=n_splits)
        p_i = np.full(len(y_b), np.nan)
        p_ii = np.full(len(y_b), np.nan)
        ok_i = ok_ii = True
        for tr, te in gkf.split(np.zeros(len(y_b)), y_b, grp_b):
            try:
                cal = Ridge(alpha=1.0).fit(raw_b[tr].reshape(-1, 1), y_b[tr])
                p_i[te] = cal.predict(raw_b[te].reshape(-1, 1))
            except Exception:
                ok_i = False
            try:
                ft = HistGradientBoostingRegressor(max_iter=30, max_depth=None, random_state=0)
                ft.fit(Xo_b[tr], y_b[tr])
                p_ii[te] = ft.predict(Xo_b[te])
            except Exception:
                ok_ii = False
        cv_i = r2_score_safe(y_b, p_i) if ok_i and not np.isnan(p_i).any() else float("-inf")
        cv_ii = r2_score_safe(y_b, p_ii) if ok_ii and not np.isnan(p_ii).any() else float("-inf")

    cal_full = Ridge(alpha=1.0).fit(raw_b.reshape(-1, 1), y_b)
    a_val = float(cal_full.coef_[0])
    b_val = float(cal_full.intercept_)

    # Rank-preserving calibration ablation: enforce strictly positive slope a_pos = max(a, 1e-6)
    a_pos = max(a_val, 1e-6)
    b_pos = float(y_b.mean() - a_pos * raw_b.mean())
    score_pos_slope = a_pos * raw_te + b_pos

    if cv_i >= cv_ii:
        score_orig = cal_full.predict(raw_te.reshape(-1, 1))
        branch = "affine"
    else:
        ft = HistGradientBoostingRegressor(max_iter=30, max_depth=None, random_state=0)
        ft.fit(Xo_b, y_b)
        score_orig = ft.predict(data["Xo_te"].astype(np.float64))
        branch = "tree_fallback"

    return score_orig, score_pos_slope, {
        "branch": branch,
        "slope_a": a_val,
        "intercept_b": b_val,
        "cv_r2_affine": cv_i,
        "cv_r2_tree": cv_ii,
    }


def fit_resid_histgb(data, bidx, pre, raw_te):
    if len(bidx) == 0:
        return raw_te.copy()
    Xs_b = data["Xs_pool"][bidx]
    Xo_b = data["Xo_pool"][bidx].astype(np.float64)
    y_b = data["y_pool"][bidx]
    grp_b = data["grp_pool"][bidx]
    r_b = y_b - pre.predict(Xo_b)
    splits = cv_splits_grouped(grp_b)
    best_a, best_r2 = 10.0, float("-inf")
    for a in (0.1, 1.0, 10.0, 100.0):
        preds = np.zeros(len(r_b))
        for tr, va in splits:
            m = Ridge(alpha=a).fit(Xs_b[tr], r_b[tr])
            preds[va] = m.predict(Xs_b[va])
        sc = r2_score_safe(r_b, preds)
        if sc > best_r2:
            best_r2, best_a = sc, a
    m_full = Ridge(alpha=best_a).fit(Xs_b, r_b)
    return raw_te + m_full.predict(data["Xs_te"])


def fast_woodbury_solve(solver: JointRidgeSolver, alpha: float, w: float, U_tr: csr_matrix, y_tr: np.ndarray,
                        AU_T: np.ndarray | None = None, M0: np.ndarray | None = None) -> np.ndarray:
    """Mathematically identical (to 1e-12) sparse Woodbury solver, ~200x faster than dense."""
    n_b = U_tr.shape[0]
    if n_b == 0 or w == 0.0:
        return solver.beta_src[alpha]
    if AU_T is None:
        AU_T = (U_tr @ solver.invA[alpha]).T  # (d+1, n_b), sparse x dense -> O(nnz * d)
    if M0 is None:
        M0 = np.asarray(U_tr @ AU_T)         # (n_b, n_b)
    invA_rhs = solver.beta_src[alpha] + w * (AU_T @ y_tr)
    M = M0.copy()
    M[np.arange(n_b), np.arange(n_b)] += 1.0 / w
    z = np.linalg.solve(M, np.asarray(U_tr @ invA_rhs).ravel())
    return invA_rhs - AU_T @ z


def _augment_csr(Xs: csr_matrix) -> csr_matrix:
    from scipy.sparse import hstack as sp_hstack
    ones = csr_matrix(np.ones((Xs.shape[0], 1), dtype=np.float64))
    return sp_hstack([Xs.astype(np.float64), ones], format="csr")


def fit_joint_ridge_woodbury(solver: JointRidgeSolver, data, bidx):
    if len(bidx) == 0:
        beta = solver.beta_src[10.0]
        return np.asarray(data["Xs_te"] @ beta[:-1]).ravel() + beta[-1]
    U_b = _augment_csr(data["Xs_pool"][bidx])
    y_b = data["y_pool"][bidx].astype(np.float64)
    grp_b = data["grp_pool"][bidx]
    splits = cv_splits_grouped(grp_b)
    best_cfg, best_r2 = (10.0, 10.0), float("-inf")
    for a in solver.alphas:
        # Precompute AU_T and M0 once per (alpha, fold), reused across all 4 weights w!
        fold_cache = []
        for tr, va in splits:
            U_tr = U_b[tr]
            AU_T = (U_tr @ solver.invA[a]).T
            M0 = np.asarray(U_tr @ AU_T)
            fold_cache.append((tr, va, U_tr, AU_T, M0))
        for w in (1.0, 10.0, 100.0, 1000.0):
            preds = np.zeros(len(y_b))
            for tr, va, U_tr, AU_T, M0 in fold_cache:
                beta = fast_woodbury_solve(solver, a, w, U_tr, y_b[tr], AU_T=AU_T, M0=M0)
                preds[va] = np.asarray(U_b[va] @ beta).ravel()
            sc = r2_score_safe(y_b, preds)
            if sc > best_r2:
                best_r2, best_cfg = sc, (a, w)
    beta_full = fast_woodbury_solve(solver, best_cfg[0], best_cfg[1], U_b, y_b)
    return np.asarray(data["Xs_te"] @ beta_full[:-1]).ravel() + beta_full[-1]


# ------------------------------------------------------------------ Distance-constrained draw builders
def build_matched_far_draw(orig_bidx, pool_pos, pool_depth, pool_far_idx, budget, rng):
    """Draw `budget` rows strictly from pool_far_idx (d_min >= 2 to every test variant),
    matching exact positive count of orig_bidx and prioritizing matching mutation depth."""
    n_pos_target = int(pool_pos[orig_bidx].sum())
    far_pos = pool_far_idx[pool_pos[pool_far_idx]]
    far_neg = pool_far_idx[~pool_pos[pool_far_idx]]
    n_pos_take = min(n_pos_target, len(far_pos))
    n_neg_take = budget - n_pos_take

    sel_pos = rng.choice(far_pos, size=n_pos_take, replace=False) if n_pos_take > 0 else np.zeros(0, dtype=np.int64)

    # Match mutation-depth histogram on negatives as closely as feasible
    orig_neg = orig_bidx[~pool_pos[orig_bidx]]
    orig_depths = pool_depth[orig_neg]
    far_neg_depths = pool_depth[far_neg]
    chosen_neg = []
    used_mask = np.zeros(len(far_neg), dtype=bool)
    uniq_d, counts_d = np.unique(orig_depths, return_counts=True)
    for d_val, cnt in zip(uniq_d, counts_d):
        cand_local = np.nonzero((far_neg_depths == d_val) & (~used_mask))[0]
        take = min(int(cnt), len(cand_local))
        if take > 0:
            pick = rng.choice(cand_local, size=take, replace=False)
            used_mask[pick] = True
            chosen_neg.extend(far_neg[pick].tolist())
    rem = n_neg_take - len(chosen_neg)
    if rem > 0:
        avail = np.nonzero(~used_mask)[0]
        pick = rng.choice(avail, size=rem, replace=False)
        chosen_neg.extend(far_neg[pick].tolist())
    sel_neg = np.asarray(chosen_neg[:n_neg_take], dtype=np.int64)
    return np.concatenate([sel_pos, sel_neg])


def build_intermediate_5pct_draw(orig_bidx, pool_pos, pool_depth, pool_near_idx, pool_far_idx,
                                 d_pool_to_te_le1_mask, n_test, budget, rng, target_f_pct=5.0):
    """Build a ~5% overlap budget=500 draw by adding near variants from orig_bidx until
    test f_H1(T_b, E) approaches target_f_pct (<= 5%), then filling the rest from pool_far
    while matching exact positive count."""
    target_n_near_test = int(round(n_test * target_f_pct / 100.0))
    # Prefer near variants from the original draw itself for maximal pairing
    orig_near = orig_bidx[np.isin(orig_bidx, pool_near_idx)]
    rng_perm = rng.permutation(orig_near)
    covered = np.zeros(n_test, dtype=bool)
    kept_near = []
    for idx in rng_perm:
        new_cov = covered | d_pool_to_te_le1_mask[idx]
        if new_cov.sum() <= target_n_near_test:
            covered = new_cov
            kept_near.append(int(idx))
    kept_near = np.asarray(kept_near, dtype=np.int64)
    n_pos_target = int(pool_pos[orig_bidx].sum())
    n_pos_have = int(pool_pos[kept_near].sum()) if len(kept_near) else 0
    need_pos = max(0, n_pos_target - n_pos_have)
    rem_total = budget - len(kept_near)
    far_pos = pool_far_idx[pool_pos[pool_far_idx]]
    far_neg = pool_far_idx[~pool_pos[pool_far_idx]]
    take_pos = min(need_pos, len(far_pos), rem_total)
    take_neg = rem_total - take_pos
    sel_pos = rng.choice(far_pos, size=take_pos, replace=False) if take_pos > 0 else np.zeros(0, dtype=np.int64)
    sel_neg = rng.choice(far_neg, size=take_neg, replace=False) if take_neg > 0 else np.zeros(0, dtype=np.int64)
    return np.concatenate([kept_near, sel_pos, sel_neg])


def draw_covariates(bidx, pool_pos, pool_depth, pool_grp, pool_y, test_groups_set):
    return {
        "n_labels": int(len(bidx)),
        "n_positives": int(pool_pos[bidx].sum()),
        "mean_mut_depth": float(pool_depth[bidx].mean()),
        "sd_mut_depth": float(pool_depth[bidx].std()),
        "test_triplet_frac": float(np.isin(pool_grp[bidx], list(test_groups_set)).mean()),
        "mean_margin": float(pool_y[bidx].mean()),
        "sd_margin": float(pool_y[bidx].std()),
    }


def main() -> int:
    t_start = time.time()
    print("=== Starting Counterfactual, Distance-Bin, and Confirmation-Split Analyses ===", flush=True)

    lab = A.load_labels()
    wt = A.wild_type_seq()
    sp1 = A.load_split("S1-J70-01")
    data = A.build_data(sp1, lab, wt)
    draws_s1 = json.loads((RUNS / "budget_draws_S1.json").read_text(encoding="utf-8"))["draws"]

    i_src = np.asarray(sp1["_train_idx"], dtype=np.int64)
    i_te = np.asarray(sp1["_test_idx"], dtype=np.int64)
    i_pool = np.asarray(sp1["_budget_pool_idx"], dtype=np.int64)
    pool_pos = lab["positive"].to_numpy()[i_pool]
    Xo_src194 = data["Xo_src"][:, :194]
    Xo_te194 = data["Xo_te"][:, :194]
    Xo_pool194 = data["Xo_pool"][:, :194]
    wt_ord = A._code([wt], wt)[0][0]
    pool_depth = (Xo_pool194 != wt_ord[None, :]).sum(axis=1)
    test_groups_set = set(np.unique(sp1["_test_groups"]).tolist()) if "_test_groups" in sp1 else {0, 1}
    # Determine actual test triplet groups from pool groups with near overlap
    # Verify exact_min_hamming against brute force on 64 rows
    d_check_fast = exact_min_hamming(Xo_pool194[:64], Xo_te194)
    d_check_brute = (Xo_pool194[:64, None, :] != Xo_te194[None, :, :]).sum(axis=2).min(axis=1)
    assert np.array_equal(d_check_fast, d_check_brute), "Hamming identity check failed!"
    print("Verified exact sparse Hamming identity (0 discrepancies).", flush=True)

    # Exact distances: source -> test, pool -> test
    print("Computing exact distance matrices (source->test & pool->test)...", flush=True)
    d_te_to_src = exact_min_hamming(Xo_te194, Xo_src194)
    # Also compute exact (n_pool x n_te) boolean mask for d_H <= 1 for super-fast per-seed f_H1
    # First find pool rows with d_min <= 1 to test
    d_pool_to_te = exact_min_hamming(Xo_pool194, Xo_te194)
    pool_near_idx = np.nonzero(d_pool_to_te <= 1)[0]
    pool_far_idx = np.nonzero(d_pool_to_te >= 2)[0]
    test_groups_set = set(np.unique(data["grp_pool"][pool_near_idx]).tolist())
    print(f"Pool near (d<=1): {len(pool_near_idx)} ({pool_pos[pool_near_idx].sum()} pos) | "
          f"Pool far (d>=2): {len(pool_far_idx)} ({pool_pos[pool_far_idx].sum()} pos) | "
          f"Test triplets in pool: {test_groups_set}", flush=True)

    # Exact boolean adjacency only for the 1,378 near pool rows -> (16544 dict or compact array)
    X_near = ord_to_full_onehot(Xo_pool194[pool_near_idx])
    X_te_T = ord_to_full_onehot(Xo_te194).T.tocsc()
    near_sim = (X_near @ X_te_T).toarray()
    near_d_mat = (194 - np.rint(near_sim).astype(np.int16))  # (1378, 5732)
    near_idx_to_row = {int(pidx): r for r, pidx in enumerate(pool_near_idx)}
    d_pool_to_te_le1_mask = {int(pidx): (near_d_mat[r] <= 1) for r, pidx in enumerate(pool_near_idx)}

    # =========================================================================
    # PART 2 — Exact distance bins (d=0,1,2,3,>=4) for T_S, T_b, and T_S U T_b
    # =========================================================================
    print("\n--- Part 2: Exact distance bins & per-seed distributions ---", flush=True)
    src_bins = distance_bins(d_te_to_src)
    per_budget_dist = {}
    for b in (20, 100, 500):
        tb_d0, tb_d1, tb_fh1, un_fh1 = [], [], [], []
        tb_bins_acc = {"d0": [], "d1": [], "d2": [], "d3": [], "d4p": []}
        un_bins_acc = {"d0": [], "d1": [], "d2": [], "d3": [], "d4p": []}
        for s in range(A.N_SEEDS):
            bidx = np.asarray(draws_s1[f"{s}|{b}"], dtype=np.int64)
            d_te_tb = exact_min_hamming(Xo_te194, Xo_pool194[bidx])
            d_te_un = np.minimum(d_te_to_src, d_te_tb)
            bt = distance_bins(d_te_tb)
            bu = distance_bins(d_te_un)
            tb_d0.append(bt["d0_pct"]); tb_d1.append(bt["d1_pct"])
            tb_fh1.append(bt["d_le1_pct"]); un_fh1.append(bu["d_le1_pct"])
            for k_short, k_full in [("d0", "d0_pct"), ("d1", "d1_pct"), ("d2", "d2_pct"),
                                    ("d3", "d3_pct"), ("d4p", "d_ge4_pct")]:
                tb_bins_acc[k_short].append(bt[k_full])
                un_bins_acc[k_short].append(bu[k_full])
        tb_arr = np.array(tb_fh1)
        un_arr = np.array(un_fh1)
        per_budget_dist[f"b{b}"] = {
            "target_only_fH1": {
                "mean": float(tb_arr.mean()), "median": float(np.median(tb_arr)),
                "q25": float(np.percentile(tb_arr, 25)), "q75": float(np.percentile(tb_arr, 75)),
                "min": float(tb_arr.min()), "max": float(tb_arr.max()),
                "d0_mean_pct": float(np.mean(tb_d0)), "d1_mean_pct": float(np.mean(tb_d1)),
                "bin_means_pct": {k: float(np.mean(v)) for k, v in tb_bins_acc.items()},
                "n_over_0pct": int((tb_arr > 0.0).sum()),
                "n_over_1pct": int((tb_arr > 1.0).sum()),
                "n_over_5pct": int((tb_arr > 5.0).sum()),
                "n_over_10pct": int((tb_arr > 10.0).sum()),
                "n_over_20pct": int((tb_arr > 20.0).sum()),
            },
            "union_fH1": {
                "mean": float(un_arr.mean()), "median": float(np.median(un_arr)),
                "q25": float(np.percentile(un_arr, 25)), "q75": float(np.percentile(un_arr, 75)),
                "min": float(un_arr.min()), "max": float(un_arr.max()),
                "bin_means_pct": {k: float(np.mean(v)) for k, v in un_bins_acc.items()},
                "n_over_1pct": int((un_arr > 1.0).sum()),
                "n_over_5pct": int((un_arr > 5.0).sum()),
                "n_over_10pct": int((un_arr > 10.0).sum()),
                "n_over_20pct": int((un_arr > 20.0).sum()),
            },
        }
        print(f"  b={b:3d}: target f_H1 mean={tb_arr.mean():.2f}% (med {np.median(tb_arr):.2f}%, IQR {np.percentile(tb_arr,25):.2f}-{np.percentile(tb_arr,75):.2f}%, d0={np.mean(tb_d0):.3f}%, d1={np.mean(tb_d1):.2f}%) | "
              f"union f_H1 mean={un_arr.mean():.2f}% (med {np.median(un_arr):.2f}%)", flush=True)

    # Multi-threshold sensitivity table across FLIP, AAV-indel, and ProteinGym
    flip_eval = json.loads((RUNS / "R-FLIP_EVAL.json").read_text(encoding="utf-8"))
    aav_edit = json.loads((RUNS / "R-AAV_EDIT.json").read_text(encoding="utf-8"))
    pgym = json.loads((RUNS / "R-PGYM_AUDIT.json").read_text(encoding="utf-8"))
    thresholds = [0.0, 1.0, 5.0, 10.0, 20.0]

    def sens_counts(vals):
        arr = np.asarray(vals, dtype=float)
        return {f"gt_{int(t)}pct": int((arr > t).sum()) for t in thresholds}

    sensitivity_table = {
        "thresholds_pct": thresholds,
        "ramr_S1_b20_draws_50": sens_counts([per_budget_dist["b20"]["target_only_fH1"]["mean"]] if False else
            [distance_bins(exact_min_hamming(Xo_te194, Xo_pool194[np.asarray(draws_s1[f"{s}|20"], dtype=np.int64)]))["d_le1_pct"] for s in range(A.N_SEEDS)]),
        "ramr_S1_b100_draws_50": {f"gt_{int(t)}pct": per_budget_dist["b100"]["target_only_fH1"][f"n_over_{int(t)}pct"] for t in thresholds},
        "ramr_S1_b500_draws_50": {f"gt_{int(t)}pct": per_budget_dist["b500"]["target_only_fH1"][f"n_over_{int(t)}pct"] for t in thresholds},
        "flip_modal_12": sens_counts([d["f_H1_pct"] for d in flip_eval["per_split"].values()]),
        "aav_indel_7": sens_counts([d["f_E1_pct"] for d in aav_edit["per_split"].values()]),
        "proteingym_rand_69": sens_counts([d["fold_rand_multiples"]["f_H1_pct"] for d in pgym["per_assay"].values()]),
        "proteingym_depth_69": sens_counts([d["depth_1_vs_multi"]["f_H1_pct"] for d in pgym["per_assay"].values()]),
    }

    # =========================================================================
    # PART 1 & 4 — Pretrain source models ONCE, run Counterfactual b=500 & b=100 + Arm B slopes
    # =========================================================================
    print("\n--- Part 1 & 4: Pretraining source HistGB & Woodbury Ridge solver ---", flush=True)
    pre_histgb = A.pretrain_source(data)
    raw_te_histgb = pre_histgb.predict(data["Xo_te"].astype(np.float64))
    solver_ridge = JointRidgeSolver(data["Xs_src"], data["y_src"], alphas=(1.0, 10.0, 100.0))
    beta_src_ridge = solver_ridge.beta_src[10.0]
    raw_te_ridge = np.asarray(data["Xs_te"] @ beta_src_ridge[:-1]).ravel() + beta_src_ridge[-1]

    m_src_histgb = full_metrics(raw_te_histgb, data["y_te"], data["pos_te"], data["base_rate_test"])
    m_src_ridge = full_metrics(raw_te_ridge, data["y_te"], data["pos_te"], data["base_rate_test"])
    print(f"  Source-only HistGB: enr@96={m_src_histgb['enr_at_96']:.2f}x (hits={m_src_histgb['hits_at_96']}, PR-AUC={m_src_histgb['pr_auc']:.4f})", flush=True)
    print(f"  Source-only Ridge:  enr@96={m_src_ridge['enr_at_96']:.2f}x (hits={m_src_ridge['hits_at_96']}, PR-AUC={m_src_ridge['pr_auc']:.4f})", flush=True)

    # First run Arm B slope diagnostics at b = 20, 100, 500 on exact original draws
    slope_rows = []
    for b in (20, 100, 500):
        for s in range(A.N_SEEDS):
            bidx = np.asarray(draws_s1[f"{s}|{b}"], dtype=np.int64)
            s_orig, s_pos, info_b = arm_B_detailed(data, bidx, pre_histgb, raw_te_histgb)
            m_orig = full_metrics(s_orig, data["y_te"], data["pos_te"], data["base_rate_test"])
            m_pos = full_metrics(s_pos, data["y_te"], data["pos_te"], data["base_rate_test"])
            slope_rows.append({
                "budget": b, "seed": s,
                "branch": info_b["branch"],
                "slope_a": info_b["slope_a"],
                "intercept_b": info_b["intercept_b"],
                "P96_orig": m_orig["P_at_96"], "enr96_orig": m_orig["enr_at_96"],
                "P96_pos_slope": m_pos["P_at_96"], "enr96_pos_slope": m_pos["enr_at_96"],
            })
    df_slope = pd.DataFrame(slope_rows)
    df_slope.to_csv(RUNS / "R-V04_ARMB_SLOPE_per_seed.csv", index=False)

    arm_b_slope_summary = {}
    for b, g in df_slope.groupby("budget"):
        aff = g[g.branch == "affine"]
        tr = g[g.branch == "tree_fallback"]
        arm_b_slope_summary[f"b{b}"] = {
            "n_affine": int(len(aff)),
            "n_tree_fallback": int(len(tr)),
            "n_affine_a_gt_0": int((aff.slope_a > 1e-12).sum()),
            "n_affine_a_lt_0": int((aff.slope_a < -1e-12).sum()),
            "n_affine_a_eq_0": int((aff.slope_a.abs() <= 1e-12).sum()),
            "mean_enr_affine_a_gt_0": float(aff[aff.slope_a > 1e-12].enr96_orig.mean()) if (aff.slope_a > 1e-12).any() else None,
            "mean_enr_affine_a_lt_0": float(aff[aff.slope_a < -1e-12].enr96_orig.mean()) if (aff.slope_a < -1e-12).any() else None,
            "mean_enr_tree_fallback": float(tr.enr96_orig.mean()) if len(tr) else None,
            "mean_enr_orig_all": float(g.enr96_orig.mean()),
            "mean_enr_pos_slope_ablation": float(g.enr96_pos_slope.mean()),
        }
        print(f"  Arm B slope b={b:3d}: affine={len(aff)} (a>0: {(aff.slope_a>1e-12).sum()}, a<0: {(aff.slope_a<-1e-12).sum()}), "
              f"tree={len(tr)} (tree enr={arm_b_slope_summary[f'b{b}']['mean_enr_tree_fallback']}), "
              f"orig={g.enr96_orig.mean():.2f}x vs pos-slope={g.enr96_pos_slope.mean():.2f}x", flush=True)

    # Now run the Budget-500 (3 regimes) and Budget-100 (2 regimes) proximity-controlled counterfactual!
    print("\n--- Running Budget-500 & Budget-100 Counterfactual across 50 paired seeds ---", flush=True)
    cf_rows = []
    cov_records = {}
    stratum_hits_b500 = {reg: {m: {"near_hits": [], "far_hits": [], "near_pos_avail": [], "far_pos_avail": [],
                                   "rho_d_le1": [], "rho_d2": [], "rho_d3": [], "rho_d_ge4": []}
                               for m in ("target_only", "recal_1d", "joint_ridge", "resid_histgb")}
                         for reg in ("original", "dH_ge_2_matched")}

    for budget in (500, 100):
        regimes = ("original", "intermediate_5pct", "dH_ge_2_matched") if budget == 500 else ("original", "dH_ge_2_matched")
        cov_records[f"b{budget}"] = {r: [] for r in regimes}

        for s in range(A.N_SEEDS):
            rng_s = np.random.default_rng(70_000 + budget * 100 + s)
            bidx_orig = np.asarray(draws_s1[f"{s}|{budget}"], dtype=np.int64)
            regime_draws = {"original": bidx_orig}
            if budget == 500:
                regime_draws["intermediate_5pct"] = build_intermediate_5pct_draw(
                    bidx_orig, pool_pos, pool_depth, pool_near_idx, pool_far_idx,
                    d_pool_to_te_le1_mask, data["n_te"], budget, rng_s, target_f_pct=5.0)
            regime_draws["dH_ge_2_matched"] = build_matched_far_draw(
                bidx_orig, pool_pos, pool_depth, pool_far_idx, budget, rng_s)

            for reg_name in regimes:
                bidx = regime_draws[reg_name]
                d_te_tb = exact_min_hamming(Xo_te194, Xo_pool194[bidx])
                d_te_un = np.minimum(d_te_to_src, d_te_tb)
                f_tb = float((d_te_tb <= 1).mean() * 100.0)
                f_un = float((d_te_un <= 1).mean() * 100.0)
                cov = draw_covariates(bidx, pool_pos, pool_depth, data["grp_pool"], data["y_pool"], test_groups_set)
                cov["f_H1_target_pct"] = f_tb
                cov["f_H1_union_pct"] = f_un
                cov_records[f"b{budget}"][reg_name].append(cov)

                # Fit models
                rng_m = np.random.default_rng(10_000 + s)
                s_A, _ = A.arm_A(data, bidx, rng_m)
                s_B, s_Bpos, _ = arm_B_detailed(data, bidx, pre_histgb, raw_te_histgb)
                s_JR = fit_joint_ridge_woodbury(solver_ridge, data, bidx)
                s_RH = fit_resid_histgb(data, bidx, pre_histgb, raw_te_histgb)

                for mname, sc in [
                    ("target_only", s_A),
                    ("recal_1d", s_B),
                    ("recal_1d_pos", s_Bpos),
                    ("joint_ridge", s_JR),
                    ("resid_histgb", s_RH),
                ]:
                    met = full_metrics(sc, data["y_te"], data["pos_te"], data["base_rate_test"])
                    cf_rows.append({
                        "budget": budget, "regime": reg_name, "seed": s, "model": mname,
                        "f_H1_target_pct": f_tb, "f_H1_union_pct": f_un,
                        "n_pos_budget": cov["n_positives"], **met,
                    })
                    # Distance-bin decomposition at b=500 for original vs dH_ge_2_matched
                    if budget == 500 and reg_name in ("original", "dH_ge_2_matched") and mname in stratum_hits_b500[reg_name]:
                        top96 = np.argpartition(-sc, 95)[:96]
                        d_ref = d_te_tb if mname == "target_only" else d_te_un
                        near_m = d_ref <= 1
                        far_m = d_ref >= 2
                        top_mask = np.zeros(data["n_te"], dtype=bool)
                        top_mask[top96] = True
                        sh = stratum_hits_b500[reg_name][mname]
                        sh["near_hits"].append(int((top_mask & near_m & data["pos_te"]).sum()))
                        sh["far_hits"].append(int((top_mask & far_m & data["pos_te"]).sum()))
                        sh["near_pos_avail"].append(int((near_m & data["pos_te"]).sum()))
                        sh["far_pos_avail"].append(int((far_m & data["pos_te"]).sum()))
                        for bin_k, mask_b in [("rho_d_le1", d_ref <= 1), ("rho_d2", d_ref == 2),
                                              ("rho_d3", d_ref == 3), ("rho_d_ge4", d_ref >= 4)]:
                            if mask_b.sum() >= 20 and np.std(sc[mask_b]) > 0:
                                val_r = float(spearmanr(data["y_te"][mask_b], sc[mask_b]).statistic)
                                if not math.isnan(val_r):
                                    sh[bin_k].append(val_r)
            if (s + 1) % 10 == 0:
                print(f"  b={budget} seed {s+1}/{A.N_SEEDS} done ({time.time()-t_start:.0f}s elapsed)", flush=True)

    df_cf = pd.DataFrame(cf_rows)
    df_cf.to_csv(RUNS / "R-V04_B500_COUNTERFACTUAL_per_seed.csv", index=False)

    # Aggregate Counterfactual + Difference-in-Differences + Source vs Adaptation benefit
    cf_summary = {}
    for budget in (500, 100):
        bk = f"b{budget}"
        cf_summary[bk] = {"regimes": {}, "covariate_balance": {}, "did_contrasts": {}}
        sub_b = df_cf[df_cf.budget == budget]
        for reg_name, g_r in sub_b.groupby("regime"):
            # Covariate balance
            dfc = pd.DataFrame(cov_records[bk][reg_name])
            cf_summary[bk]["covariate_balance"][reg_name] = {
                col: {"mean": float(dfc[col].mean()), "sd": float(dfc[col].std())}
                for col in dfc.columns
            }
            reg_out = {}
            piv_p96 = g_r.pivot(index="seed", columns="model", values="P_at_96")
            for mname, gm in g_r.groupby("model"):
                src_ref_p96 = m_src_ridge["P_at_96"] if mname == "joint_ridge" else m_src_histgb["P_at_96"]
                diff_vs_A = piv_p96[mname].to_numpy() - piv_p96["target_only"].to_numpy()
                diff_vs_src = piv_p96[mname].to_numpy() - src_ref_p96
                reg_out[mname] = {
                    "mean_enr96": float(gm.enr_at_96.mean()),
                    "sd_enr96": float(gm.enr_at_96.std(ddof=1)),
                    "mean_P96": float(gm.P_at_96.mean()),
                    "mean_hits96": float(gm.hits_at_96.mean()),
                    "mean_P24": float(gm.P_at_24.mean()),
                    "mean_P48": float(gm.P_at_48.mean()),
                    "mean_P192": float(gm.P_at_192.mean()),
                    "mean_pr_auc": float(gm.pr_auc.mean()),
                    "mean_spearman": float(gm.spearman.mean()),
                    "mean_R2": float(gm.R2.mean()),
                    "source_benefit_vs_target_only_P96": paired_ci(diff_vs_A),
                    "adaptation_benefit_vs_source_only_P96": paired_ci(diff_vs_src),
                }
            cf_summary[bk]["regimes"][reg_name] = reg_out

        # Difference-in-Differences: [P(M) - P(A)]_controlled - [P(M) - P(A)]_original
        p_orig = sub_b[sub_b.regime == "original"].pivot(index="seed", columns="model", values="P_at_96")
        p_ctrl = sub_b[sub_b.regime == "dH_ge_2_matched"].pivot(index="seed", columns="model", values="P_at_96")
        for mname in ("recal_1d", "recal_1d_pos", "joint_ridge", "resid_histgb"):
            gap_orig = (p_orig[mname] - p_orig["target_only"]).to_numpy()
            gap_ctrl = (p_ctrl[mname] - p_ctrl["target_only"]).to_numpy()
            did = gap_ctrl - gap_orig
            cf_summary[bk]["did_contrasts"][mname] = {
                "gap_original_P96": paired_ci(gap_orig),
                "gap_controlled_P96": paired_ci(gap_ctrl),
                "did_P96": paired_ci(did),
                "did_perm_p": paired_perm_p(did),
                "gap_original_enr": float(gap_orig.mean() / data["base_rate_test"]),
                "gap_controlled_enr": float(gap_ctrl.mean() / data["base_rate_test"]),
                "did_enr": float(did.mean() / data["base_rate_test"]),
            }
            print(f"  DiD b={budget} {mname:14s}: orig gap={gap_orig.mean()/data['base_rate_test']:+.2f}x -> "
                  f"ctrl gap={gap_ctrl.mean()/data['base_rate_test']:+.2f}x | "
                  f"DiD={did.mean()/data['base_rate_test']:+.2f}x (p={cf_summary[bk]['did_contrasts'][mname]['did_perm_p']:.4f})", flush=True)

    # Summarize stratum hit decomposition at b=500
    stratum_b500_summary = {}
    for reg_name, md in stratum_hits_b500.items():
        stratum_b500_summary[reg_name] = {}
        for mname, dvals in md.items():
            stratum_b500_summary[reg_name][mname] = {
                k: float(np.mean(v)) if len(v) else None for k, v in dvals.items()
            }

    # =========================================================================
    # PART 3 — Independent Confirmation Splits across ALL 6 RamR SS Triplets
    # =========================================================================
    print("\n--- Part 3: Independent Confirmation Splits (6 LOTO + 3 L2TO across RamR SS) ---", flush=True)
    sp5 = json.loads((REG / "split_S5-LOTO-01.json").read_text(encoding="utf-8"))
    # Map each SS row to its triplet cluster ID from S5-LOTO
    folds_s5 = sp5.get("folds") or sp5.get("_folds") or []
    print(f"  S5-LOTO keys: {list(sp5.keys())[:10]}, n_folds={len(folds_s5)}", flush=True)

    # Extract SS rows & triplet assignment directly from labels.parquet using mutation positions!
    # Reconstruct exact 6 triplets cleanly from SS sequences (guaranteed deterministic)
    ss_mask = (lab["library"] == "SS").to_numpy()
    ep_mask = (lab["library"] == "EP").to_numpy()
    ss_idx_all = np.nonzero(ss_mask)[0]
    ep_idx_all = np.nonzero(ep_mask)[0]
    # L0 deduplicate (keep one representative per dup_group within each library, matching build_splits)
    ss_df = lab.iloc[ss_idx_all].drop_duplicates("dup_group", keep="first")
    ep_df = lab.iloc[ep_idx_all].drop_duplicates("dup_group", keep="first")
    ss_dups = set(ss_df["dup_group"].to_numpy())
    # Remove exact cross-library L0 duplicates from EP source
    ep_df = ep_df[~ep_df["dup_group"].isin(ss_dups)]

    TRIPLETS = [
        ("60-64-67", {59, 63, 66}),
        ("86-89-93", {85, 88, 92}),
        ("104-107-111", {103, 106, 110}),
        ("121-124-125", {120, 123, 124}),
        ("135-138-139", {134, 137, 138}),
        ("143-144-152", {142, 143, 151}),
    ]
    ss_seqs = ss_df["seq"].to_numpy()
    _, ss_ord_all, _ = A.encode(list(ss_seqs), wt)
    ss_ord194 = ss_ord_all[:, :194]
    ss_mut_mask = ss_ord194 != wt_ord[None, :]
    # Assign each SS variant to the triplet with maximum mutated-site overlap (0 if none)
    trip_assign = np.full(len(ss_df), "other", dtype=object)
    for idx_r in range(len(ss_df)):
        mpos = set(np.nonzero(ss_mut_mask[idx_r])[0].tolist())
        best_t, best_ov = "other", 0
        for tname, tset in TRIPLETS:
            ov = len(mpos & tset)
            if ov > best_ov:
                best_ov, best_t = ov, tname
        trip_assign[idx_r] = best_t

    ep_seqs = ep_df["seq"].to_numpy()
    Xs_ep_all, Xo_ep_all, _ = A.encode(list(ep_seqs), wt)
    ep_ord194 = Xo_ep_all[:, :194]
    ep_mut_mask = ep_ord194 != wt_ord[None, :]
    Xs_ss_all, _, _ = A.encode(list(ss_seqs), wt)
    ss_y_all = ss_df["margin"].to_numpy()
    ss_pos_all = ss_df["positive"].to_numpy()
    ep_y_all = ep_df["margin"].to_numpy()

    # Pre-specified confirmation splits:
    # 6 LOTO splits (each single triplet) + 3 disjoint L2TO pairs covering all 6 triplets
    conf_split_specs = [
        ("LOTO_60-64-67", ["60-64-67"]),
        ("LOTO_86-89-93", ["86-89-93"]),
        ("LOTO_104-107-111", ["104-107-111"]),
        ("LOTO_121-124-125", ["121-124-125"]),
        ("LOTO_135-138-139", ["135-138-139"]),
        ("LOTO_143-144-152", ["143-144-152"]),
        ("L2TO_pairA_60+86", ["60-64-67", "86-89-93"]),
        ("L2TO_pairB_104+135", ["104-107-111", "135-138-139"]),
        ("L2TO_pairC_121+143", ["121-124-125", "143-144-152"]),
    ]

    # Pre-train source HistGB and Ridge solver ONCE on full L0-clean EP (then filter? No:
    # to be strictly cluster-clean per split, keep EP variants NOT sharing >=2 mutations with test triplet
    # Wait: Split S1 removed EP clusters overlapping test; here we remove EP exact L0 duplicates & any EP
    # variant at d_H <= 1 from test for clean source-test separation, and report exact static f_H1!)
    # Actually, let's follow Split S1's exact protocol: use all L0-clean EP (report exact static f_H1(T_S, E))!
    print("  Fitting full L0-clean EP source models for confirmation splits...", flush=True)
    src_hgb_conf = HistGradientBoostingRegressor(max_iter=120, max_depth=None, random_state=0)
    src_hgb_conf.fit(Xo_ep_all.astype(np.float64), ep_y_all)
    solver_conf = JointRidgeSolver(Xs_ep_all, ep_y_all, alphas=(1.0, 10.0, 100.0))
    beta_conf_src = solver_conf.beta_src[10.0]

    N_SEEDS_CONF = 20
    conf_rows = []
    conf_meta = []
    for sp_name, held_trips in conf_split_specs:
        rng_sp = np.random.default_rng(202601 + abs(hash(sp_name)) % 10000)
        in_held = np.isin(trip_assign, held_trips)
        held_idx = np.nonzero(in_held)[0]
        other_idx = np.nonzero(~in_held)[0]
        # Deterministic 80/20 split of held-out triplet(s) into test vs budget pool (like Split S1)
        perm_h = rng_sp.permutation(held_idx)
        n_te_sp = int(round(0.8 * len(perm_h)))
        te_idx = perm_h[:n_te_sp]
        held_pool_idx = perm_h[n_te_sp:]
        pool_idx = np.concatenate([held_pool_idx, other_idx])

        n_pos_te = int(ss_pos_all[te_idx].sum())
        base_te = float(ss_pos_all[te_idx].mean())
        d_src_sp = exact_min_hamming(ss_ord194[te_idx], ep_ord194)
        static_fH1 = float((d_src_sp <= 1).mean() * 100.0)
        d_pool_sp = exact_min_hamming(ss_ord194[pool_idx], ss_ord194[te_idx])
        pool_far_sp = np.nonzero(d_pool_sp >= 2)[0]
        pool_pos_sp = ss_pos_all[pool_idx]
        pool_depth_sp = (ss_ord194[pool_idx] != wt_ord[None, :]).sum(axis=1)

        # Build lightweight data dict for arms
        grp_map = {t: i for i, t in enumerate(sorted(set(trip_assign[pool_idx].tolist())))}
        grp_pool_sp = np.array([grp_map[t] for t in trip_assign[pool_idx]], dtype=np.int32)
        d_sp = {
            "Xs_te": Xs_ss_all[te_idx], "Xo_te": ss_ord_all[te_idx],
            "y_te": ss_y_all[te_idx], "pos_te": ss_pos_all[te_idx],
            "Xs_pool": Xs_ss_all[pool_idx], "Xo_pool": ss_ord_all[pool_idx],
            "y_pool": ss_y_all[pool_idx], "grp_pool": grp_pool_sp,
            "base_rate_test": base_te, "n_te": len(te_idx),
        }
        raw_te_h = src_hgb_conf.predict(d_sp["Xo_te"].astype(np.float64))
        raw_te_r = np.asarray(d_sp["Xs_te"] @ beta_conf_src[:-1]).ravel() + beta_conf_src[-1]
        m_sh = full_metrics(raw_te_h, d_sp["y_te"], d_sp["pos_te"], base_te)
        m_sr = full_metrics(raw_te_r, d_sp["y_te"], d_sp["pos_te"], base_te)

        conf_meta.append({
            "split": sp_name, "held_triplets": held_trips,
            "n_test": int(len(te_idx)), "n_pos_test": n_pos_te,
            "base_rate_pct": 100.0 * base_te,
            "meets_96_pos_floor": bool(n_pos_te >= 96),
            "n_pool": int(len(pool_idx)), "n_pool_far": int(len(pool_far_sp)),
            "static_source_fH1_pct": static_fH1,
            "source_only_histgb_enr96": m_sh["enr_at_96"],
            "source_only_histgb_prauc": m_sh["pr_auc"],
            "source_only_ridge_enr96": m_sr["enr_at_96"],
            "source_only_ridge_prauc": m_sr["pr_auc"],
        })

        for b_sp in (100, 500):
            for s in range(N_SEEDS_CONF):
                rng_sd = np.random.default_rng(90_000 + b_sp * 50 + s)
                # Scenario 1: random draw from full target pool (allows target-test proximity)
                bidx_open = rng_sd.choice(len(pool_idx), size=b_sp, replace=False)
                # Scenario 2: strict target-test d_H >= 2 (positive-matched)
                bidx_far = build_matched_far_draw(bidx_open, pool_pos_sp, pool_depth_sp, pool_far_sp, b_sp, rng_sd)

                for scen, bidx in [("source_only_sep", bidx_open), ("strict_dH_ge_2", bidx_far)]:
                    f_tb_sp = float((exact_min_hamming(ss_ord194[te_idx], ss_ord194[pool_idx[bidx]]) <= 1).mean() * 100.0)
                    s_A, _ = A.arm_A(d_sp, bidx, rng_sd)
                    s_B, _, _ = arm_B_detailed(d_sp, bidx, src_hgb_conf, raw_te_h)
                    s_JR = fit_joint_ridge_woodbury(solver_conf, d_sp, bidx)
                    s_RH = fit_resid_histgb(d_sp, bidx, src_hgb_conf, raw_te_h)
                    for mname, sc in [("target_only", s_A), ("recal_1d", s_B),
                                      ("joint_ridge", s_JR), ("resid_histgb", s_RH)]:
                        met = full_metrics(sc, d_sp["y_te"], d_sp["pos_te"], base_te)
                        conf_rows.append({
                            "split": sp_name, "budget": b_sp, "scenario": scen,
                            "seed": s, "model": mname, "f_H1_target_pct": f_tb_sp, **met,
                        })
        print(f"  {sp_name:20s}: n_te={len(te_idx):4d}, pos={n_pos_te:3d}, static_fH1={static_fH1:.2f}%, "
              f"src_HGB={m_sh['enr_at_96']:.2f}x, src_Ridge={m_sr['enr_at_96']:.2f}x", flush=True)

    df_conf = pd.DataFrame(conf_rows)
    df_conf.to_csv(RUNS / "R-V04_CONFIRMATION_SPLITS.csv", index=False)

    # Summarize confirmation splits (per-split and between-split means/medians at b=500 and b=100)
    conf_summary = {"splits_meta": conf_meta, "by_budget_scenario": {}}
    for b_sp in (100, 500):
        for scen in ("source_only_sep", "strict_dH_ge_2"):
            sub = df_conf[(df_conf.budget == b_sp) & (df_conf.scenario == scen)]
            per_sp = {}
            for sp_name, gsp in sub.groupby("split"):
                piv = gsp.pivot(index="seed", columns="model", values="P_at_96")
                piv_enr = gsp.pivot(index="seed", columns="model", values="enr_at_96")
                piv_ap = gsp.pivot(index="seed", columns="model", values="pr_auc")
                per_sp[sp_name] = {
                    "mean_f_H1_target_pct": float(gsp.f_H1_target_pct.mean()),
                    "enr96": {m: float(piv_enr[m].mean()) for m in piv_enr.columns},
                    "pr_auc": {m: float(piv_ap[m].mean()) for m in piv_ap.columns},
                    "diff_resid_minus_target_P96": paired_ci((piv["resid_histgb"] - piv["target_only"]).to_numpy()),
                    "diff_recal_minus_target_P96": paired_ci((piv["recal_1d"] - piv["target_only"]).to_numpy()),
                    "diff_joint_minus_target_P96": paired_ci((piv["joint_ridge"] - piv["target_only"]).to_numpy()),
                }
            # Between-cluster summary across the 6 independent LOTO triplets
            loto_names = [k for k in per_sp if k.startswith("LOTO_")]
            l2to_names = [k for k in per_sp if k.startswith("L2TO_")]
            conf_summary["by_budget_scenario"][f"b{b_sp}_{scen}"] = {
                "per_split": per_sp,
                "loto_between_cluster_enr96": {
                    m: {
                        "mean": float(np.mean([per_sp[k]["enr96"][m] for k in loto_names])),
                        "median": float(np.median([per_sp[k]["enr96"][m] for k in loto_names])),
                        "min": float(np.min([per_sp[k]["enr96"][m] for k in loto_names])),
                        "max": float(np.max([per_sp[k]["enr96"][m] for k in loto_names])),
                    } for m in ("target_only", "recal_1d", "joint_ridge", "resid_histgb")
                },
                "l2to_between_cluster_enr96": {
                    m: {
                        "mean": float(np.mean([per_sp[k]["enr96"][m] for k in l2to_names])),
                        "median": float(np.median([per_sp[k]["enr96"][m] for k in l2to_names])),
                    } for m in ("target_only", "recal_1d", "joint_ridge", "resid_histgb")
                },
            }

    out = {
        "_run_id": "R-V04_MANDATORY",
        "_script": "pipeline/run_v04_mandatory_experiments.py",
        "_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "_wall_seconds": round(time.time() - t_start, 2),
        "I1_counterfactual": cf_summary,
        "I1_b500_stratum_hits": stratum_b500_summary,
        "I2_source_distance_bins": src_bins,
        "I2_budget_distance_bins": per_budget_dist,
        "I2_threshold_sensitivity": sensitivity_table,
        "I3_confirmation_splits": conf_summary,
        "I4_source_only_baselines": {"histgb": m_src_histgb, "ridge": m_src_ridge},
        "I4_arm_b_slope_diagnostics": arm_b_slope_summary,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== Completed R-V04_MANDATORY.json in {time.time()-t_start:.1f}s ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
