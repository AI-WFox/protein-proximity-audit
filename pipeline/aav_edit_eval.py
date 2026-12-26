#!/usr/bin/env python3
"""
pipeline/aav_edit_eval.py — Indel-complete Levenshtein edit-distance audit (f_E1, d_edit <= 1)
and alignment-free k-mer Ridge evaluation across 100% of all 7 FLIP AAV splits.

Unlike modal-length Hamming evaluation (R-BENCHLEAK / R-FLIP_EVAL), which drops
54.5%–86.5% of AAV sequences carrying insertions or deletions, this script retains
100% of train and test sequences in each split (`n_dropped = 0`).

Outputs:
  results/runs/R-AAV_EDIT.json
  results/runs/R-AAV_EDIT_per_split.csv
"""
from __future__ import annotations

import io
import json
import subprocess
import sys
import time
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from scipy.stats import rankdata, spearmanr
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import arms as A  # noqa: E402  (pins OMP_NUM_THREADS=1)

RUNS = ROOT / "results" / "runs"
BENCH = ROOT / "results" / "benchmarks"
OUT = RUNS / "R-AAV_EDIT.json"
OUT_CSV = RUNS / "R-AAV_EDIT_per_split.csv"

K = 96
MIN_STRATUM = 20
N_BOOT = 2000
SEED_BOOT = 20261123
SPLIT_ORDER = [
    "sampled",
    "one_vs_many",
    "low_vs_high",
    "two_vs_many",
    "seven_vs_many",
    "des_mut",
    "mut_des",
]


def git_state() -> tuple[str, list[str]]:
    try:
        head = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=20,
        ).stdout.strip()
        por = subprocess.run(
            ["git", "-C", str(ROOT), "status", "--porcelain"],
            capture_output=True, text=True, timeout=20,
        ).stdout
        dirty = [l[3:].strip().replace("\\", "/") for l in por.splitlines() if l.strip()]
        return head + ("-DIRTY" if dirty else ""), dirty
    except Exception:
        return "UNKNOWN", []


def strip_conserved_flanks(seqs: list[str]) -> tuple[list[str], int, int]:
    """Strip maximal identical N- and C-terminal flanks in O(N) time (invariant for Levenshtein distance)."""
    min_len = min(len(s) for s in seqs)
    s_min = min(seqs)
    s_max = max(seqs)
    pref = 0
    while pref < min_len and s_min[pref] == s_max[pref]:
        pref += 1

    revs = [s[pref:][::-1] for s in seqs]
    r_min = min(revs)
    r_max = max(revs)
    rem_min = min_len - pref
    suff = 0
    while suff < rem_min and r_min[suff] == r_max[suff]:
        suff += 1

    if suff > 0:
        cores = [s[pref:-suff] for s in seqs]
    else:
        cores = [s[pref:] for s in seqs]
    return cores, pref, suff


def _dp_edit_distance(a: str, b: str) -> int:
    """Exact Wagner-Fischer Levenshtein edit distance for unit verification."""
    if a == b:
        return 0
    if abs(len(a) - len(b)) > 2:
        return abs(len(a) - len(b))
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def classify_edit_tiers(train_cores: list[str], test_cores: list[str]) -> np.ndarray:
    """Exact d_edit classification: 0 (exact), 1 (1 sub/ins/del), or 2 (>=2 edits) in O(N * L_core)."""
    uniq = list(dict.fromkeys(train_cores))
    exact = set(uniq)

    # Exact 1-substitution lookup: (L, pos, s[:pos] + s[pos+1:]) in O(1) hash check per position
    sub1_pos: dict[tuple[int, int], set[str]] = defaultdict(set)
    # Exact 1-deletion lookup (train longer by 1 than test): s[:pos] + s[pos+1:]
    del1: set[str] = set()
    for s in uniq:
        L = len(s)
        for i in range(L):
            d_s = s[:i] + s[i + 1:]
            sub1_pos[(L, i)].add(d_s)
            del1.add(d_s)

    tiers = np.full(len(test_cores), 2, dtype=np.int8)
    for idx, q in enumerate(test_cores):
        if q in exact:
            tiers[idx] = 0
            continue
        if q in del1:
            tiers[idx] = 1
            continue
        L = len(q)
        hit = False
        for i in range(L):
            d_q = q[:i] + q[i + 1:]
            if d_q in exact or d_q in sub1_pos.get((L, i), ()):
                hit = True
                break
        if hit:
            tiers[idx] = 1
    return tiers


def verify_edit_classifier(train_cores: list[str], test_cores: list[str]) -> None:
    """Self-check classify_edit_tiers against brute-force DP on a deterministic subsample + perturbations."""
    rng = np.random.default_rng(123)
    uniq_tr = list(dict.fromkeys(train_cores))
    n_sub_tr = min(1200, len(uniq_tr))
    tr_idx = rng.choice(len(uniq_tr), size=n_sub_tr, replace=False)
    sub_tr = [uniq_tr[i] for i in tr_idx]

    te_pool = list(dict.fromkeys(test_cores))
    n_sub_te = min(30, len(te_pool))
    te_idx = rng.choice(len(te_pool), size=n_sub_te, replace=False)
    sub_te = [te_pool[i] for i in te_idx]

    # Add 12 synthetic perturbations (3 exact d=0, 3 1-sub, 3 1-ins, 3 1-del)
    aa_alt = "ACDEFGHIKLMNPQRSTVWY"
    base_idx = rng.choice(len(sub_tr), size=min(12, len(sub_tr)), replace=(len(sub_tr) < 12))
    for k, bi in enumerate(base_idx):
        s = sub_tr[int(bi)]
        mode = k % 4
        if mode == 0 or len(s) == 0:
            sub_te.append(s)
        elif mode == 1:
            p = int(rng.integers(0, len(s)))
            c = next(ch for ch in aa_alt if ch != s[p])
            sub_te.append(s[:p] + c + s[p + 1:])
        elif mode == 2:
            p = int(rng.integers(0, len(s) + 1))
            sub_te.append(s[:p] + aa_alt[k % len(aa_alt)] + s[p:])
        else:
            p = int(rng.integers(0, len(s)))
            sub_te.append(s[:p] + s[p + 1:])

    got = classify_edit_tiers(sub_tr, sub_te)
    for i, q in enumerate(sub_te):
        min_d = 2
        for t in sub_tr:
            if abs(len(q) - len(t)) > 1:
                continue
            d = _dp_edit_distance(q, t)
            if d < min_d:
                min_d = d
                if min_d == 0:
                    break
        expected = 0 if min_d == 0 else (1 if min_d == 1 else 2)
        if int(got[i]) != expected:
            raise AssertionError(f"Edit tier mismatch at sub_te[{i}]: got {got[i]}, DP={expected}")


def fit_kmer_ridge_cv(tr_cores: list[str], te_cores: list[str], y_tr: np.ndarray):
    vec = CountVectorizer(analyzer="char", ngram_range=(1, 3), lowercase=False, dtype=np.float32)
    Xk_tr = vec.fit_transform(tr_cores)
    Xk_te = vec.transform(te_cores)
    len_tr = np.array([len(s) for s in tr_cores], dtype=np.float32)[:, None]
    len_te = np.array([len(s) for s in te_cores], dtype=np.float32)[:, None]
    mu = float(len_tr.mean())
    sd = float(len_tr.std()) or 1.0
    X_tr = hstack([Xk_tr, csr_matrix((len_tr - mu) / sd)], format="csr")
    X_te = hstack([Xk_te, csr_matrix((len_te - mu) / sd)], format="csr")

    if X_tr.shape[0] > 20000:
        cv_idx = np.random.default_rng(0).choice(X_tr.shape[0], size=20000, replace=False)
        X_cv, y_cv = X_tr[cv_idx], y_tr[cv_idx]
        cv_subsample_n = 20000
    else:
        X_cv, y_cv = X_tr, y_tr
        cv_subsample_n = int(X_tr.shape[0])

    alphas = (0.1, 1.0, 10.0, 100.0)
    kf = KFold(n_splits=3, shuffle=True, random_state=0)
    best_a, best_s = 1.0, -1e18
    for a in alphas:
        scores = []
        for tr, va in kf.split(X_cv):
            m = Ridge(alpha=a, solver="lsqr", tol=1e-3)
            m.fit(X_cv[tr], y_cv[tr])
            pred = m.predict(X_cv[va])
            ss_res = float(np.sum((y_cv[va] - pred) ** 2))
            ss_tot = float(np.sum((y_cv[va] - y_cv[va].mean()) ** 2))
            scores.append(1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0)
        ms = float(np.mean(scores))
        if ms > best_s:
            best_s = ms
            best_a = a
    m = Ridge(alpha=best_a, solver="lsqr", tol=1e-3)
    m.fit(X_tr, y_tr)
    return m.predict(X_te), best_a, int(X_tr.shape[1]), cv_subsample_n


def _fast_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    rx = rankdata(x)
    ry = rankdata(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt(np.dot(rx, rx) * np.dot(ry, ry)))
    return float(np.dot(rx, ry) / denom) if denom > 0 else float("nan")


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    sp = _fast_spearman(y_true, y_pred)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    thr = float(np.quantile(y_true, 0.95))
    pos = y_true >= thr
    br = float(pos.mean())
    kk = min(K, len(y_true))
    order = np.argsort(-y_pred, kind="stable")[:kk]
    prec = float(pos[order].mean())
    enr = prec / br if br > 0 else float("nan")
    return {"spearman": sp, "r2": r2, "precision_at_K": prec, "enrichment_at_K": enr}


def boot_gap(y_near: np.ndarray, p_near: np.ndarray, y_far: np.ndarray, p_far: np.ndarray, seed: int):
    r_near = _fast_spearman(y_near, p_near)
    r_far = _fast_spearman(y_far, p_far)
    gap = r_near - r_far
    rng = np.random.default_rng(seed)
    n1, n2 = len(y_near), len(y_far)
    n_boot = 200 if max(n1, n2) > 25000 else 1000
    gs = []
    for _ in range(n_boot):
        i1 = rng.integers(0, n1, n1)
        i2 = rng.integers(0, n2, n2)
        s1 = _fast_spearman(y_near[i1], p_near[i1])
        s2 = _fast_spearman(y_far[i2], p_far[i2])
        if not (np.isnan(s1) or np.isnan(s2)):
            gs.append(float(s1 - s2))
    lo, hi = (float(np.percentile(gs, 2.5)), float(np.percentile(gs, 97.5))) if gs else (float("nan"), float("nan"))
    return gap, lo, hi, n_boot


def main() -> int:
    t0 = datetime.now(timezone.utc)
    wall = time.perf_counter()
    commit, dirty = git_state()
    RUNS.mkdir(parents=True, exist_ok=True)

    rows = []
    per_split = {}

    with zipfile.ZipFile(BENCH / "aav_splits.zip") as zf:
        for idx_s, split_name in enumerate(SPLIT_ORDER):
            cname = f"splits/{split_name}.csv"
            df = pd.read_csv(io.BytesIO(zf.read(cname)))
            lens = df["sequence"].astype(str).str.len()
            modal_len = int(lens.mode().iloc[0])

            tr_df = df[df["set"] == "train"].copy()
            te_df = df[df["set"] == "test"].copy()
            tr_seqs = tr_df["sequence"].astype(str).tolist()
            te_seqs = te_df["sequence"].astype(str).tolist()

            n_indel_tr = int((tr_df["sequence"].astype(str).str.len() != modal_len).sum())
            n_indel_te = int((te_df["sequence"].astype(str).str.len() != modal_len).sum())
            indel_te_pct = 100.0 * n_indel_te / len(te_seqs)

            all_cores, pref, suff = strip_conserved_flanks(tr_seqs + te_seqs)
            tr_cores = all_cores[: len(tr_seqs)]
            te_cores = all_cores[len(tr_seqs) :]

            verify_edit_classifier(tr_cores, te_cores)
            tiers = classify_edit_tiers(tr_cores, te_cores)

            near_mask = tiers <= 1
            far_mask = tiers >= 2
            exact_pct = 100.0 * float((tiers == 0).mean())
            f_e1_pct = 100.0 * float(near_mask.mean())
            n_near = int(near_mask.sum())
            n_far = int(far_mask.sum())

            y_tr = tr_df["target"].to_numpy(dtype=np.float64)
            y_te = te_df["target"].to_numpy(dtype=np.float64)

            t_fit = time.perf_counter()
            p_te, best_alpha, n_feats, cv_subsample_n = fit_kmer_ridge_cv(tr_cores, te_cores, y_tr)
            fit_s = round(time.perf_counter() - t_fit, 2)

            m_all = eval_metrics(y_te, p_te)
            m_near = eval_metrics(y_te[near_mask], p_te[near_mask]) if n_near >= MIN_STRATUM else None
            m_far = eval_metrics(y_te[far_mask], p_te[far_mask]) if n_far >= MIN_STRATUM else None

            if m_near is not None and m_far is not None:
                delta, ci_lo, ci_hi, n_boot_used = boot_gap(
                    y_te[near_mask], p_te[near_mask],
                    y_te[far_mask], p_te[far_mask],
                    SEED_BOOT + idx_s,
                )
            else:
                delta, ci_lo, ci_hi, n_boot_used = None, None, None, 0

            key = f"aav/{split_name}"
            entry = {
                "split": split_name,
                "key": key,
                "modal_len": modal_len,
                "prefix_stripped": pref,
                "suffix_stripped": suff,
                "core_len_min": int(min(len(s) for s in all_cores)),
                "core_len_max": int(max(len(s) for s in all_cores)),
                "n_train": len(tr_seqs),
                "n_test": len(te_seqs),
                "n_dropped": 0,
                "n_indel_train": n_indel_tr,
                "n_indel_test": n_indel_te,
                "indel_test_pct": round(indel_te_pct, 2),
                "exact_d0_pct": round(exact_pct, 4),
                "f_E1_pct": round(f_e1_pct, 2),
                "n_near": n_near,
                "n_far": n_far,
                "kmer_ridge": {
                    "alpha": best_alpha,
                    "n_features": n_feats,
                    "cv_subsample_n": cv_subsample_n,
                    "fit_s": fit_s,
                    "overall": {k: round(v, 4) for k, v in m_all.items()},
                    "near": {k: round(v, 4) for k, v in m_near.items()} if m_near else None,
                    "far": {k: round(v, 4) for k, v in m_far.items()} if m_far else None,
                    "delta_rho": round(delta, 4) if delta is not None else None,
                    "ci_95_lo": round(ci_lo, 4) if ci_lo is not None else None,
                    "ci_95_hi": round(ci_hi, 4) if ci_hi is not None else None,
                    "n_boot": n_boot_used,
                },
            }
            per_split[key] = entry
            rows.append({
                "key": key,
                "n_train": len(tr_seqs),
                "n_test": len(te_seqs),
                "n_indel_test": n_indel_te,
                "indel_test_pct": round(indel_te_pct, 2),
                "f_E1_pct": round(f_e1_pct, 2),
                "n_near": n_near,
                "n_far": n_far,
                "rho_overall": entry["kmer_ridge"]["overall"]["spearman"],
                "rho_near": entry["kmer_ridge"]["near"]["spearman"] if m_near else None,
                "rho_far": entry["kmer_ridge"]["far"]["spearman"] if m_far else None,
                "delta_rho": entry["kmer_ridge"]["delta_rho"],
                "ci_lo": entry["kmer_ridge"]["ci_95_lo"],
                "ci_hi": entry["kmer_ridge"]["ci_95_hi"],
            })
            print(
                f"{key:18s} n_te={len(te_seqs):6d} indel={indel_te_pct:5.1f}% "
                f"f_E1={f_e1_pct:6.2f}% rho={entry['kmer_ridge']['overall']['spearman']:.3f} "
                f"delta={entry['kmer_ridge']['delta_rho']}",
                flush=True,
            )

    f_e1_vals = [v["f_E1_pct"] for v in per_split.values()]
    deltas = [v["kmer_ridge"]["delta_rho"] for v in per_split.values() if v["kmer_ridge"]["delta_rho"] is not None]
    ci_pos = [
        v for v in per_split.values()
        if v["kmer_ridge"]["ci_95_lo"] is not None and v["kmer_ridge"]["ci_95_lo"] > 0
    ]
    rhos = [v["kmer_ridge"]["overall"]["spearman"] for v in per_split.values()]

    summary = {
        "n_splits": len(per_split),
        "n_dropped_total": 0,
        "n_over_5pct": sum(1 for x in f_e1_vals if x > 5.0),
        "f_E1_min": round(min(f_e1_vals), 2),
        "f_E1_max": round(max(f_e1_vals), 2),
        "n_strat": len(deltas),
        "n_near_gt_far": sum(1 for d in deltas if d > 0),
        "n_ci_pos": len(ci_pos),
        "med_delta": round(float(np.median(deltas)), 4),
        "mean_delta": round(float(np.mean(deltas)), 4),
        "med_rho": round(float(np.median(rhos)), 4),
    }

    payload = {
        "_run_id": "R-AAV_EDIT",
        "_script": "pipeline/aav_edit_eval.py",
        "_git_commit": commit,
        "_git_dirty": dirty,
        "_timestamp_utc": t0.isoformat(),
        "_wall_seconds": round(time.perf_counter() - wall, 2),
        "summary": summary,
        "per_split": per_split,
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    print(f"Summary: {summary}")
    print(f"Wrote {OUT} and {OUT_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
