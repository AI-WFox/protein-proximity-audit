#!/usr/bin/env python3
"""
pipeline/flip_eval.py — empirical and d_H-stratified evaluation across all 12
published single-protein FLIP splits (5 GB1 + 7 AAV).

WHY THIS RUN EXISTS
-------------------
R-BENCHLEAK measured f_H1 (share of modal-length test variants within Hamming
distance 1 of a training variant) across all 12 published FLIP single-protein
splits, finding 9 of 12 above 5% (spanning 0% to 99.89%). That audit is purely
descriptive: it does not show whether f_H1 predicts actual model performance or
whether performance inside a split collapses when d_H <= 1 test sequences are
separated from d_H >= 2 test sequences.

DESIGN
------
For each of the 12 published FLIP splits (GB1: 5 splits; AAV: 7 splits), using
the exact modal-length filtering of R-BENCHLEAK:
  1. Partition the test set into:
       - near_test: test variants with min d_H(x_test, Train) <= 1
       - far_test:  test variants with min d_H(x_test, Train) >= 2
  2. Fit two standard sequence baselines on Train ONLY (selecting Ridge alpha in
     {0.1, 1, 10, 100} by 5-fold CV inside Train; HistGB(max_iter=120,
     random_state=0) on dense ordinal variable sites):
       - One-hot Ridge regression (linear baseline)
       - Histogram gradient boosting (nonlinear tree baseline)
  3. Compute on Test (overall, near_test when n >= 20, far_test when n >= 20):
       - Spearman rank correlation (primary FLIP benchmark metric)
       - R^2
       - Enrichment@96 (top-5% test positives by fitness)
       - Exact stratified gap Delta_rho = rho_near - rho_far with 2,000-resample
         bootstrap 95% CI
  4. Across all 12 splits, compute Spearman(f_H1, rho_overall) for each model.

READING RULE (FIXED BEFORE EXECUTION)
-------------------------------------
  F1 PROXIMITY-DRIVEN: Across splits with both strata (n >= 20), median
     Delta_rho = rho_near - rho_far > 0 AND cross-split Spearman(f_H1, rho_overall)
     >= +0.50 for Ridge.
  F2 PARTIAL: Exactly one of the two conditions holds.
  F3 NULL: Neither condition holds.

Label status: EXPLORATORY, post hoc empirical FLIP benchmark audit.
Does not touch any locked confirmatory test.

Outputs:
  results/runs/R-FLIP_EVAL.json
  results/runs/R-FLIP_EVAL_per_split.csv
"""
from __future__ import annotations

import io
import json
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import arms as A  # noqa: E402  (pins OMP_NUM_THREADS=1)

RUNS = ROOT / "results" / "runs"
BENCH = ROOT / "results" / "benchmarks"
OUT = RUNS / "R-FLIP_EVAL.json"
OUT_CSV = RUNS / "R-FLIP_EVAL_per_split.csv"

K = 96
MIN_STRATUM = 20
N_BOOT = 2000
SEED_BOOT = 20261123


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


def encode_split(train_seqs: np.ndarray, test_seqs: np.ndarray):
    """Identify variable sites across train+test, build sparse one-hot, ordinal, and exact near mask."""
    all_seqs = np.concatenate([train_seqs, test_seqs])
    n_tr = len(train_seqs)
    L = len(all_seqs[0])
    arr = np.frombuffer("".join(all_seqs).encode("ascii"), dtype=np.uint8).reshape(len(all_seqs), L)
    var_cols = np.where((arr != arr[0]).any(axis=0))[0]
    Xv = arr[:, var_cols]
    X_tr_b = Xv[:n_tr]
    X_te_b = Xv[n_tr:]
    n_var = Xv.shape[1]

    # Exact d_H <= 1 membership via masked hash buckets
    tr_exact = {row.tobytes() for row in X_tr_b}
    tr_buckets = set()
    for row in X_tr_b:
        b = row.tobytes()
        for p in range(n_var):
            tr_buckets.add((p, b[:p] + b[p + 1:]))

    near_te = np.zeros(len(test_seqs), dtype=bool)
    exact_te = np.zeros(len(test_seqs), dtype=bool)
    for i, row in enumerate(X_te_b):
        b = row.tobytes()
        if b in tr_exact:
            exact_te[i] = True
            near_te[i] = True
            continue
        for p in range(n_var):
            if (p, b[:p] + b[p + 1:]) in tr_buckets:
                near_te[i] = True
                break

    # Encode ordinal + sparse one-hot relative to train modal residue
    uniq_b = sorted(set(Xv.ravel().tolist()))
    bmap = np.full(256, -1, dtype=np.int32)
    for j, bv in enumerate(uniq_b):
        bmap[bv] = j
    ord_all = bmap[Xv].astype(np.float64)
    n_aa = len(uniq_b)
    modal_tr = np.array([int(np.bincount(ord_all[:n_tr, k].astype(int)).argmax()) for k in range(n_var)])
    mut = (ord_all.astype(int) != modal_tr[None, :])
    rs, cs = np.nonzero(mut)
    cids = cs * n_aa + ord_all[rs, cs].astype(np.int32)
    Xs_all = csr_matrix((np.ones(len(rs), dtype=np.float32), (rs, cids)),
                        shape=(len(all_seqs), n_var * n_aa))

    return (Xs_all[:n_tr], ord_all[:n_tr], Xs_all[n_tr:], ord_all[n_tr:],
            near_te, exact_te, n_var)


def fit_ridge_cv(X_tr, y_tr):
    alphas = (0.1, 1.0, 10.0, 100.0)
    n_splits = min(5, max(2, len(y_tr) // 5))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=0)
    best_a, best_s = 1.0, -1e18
    for a in alphas:
        scores = []
        for tr, va in kf.split(X_tr):
            m = Ridge(alpha=a)
            m.fit(X_tr[tr], y_tr[tr])
            pred = m.predict(X_tr[va])
            ss_res = float(np.sum((y_tr[va] - pred) ** 2))
            ss_tot = float(np.sum((y_tr[va] - y_tr[va].mean()) ** 2))
            scores.append(1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0)
        ms = float(np.mean(scores))
        if ms > best_s:
            best_s = ms
            best_a = a
    m = Ridge(alpha=best_a)
    m.fit(X_tr, y_tr)
    return m, best_a


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    sp = float(spearmanr(y_true, y_pred).statistic) if np.ptp(y_pred) > 0 and np.ptp(y_true) > 0 else float("nan")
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
    return {"spearman": sp, "r2": r2, "precision_at_K": prec, "enrichment_at_K": enr, "base_rate": br}


def boot_gap(y_near: np.ndarray, p_near: np.ndarray, y_far: np.ndarray, p_far: np.ndarray, seed: int) -> tuple[float, float, float]:
    r_near = float(spearmanr(y_near, p_near).statistic) if np.ptp(p_near) > 0 else float("nan")
    r_far = float(spearmanr(y_far, p_far).statistic) if np.ptp(p_far) > 0 else float("nan")
    gap = r_near - r_far
    rng = np.random.default_rng(seed)
    n1, n2 = len(y_near), len(y_far)
    gs = []
    for _ in range(N_BOOT):
        i1 = rng.integers(0, n1, n1)
        i2 = rng.integers(0, n2, n2)
        s1 = spearmanr(y_near[i1], p_near[i1]).statistic
        s2 = spearmanr(y_far[i2], p_far[i2]).statistic
        if not (np.isnan(s1) or np.isnan(s2)):
            gs.append(float(s1 - s2))
    lo, hi = (float(np.percentile(gs, 2.5)), float(np.percentile(gs, 97.5))) if gs else (float("nan"), float("nan"))
    return gap, lo, hi


def main() -> int:
    t0 = datetime.now(timezone.utc)
    wall = time.perf_counter()
    commit, dirty = git_state()
    RUNS.mkdir(parents=True, exist_ok=True)

    rows = []
    per_split_out = {}

    for ds, zname in (("gb1", "gb1_splits.zip"), ("aav", "aav_splits.zip")):
        with zipfile.ZipFile(BENCH / zname) as zf:
            csvs = sorted(n for n in zf.namelist() if n.endswith(".csv") and "DS_Store" not in n)
            for cname in csvs:
                split_name = Path(cname).stem
                key = f"{ds}/{split_name}"
                df = pd.read_csv(io.BytesIO(zf.read(cname)))
                lens = df["sequence"].str.len()
                modal = int(lens.mode().iloc[0])
                n_drop = int((lens != modal).sum())
                dm = df[lens == modal].copy()
                tr_df = dm[dm["set"] == "train"]
                te_df = dm[dm["set"] == "test"]

                Xs_tr, Xo_tr, Xs_te, Xo_te, near_te, exact_te, n_var = encode_split(
                    tr_df["sequence"].to_numpy(), te_df["sequence"].to_numpy()
                )
                y_tr = tr_df["target"].to_numpy(dtype=np.float64)
                y_te = te_df["target"].to_numpy(dtype=np.float64)
                f_h1 = float(100.0 * near_te.mean())
                n_near = int(near_te.sum())
                n_far = int((~near_te).sum())

                # Model 1: One-hot Ridge
                t_m = time.perf_counter()
                m_ridge, best_alpha = fit_ridge_cv(Xs_tr, y_tr)
                p_ridge = m_ridge.predict(Xs_te)
                t_ridge = round(time.perf_counter() - t_m, 2)

                # Model 2: HistGB
                t_m = time.perf_counter()
                m_hgb = HistGradientBoostingRegressor(max_iter=120, max_depth=None, random_state=0)
                m_hgb.fit(Xo_tr, y_tr)
                p_hgb = m_hgb.predict(Xo_te)
                t_hgb = round(time.perf_counter() - t_m, 2)

                entry = {
                    "dataset": ds,
                    "split": split_name,
                    "n_train": int(len(y_tr)),
                    "n_test": int(len(y_te)),
                    "n_dropped_length_mismatch": n_drop,
                    "n_near_test": n_near,
                    "n_far_test": n_far,
                    "f_H1_pct": round(f_h1, 2),
                    "exact_dup_pct": round(float(100.0 * exact_te.mean()), 4),
                    "models": {},
                }

                for mname, pred, sec, extra in (
                    ("ridge", p_ridge, t_ridge, {"alpha": best_alpha}),
                    ("histgb", p_hgb, t_hgb, {"max_iter": 120}),
                ):
                    ov = eval_metrics(y_te, pred)
                    mrec = {"overall": ov, "seconds": sec, **extra}
                    if n_near >= MIN_STRATUM:
                        mrec["near"] = eval_metrics(y_te[near_te], pred[near_te])
                    else:
                        mrec["near"] = None
                    if n_far >= MIN_STRATUM:
                        mrec["far"] = eval_metrics(y_te[~near_te], pred[~near_te])
                    else:
                        mrec["far"] = None
                    if n_near >= MIN_STRATUM and n_far >= MIN_STRATUM:
                        gap, glo, ghi = boot_gap(y_te[near_te], pred[near_te], y_te[~near_te], pred[~near_te],
                                                 SEED_BOOT + len(rows))
                        mrec["delta_spearman_near_minus_far"] = gap
                        mrec["delta_spearman_ci"] = [glo, ghi]
                    else:
                        mrec["delta_spearman_near_minus_far"] = None
                        mrec["delta_spearman_ci"] = None
                    entry["models"][mname] = mrec
                    rows.append({
                        "split_key": key,
                        "dataset": ds,
                        "split": split_name,
                        "model": mname,
                        "n_train": int(len(y_tr)),
                        "n_test": int(len(y_te)),
                        "n_dropped": n_drop,
                        "f_H1_pct": round(f_h1, 2),
                        "n_near": n_near,
                        "n_far": n_far,
                        "rho_overall": ov["spearman"],
                        "r2_overall": ov["r2"],
                        "enr96_overall": ov["enrichment_at_K"],
                        "rho_near": mrec["near"]["spearman"] if mrec["near"] else np.nan,
                        "rho_far": mrec["far"]["spearman"] if mrec["far"] else np.nan,
                        "delta_rho": mrec["delta_spearman_near_minus_far"] if mrec["delta_spearman_near_minus_far"] is not None else np.nan,
                        "delta_ci_lo": mrec["delta_spearman_ci"][0] if mrec["delta_spearman_ci"] else np.nan,
                        "delta_ci_hi": mrec["delta_spearman_ci"][1] if mrec["delta_spearman_ci"] else np.nan,
                    })

                per_split_out[key] = entry
                r_ov = entry["models"]["ridge"]["overall"]["spearman"]
                r_dr = entry["models"]["ridge"]["delta_spearman_near_minus_far"]
                h_ov = entry["models"]["histgb"]["overall"]["spearman"]
                h_dr = entry["models"]["histgb"]["delta_spearman_near_minus_far"]
                dr_s = f"{r_dr:+.4f}" if r_dr is not None else "n/a"
                dh_s = f"{h_dr:+.4f}" if h_dr is not None else "n/a"
                print(f"  {key:20s} f_H1={f_h1:6.2f}%  Ridge rho={r_ov:+.4f} (d_near-far={dr_s})  "
                      f"HistGB rho={h_ov:+.4f} (d_near-far={dh_s})", flush=True)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_CSV, index=False)

    summary = {}
    for mname in ("ridge", "histgb"):
        sub = df_out[df_out["model"] == mname]
        corr_rho = spearmanr(sub["f_H1_pct"], sub["rho_overall"])
        corr_r2 = spearmanr(sub["f_H1_pct"], sub["r2_overall"])
        strat = sub.dropna(subset=["delta_rho"])
        n_pos_gap = int((strat["delta_rho"] > 0).sum())
        n_ci_pos = int((strat["delta_ci_lo"] > 0).sum())
        summary[mname] = {
            "spearman_fH1_vs_rho_overall": float(corr_rho.statistic),
            "spearman_fH1_vs_rho_p": float(corr_rho.pvalue),
            "spearman_fH1_vs_r2_overall": float(corr_r2.statistic),
            "n_splits_stratified": int(len(strat)),
            "n_splits_near_gt_far": n_pos_gap,
            "n_splits_ci_excludes_zero_positive": n_ci_pos,
            "median_delta_rho_near_minus_far": float(strat["delta_rho"].median()),
            "mean_delta_rho_near_minus_far": float(strat["delta_rho"].mean()),
        }

    r_sum = summary["ridge"]
    c1 = r_sum["median_delta_rho_near_minus_far"] > 0
    c2 = r_sum["spearman_fH1_vs_rho_overall"] >= 0.50
    verdict = ("F1 PROXIMITY-DRIVEN" if (c1 and c2) else
               "F2 PARTIAL" if (c1 or c2) else "F3 NULL")

    out = {
        "_run_id": "R-FLIP_EVAL",
        "_script": "pipeline/flip_eval.py",
        "_commit": commit,
        "_dirty_files_at_start": dirty,
        "_started": t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_finished": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_wall_clock_seconds": round(time.perf_counter() - wall, 1),
        "_source": "FLIP GB1 (5 splits) and AAV (7 splits), modal-length filtered per R-BENCHLEAK",
        "_min_stratum_n": MIN_STRATUM,
        "_label_status": "EXPLORATORY, post hoc empirical and d_H-stratified evaluation across all 12 FLIP splits. "
                         "Does not touch the locked confirmatory test.",
        "_reading_rule_fixed_before_run": {
            "F1": "median(rho_near - rho_far) > 0 AND cross-split Spearman(f_H1, rho_overall) >= +0.50 for Ridge",
            "F2": "exactly one condition holds",
            "F3": "neither condition holds",
        },
        "summary": summary,
        "per_split": per_split_out,
        "verdict": verdict,
    }
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\nSummary:")
    for mname, s in summary.items():
        print(f"  {mname:6s}: corr(f_H1, rho)={s['spearman_fH1_vs_rho_overall']:+.4f} (p={s['spearman_fH1_vs_rho_p']:.4g}), "
              f"near>far in {s['n_splits_near_gt_far']}/{s['n_splits_stratified']} "
              f"(CI>0 in {s['n_splits_ci_excludes_zero_positive']}), "
              f"median delta={s['median_delta_rho_near_minus_far']:+.4f}")
    print(f"  VERDICT: {verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
