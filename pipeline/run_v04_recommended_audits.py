#!/usr/bin/env python3
"""
pipeline/run_v04_recommended_audits.py — CPU-only fixed-depth stratification,
paired ranking-reversal CIs, and RamR top-96 biological case-study audits:

  1. Fixed-depth stratification on FLIP (GB1/AAV) and ProteinGym v1.3 (69 multi-mutant assays),
     separating pure single-step proximity from mutation-depth confounding (e.g., depth-2 double
     mutants with vs without a measured single-mutant parent).
  2. Paired bootstrap 95% CIs on FLIP model-ranking reversal margins (Ridge vs HistGB across
     overall, near, far) + concrete before/after demonstration of proximity control keeping
     the exact same test set (training-side d_H <= 1 removal) on gb1/three_vs_rest & aav/one_vs_many.
  3. Biological case study of top-96 ranked RamR variants + usability QC-pass vs true
     enantioselectivity margin decomposition across Split S1 models.

Outputs:
  results/runs/R-V04_RECOMMENDED.json
  results/runs/R-V04_FIXED_DEPTH.csv
  results/runs/R-V04_RAMR_CASE_STUDY.csv
"""
from __future__ import annotations

import io
import json
import math
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import arms as A  # noqa: E402
import flip_eval as FE  # noqa: E402
import proteingym_audit as PG  # noqa: E402
from run_v04_mandatory_experiments import exact_min_hamming, fit_resid_histgb  # noqa: E402

RUNS = ROOT / "results" / "runs"
BENCH = ROOT / "results" / "benchmarks"
OUT_JSON = RUNS / "R-V04_RECOMMENDED.json"

N_BOOT = 1000
MIN_STRAT = 20


def fast_spearman(y: np.ndarray, p: np.ndarray) -> float:
    if len(y) < 3 or np.ptp(y) == 0 or np.ptp(p) == 0:
        return float("nan")
    val = float(spearmanr(y, p).statistic)
    return val


def boot_gap_1k(y_n, p_n, y_f, p_f, seed=42):
    rn = fast_spearman(y_n, p_n)
    rf = fast_spearman(y_f, p_f)
    if math.isnan(rn) or math.isnan(rf):
        return float("nan"), float("nan"), float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n1, n2 = len(y_n), len(y_f)
    gs = []
    for _ in range(N_BOOT):
        i1 = rng.integers(0, n1, n1)
        i2 = rng.integers(0, n2, n2)
        s1 = fast_spearman(y_n[i1], p_n[i1])
        s2 = fast_spearman(y_f[i2], p_f[i2])
        if not (math.isnan(s1) or math.isnan(s2)):
            gs.append(s1 - s2)
    lo, hi = (float(np.percentile(gs, 2.5)), float(np.percentile(gs, 97.5))) if gs else (float("nan"), float("nan"))
    return rn, rf, rn - rf, lo, hi


def paired_model_diff_boot(y, p1, p2, seed=101):
    """Paired bootstrap 95% CI for rho(y, p1) - rho(y, p2) on identical test observations."""
    r1 = fast_spearman(y, p1)
    r2 = fast_spearman(y, p2)
    if math.isnan(r1) or math.isnan(r2):
        return {"rho_1": None, "rho_2": None, "diff": None, "ci_lo": None, "ci_hi": None, "sig": False}
    rng = np.random.default_rng(seed)
    n = len(y)
    ds = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        s1 = fast_spearman(y[idx], p1[idx])
        s2 = fast_spearman(y[idx], p2[idx])
        if not (math.isnan(s1) or math.isnan(s2)):
            ds.append(s1 - s2)
    lo, hi = float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))
    return {
        "rho_1": r1, "rho_2": r2, "diff": r1 - r2,
        "ci_lo": lo, "ci_hi": hi, "sig": bool(lo > 0 or hi < 0),
    }


def load_flip_split_modal(zpath: Path, member: str):
    with zipfile.ZipFile(zpath) as zf:
        df = pd.read_csv(io.BytesIO(zf.read(member)))
    lens = df["sequence"].str.len()
    modal_len = int(lens.mode().iloc[0])
    df = df[lens == modal_len].reset_index(drop=True)
    tr = df[df["set"] == "train"].reset_index(drop=True)
    te = df[df["set"] == "test"].reset_index(drop=True)
    return tr, te, modal_len


def main() -> int:
    t0 = time.time()
    print("=== Starting Fixed-Depth, Ranking-Reversal CI, and Case-Study Audits ===", flush=True)

    # =========================================================================
    # Fixed-depth stratification, paired reversal CIs, & before/after audit demo
    # =========================================================================
    print("\n--- Part 1: FLIP fixed-depth + paired reversal CIs + before/after audit demo ---", flush=True)
    flip_specs = [
        ("gb1", BENCH / "gb1_splits.zip", "splits/sampled.csv", "gb1/sampled"),
        ("gb1", BENCH / "gb1_splits.zip", "splits/low_vs_high.csv", "gb1/low_vs_high"),
        ("gb1", BENCH / "gb1_splits.zip", "splits/three_vs_rest.csv", "gb1/three_vs_rest"),
        ("gb1", BENCH / "gb1_splits.zip", "splits/two_vs_rest.csv", "gb1/two_vs_rest"),
        ("gb1", BENCH / "gb1_splits.zip", "splits/one_vs_rest.csv", "gb1/one_vs_rest"),
        ("aav", BENCH / "aav_splits.zip", "splits/sampled.csv", "aav/sampled"),
        ("aav", BENCH / "aav_splits.zip", "splits/one_vs_many.csv", "aav/one_vs_many"),
        ("aav", BENCH / "aav_splits.zip", "splits/low_vs_high.csv", "aav/low_vs_high"),
        ("aav", BENCH / "aav_splits.zip", "splits/two_vs_many.csv", "aav/two_vs_many"),
        ("aav", BENCH / "aav_splits.zip", "splits/seven_vs_many.csv", "aav/seven_vs_many"),
    ]

    # Determine WT sequences for GB1 (VDGV at the 4 sites) and AAV (modal sequence in train of one_vs_many)
    flip_fixed_depth_rows = []
    flip_paired_reversals = {}
    audit_demos = {}

    for ds, zp, mem, sp_key in flip_specs:
        tr, te, mlen = load_flip_split_modal(zp, mem)
        tr_seqs = tr["sequence"].to_numpy()
        te_seqs = te["sequence"].to_numpy()
        y_tr = tr["target"].to_numpy(dtype=np.float64)
        y_te = te["target"].to_numpy(dtype=np.float64)

        Xs_tr, Xo_tr, Xs_te, Xo_te, near_te, exact_te, n_var = FE.encode_split(tr_seqs, te_seqs)
        # Reference WT sequence: for GB1, sequence with WT VDGV (find row with min mutations or modal residue of train)
        # Better: use official WT residue (for GB1: VDGV = first sequence in one_vs_rest train? Actually modal residue
        # across variable sites of the full landscape or train one_vs_rest = WT!)
        modal_tr = np.array([int(np.bincount(Xo_tr[:, k].astype(int)).argmax()) for k in range(n_var)])
        if ds == "gb1":
            # In GB1 4-site scan, WT is VDGV; locate it if present or use exact modal of one_vs_rest
            wt_row = Xo_tr[0] if sp_key == "gb1/one_vs_rest" else modal_tr
            # Check exact VDGV string in tr_seqs/te_seqs:
            all_s = np.concatenate([tr_seqs, te_seqs])
            all_o = np.vstack([Xo_tr, Xo_te])
            # In FLIP GB1, the 4 mutated sites are 39,40,41,54 (VDGV -> find WT in full seq)
            # Use sequence matching VDGV if length 56: positions 38,39,40,53
            if mlen == 56:
                wt_matches = [i for i, s in enumerate(all_s) if s[38] == "V" and s[39] == "D" and s[40] == "G" and s[53] == "V"]
                wt_ref = all_o[wt_matches[0]] if wt_matches else modal_tr
            else:
                wt_ref = modal_tr
        else:
            # In FLIP AAV, WT is the unique depth-0 sequence (modal across the 28 variable sites)
            wt_ref = modal_tr

        te_depth = (Xo_te != wt_ref[None, :]).sum(axis=1)

        # Fit Ridge & HistGB identically to flip_eval.py
        m_ridge, best_a = FE.fit_ridge_cv(Xs_tr, y_tr)
        p_ridge = m_ridge.predict(Xs_te)
        m_hgb = HistGradientBoostingRegressor(max_iter=120, random_state=0).fit(Xo_tr, y_tr)
        p_hgb = m_hgb.predict(Xo_te)

        # Paired bootstrap CIs for HistGB - Ridge in overall, near, far
        n_near, n_far = int(near_te.sum()), int((~near_te).sum())
        if n_near >= MIN_STRAT and n_far >= MIN_STRAT:
            ov_c = paired_model_diff_boot(y_te, p_hgb, p_ridge, seed=11)
            nr_c = paired_model_diff_boot(y_te[near_te], p_hgb[near_te], p_ridge[near_te], seed=12)
            fr_c = paired_model_diff_boot(y_te[~near_te], p_hgb[~near_te], p_ridge[~near_te], seed=13)
            w_nr = "HistGB" if (nr_c["diff"] is not None and nr_c["diff"] > 0) else ("Ridge" if nr_c["diff"] is not None else None)
            w_fr = "HistGB" if (fr_c["diff"] is not None and fr_c["diff"] > 0) else ("Ridge" if fr_c["diff"] is not None else None)
            pt_flip = (w_nr is not None and w_fr is not None and w_nr != w_fr)
            sig_flip = bool(pt_flip and nr_c["sig"] and fr_c["sig"])
            flip_paired_reversals[sp_key] = {
                "f_H1_pct": 100.0 * n_near / len(y_te), "n_near": n_near, "n_far": n_far,
                "overall_hgb_minus_ridge": ov_c,
                "near_hgb_minus_ridge": nr_c,
                "far_hgb_minus_ridge": fr_c,
                "point_reversal_near_vs_far": pt_flip,
                "statistically_supported_reversal": sig_flip,
            }
            print(f"  FLIP paired CI {sp_key:18s}: near diff={nr_c['diff'] if nr_c['diff'] is not None else float('nan'):+.3f} (sig={nr_c['sig']}), "
                  f"far diff={fr_c['diff'] if fr_c['diff'] is not None else float('nan'):+.3f} (sig={fr_c['sig']}), pt_flip={pt_flip}, sig_flip={sig_flip}", flush=True)

        # Fixed-depth stratification on FLIP
        for d_val in sorted(np.unique(te_depth).tolist()):
            dm = te_depth == d_val
            nm = dm & near_te
            fm = dm & (~near_te)
            if int(nm.sum()) >= MIN_STRAT and int(fm.sum()) >= MIN_STRAT:
                rn, rf, dr, lo, hi = boot_gap_1k(y_te[nm], p_ridge[nm], y_te[fm], p_ridge[fm], seed=300 + int(d_val))
                flip_fixed_depth_rows.append({
                    "benchmark": "FLIP", "split": sp_key, "fixed_depth": int(d_val),
                    "n_near": int(nm.sum()), "n_far": int(fm.sum()),
                    "sd_y_near": float(y_te[nm].std()), "sd_y_far": float(y_te[fm].std()),
                    "rho_near": rn, "rho_far": rf, "delta_rho": dr, "ci_lo": lo, "ci_hi": hi,
                    "ci_pos": bool(lo > 0),
                })

        # Before/After Proximity Control Demo (keeping exact same test set by filtering train rows within d_H <= 1 of test)
        if sp_key in ("gb1/three_vs_rest", "aav/one_vs_many"):
            # Build exact d_H <= 1 mask on TRAIN rows relative to TEST
            L = len(tr_seqs[0])
            all_s = np.concatenate([tr_seqs, te_seqs])
            arr = np.frombuffer("".join(all_s).encode("ascii"), dtype=np.uint8).reshape(len(all_s), L)
            var_cols = np.where((arr != arr[0]).any(axis=0))[0]
            Xv = arr[:, var_cols]
            X_tr_b, X_te_b = Xv[:len(tr_seqs)], Xv[len(tr_seqs):]
            te_exact = {row.tobytes() for row in X_te_b}
            te_buckets = set()
            for row in X_te_b:
                b = row.tobytes()
                for p in range(Xv.shape[1]):
                    te_buckets.add((p, b[:p] + b[p + 1:]))
            tr_is_near_test = np.zeros(len(tr_seqs), dtype=bool)
            for i, row in enumerate(X_tr_b):
                b = row.tobytes()
                if b in te_exact:
                    tr_is_near_test[i] = True
                    continue
                for p in range(Xv.shape[1]):
                    if (p, b[:p] + b[p + 1:]) in te_buckets:
                        tr_is_near_test[i] = True
                        break
            keep_tr = ~tr_is_near_test
            tr_depth = (Xo_tr != wt_ref[None, :]).sum(axis=1)
            # Retrain Ridge & HistGB on strictly d_H >= 2 training rows, evaluate on IDENTICAL TEST SET!
            n_kept = int(keep_tr.sum())
            demo = {
                "n_train_before": int(len(tr_seqs)),
                "n_train_removed": int(tr_is_near_test.sum()),
                "n_train_after": n_kept,
                "pct_train_removed": 100.0 * float(tr_is_near_test.mean()),
                "n_test_unchanged": int(len(te_seqs)),
                "f_H1_before_pct": 100.0 * n_near / len(te_seqs),
                "f_H1_after_pct": 0.0,
                "train_depth_before_mean": float(tr_depth.mean()),
                "train_depth_after_mean": float(tr_depth[keep_tr].mean()) if n_kept else None,
                "train_y_before_mean": float(y_tr.mean()),
                "train_y_after_mean": float(y_tr[keep_tr].mean()) if n_kept else None,
                "before_ridge_rho": fast_spearman(y_te, p_ridge),
                "before_hgb_rho": fast_spearman(y_te, p_hgb),
                "before_hgb_minus_ridge": paired_model_diff_boot(y_te, p_hgb, p_ridge, seed=55),
            }
            if n_kept >= 20:
                m_r_after, _ = FE.fit_ridge_cv(Xs_tr[keep_tr], y_tr[keep_tr])
                p_r_after = m_r_after.predict(Xs_te)
                m_h_after = HistGradientBoostingRegressor(max_iter=120, random_state=0).fit(Xo_tr[keep_tr], y_tr[keep_tr])
                p_h_after = m_h_after.predict(Xo_te)
                demo["after_ridge_rho"] = fast_spearman(y_te, p_r_after)
                demo["after_hgb_rho"] = fast_spearman(y_te, p_h_after)
                demo["after_hgb_minus_ridge"] = paired_model_diff_boot(y_te, p_h_after, p_r_after, seed=56)
            audit_demos[sp_key] = demo
            print(f"  Audit Demo {sp_key}: removed {demo['n_train_removed']}/{demo['n_train_before']} train rows (same test n={demo['n_test_unchanged']}); "
                  f"Ridge {demo['before_ridge_rho']:.3f} -> {demo.get('after_ridge_rho')}, "
                  f"HistGB {demo['before_hgb_rho']:.3f} -> {demo.get('after_hgb_rho')}", flush=True)

    # =========================================================================
    # ProteinGym v1.3 Fixed-Depth Stratification across all 69 assays
    # =========================================================================
    print("\n--- Part 2: ProteinGym v1.3 Fixed-Depth Stratification (69 assays) ---", flush=True)
    pg_fixed_depth_rows = []
    with zipfile.ZipFile(PG.ZIP_PATH) as zf:
        csv_names = sorted(n for n in zf.namelist() if n.endswith(".csv"))
        for cname in csv_names:
            aid = Path(cname).stem
            df = pd.read_csv(io.BytesIO(zf.read(cname)))
            muts = [PG.parse_mutant(m) for m in df["mutant"].tolist()]
            depths = np.array([len(t) for t in muts], dtype=np.int32)
            y = df["DMS_score"].to_numpy(dtype=np.float64)
            X = PG.build_sparse_onehot(muts)

            # Mode 1: depth_1_vs_multi (train depth==1, test depth>=2), stratify by EXACT fixed depth k!
            tr_m = depths == 1
            te_m = depths >= 2
            if tr_m.sum() >= 10 and te_m.sum() >= 40:
                tr_muts = [muts[i] for i in np.nonzero(tr_m)[0]]
                te_idx = np.nonzero(te_m)[0]
                te_muts = [muts[i] for i in te_idx]
                tiers = PG.classify_mut_dH1(tr_muts, te_muts)
                near_te = tiers <= 1
                te_depths = depths[te_idx]
                # Check if ANY fixed depth has >= 20 near and >= 20 far
                valid_ks = [int(k) for k in np.unique(te_depths)
                            if int(((te_depths == k) & near_te).sum()) >= MIN_STRAT
                            and int(((te_depths == k) & (~near_te)).sum()) >= MIN_STRAT]
                if valid_ks:
                    m_r, _ = FE.fit_ridge_cv(X[tr_m], y[tr_m])
                    pred = m_r.predict(X[te_idx])
                    y_te_a = y[te_idx]
                    for k in valid_ks:
                        nm = (te_depths == k) & near_te
                        fm = (te_depths == k) & (~near_te)
                        rn, rf, dr, lo, hi = boot_gap_1k(y_te_a[nm], pred[nm], y_te_a[fm], pred[fm], seed=400 + k)
                        pg_fixed_depth_rows.append({
                            "benchmark": "ProteinGym_depth1", "split": aid, "fixed_depth": k,
                            "n_near": int(nm.sum()), "n_far": int(fm.sum()),
                            "sd_y_near": float(y_te_a[nm].std()), "sd_y_far": float(y_te_a[fm].std()),
                            "rho_near": rn, "rho_far": rf, "delta_rho": dr, "ci_lo": lo, "ci_hi": hi,
                            "ci_pos": bool(lo > 0),
                        })

            # Mode 2: fold_rand_multiples (official 5-fold CV), stratify by EXACT fixed depth k!
            if "fold_rand_multiples" in df.columns:
                folds = df["fold_rand_multiples"].to_numpy()
                oof_pred = np.full(len(df), np.nan)
                oof_near = np.zeros(len(df), dtype=bool)
                # Fast pre-check: check if any depth has any far potential
                for f_id in np.unique(folds):
                    fm_tr = folds != f_id
                    fm_te = folds == f_id
                    tr_muts_f = [muts[i] for i in np.nonzero(fm_tr)[0]]
                    te_idx_f = np.nonzero(fm_te)[0]
                    te_muts_f = [muts[i] for i in te_idx_f]
                    oof_near[te_idx_f] = (PG.classify_mut_dH1(tr_muts_f, te_muts_f) <= 1)
                valid_ks_cv = [int(k) for k in np.unique(depths)
                               if int(((depths == k) & oof_near).sum()) >= MIN_STRAT
                               and int(((depths == k) & (~oof_near)).sum()) >= MIN_STRAT]
                if valid_ks_cv:
                    for f_id in np.unique(folds):
                        fm_tr = folds != f_id
                        fm_te = folds == f_id
                        m_r, _ = FE.fit_ridge_cv(X[fm_tr], y[fm_tr])
                        oof_pred[fm_te] = m_r.predict(X[fm_te])
                    for k in valid_ks_cv:
                        nm = (depths == k) & oof_near
                        fm = (depths == k) & (~oof_near)
                        rn, rf, dr, lo, hi = boot_gap_1k(y[nm], oof_pred[nm], y[fm], oof_pred[fm], seed=500 + k)
                        pg_fixed_depth_rows.append({
                            "benchmark": "ProteinGym_randCV", "split": aid, "fixed_depth": k,
                            "n_near": int(nm.sum()), "n_far": int(fm.sum()),
                            "sd_y_near": float(y[nm].std()), "sd_y_far": float(y[fm].std()),
                            "rho_near": rn, "rho_far": rf, "delta_rho": dr, "ci_lo": lo, "ci_hi": hi,
                            "ci_pos": bool(lo > 0),
                        })

    all_fd = flip_fixed_depth_rows + pg_fixed_depth_rows
    df_fd = pd.DataFrame(all_fd)
    df_fd.to_csv(RUNS / "R-V04_FIXED_DEPTH.csv", index=False)

    fd_summary = {}
    for bmk, g in df_fd.groupby("benchmark"):
        drs = g["delta_rho"].dropna().to_numpy()
        p_w = float(wilcoxon(drs).pvalue) if len(drs) >= 5 else None
        fd_summary[bmk] = {
            "n_fixed_depth_strata": int(len(g)),
            "n_near_gt_far": int((drs > 0).sum()),
            "n_ci_pos": int(g["ci_pos"].sum()),
            "median_delta_rho": float(np.median(drs)),
            "mean_delta_rho": float(np.mean(drs)),
            "wilcoxon_p": p_w,
        }
        print(f"  Fixed-depth {bmk:20s}: n={len(g)} strata, near>far={(drs>0).sum()}/{len(g)} "
              f"(CI>0: {g['ci_pos'].sum()}), med_delta={np.median(drs):+.3f}, p={p_w}", flush=True)

    # =========================================================================
    # Biological Case Study of Top-Ranked RamR Variants + QC vs Selectivity Decomposition
    # =========================================================================
    print("\n--- Part 2: RamR Top-96 Usability QC vs Selectivity Margin & Biological Case Study ---", flush=True)
    lab = A.load_labels()
    wt = A.wild_type_seq()
    sp1 = A.load_split("S1-J70-01")
    data = A.build_data(sp1, lab, wt)
    draws_s1 = json.loads((RUNS / "budget_draws_S1.json").read_text(encoding="utf-8"))["draws"]

    i_te = np.asarray(sp1["_test_idx"], dtype=np.int64)
    i_src = np.asarray(sp1["_train_idx"], dtype=np.int64)
    i_pool = np.asarray(sp1["_budget_pool_idx"], dtype=np.int64)
    te_usable = lab["usable_1S-TIQ"].to_numpy()[i_te].astype(bool)
    te_seqs = lab["seq"].to_numpy()[i_te]
    te_margin = data["y_te"]
    te_pos = data["pos_te"]

    pre_hgb = A.pretrain_source(data)
    raw_te_hgb = pre_hgb.predict(data["Xo_te"].astype(np.float64))

    # Evaluate QC-pass rate and selectivity margin among QC-passing top-96 predictions across representative models
    b100_s0 = np.asarray(draws_s1["0|100"], dtype=np.int64)
    b500_s0 = np.asarray(draws_s1["0|500"], dtype=np.int64)
    rng0 = np.random.default_rng(10_000)
    sc_A500, _ = A.arm_A(data, b500_s0, rng0)
    sc_RH100 = fit_resid_histgb(data, b100_s0, pre_hgb, raw_te_hgb)

    # Joint binary LogReg at b=100 (seed 0)
    from scipy.sparse import vstack
    src_pos = lab["positive"].to_numpy()[i_src]
    pool_pos = lab["positive"].to_numpy()[i_pool]
    X_comb = vstack([data["Xs_src"], data["Xs_pool"][b100_s0]])
    y_comb = np.concatenate([src_pos.astype(int), pool_pos[b100_s0].astype(int)])
    w_comb = np.concatenate([np.ones(len(src_pos)), np.full(len(b100_s0), 10.0)])
    lr_m = LogisticRegression(C=1.0, max_iter=500, random_state=0).fit(X_comb, y_comb, sample_weight=w_comb)
    sc_LR100 = lr_m.predict_proba(data["Xs_te"])[:, 1]

    overall_qc_rate = float(te_usable.mean())
    overall_qc_margin_mean = float(te_margin[te_usable].mean())
    overall_all_margin_mean = float(te_margin.mean())

    qc_decomp = {
        "test_baseline": {
            "n_test": int(len(te_pos)),
            "n_usable_qc": int(te_usable.sum()),
            "qc_pass_rate_pct": 100.0 * overall_qc_rate,
            "mean_margin_all": overall_all_margin_mean,
            "mean_margin_qc_pass": overall_qc_margin_mean,
            "n_selective_pos": int(te_pos.sum()),
        },
        "models_seed0_top96": {},
    }
    for mname, sc in [
        ("source_only_histgb_b0", raw_te_hgb),
        ("resid_histgb_b100", sc_RH100),
        ("joint_logreg_b100", sc_LR100),
        ("target_only_b500", sc_A500),
    ]:
        top96 = np.argsort(-sc, kind="stable")[:96]
        t_qc = te_usable[top96]
        t_pos = te_pos[top96]
        t_mar = te_margin[top96]
        qc_decomp["models_seed0_top96"][mname] = {
            "true_hits": int(t_pos.sum()),
            "enrichment_at_96": float(t_pos.mean() / data["base_rate_test"]),
            "qc_pass_count": int(t_qc.sum()),
            "qc_pass_rate_pct": 100.0 * float(t_qc.mean()),
            "mean_margin_top96_all": float(t_mar.mean()),
            "mean_margin_top96_qc_pass": float(t_mar[t_qc].mean()) if t_qc.any() else None,
            "positive_rate_within_qc_pass_pct": 100.0 * float(t_pos[t_qc].mean()) if t_qc.any() else None,
        }
        d_m = qc_decomp["models_seed0_top96"][mname]
        print(f"  QC decomp {mname:22s}: hits={d_m['true_hits']:2d}/96, QC-pass={d_m['qc_pass_rate_pct']:.1f}% (base {100*overall_qc_rate:.1f}%), "
              f"margin(QC-pass)={d_m['mean_margin_top96_qc_pass']:+.3f} (base {overall_qc_margin_mean:+.3f}), "
              f"pos|QC={d_m['positive_rate_within_qc_pass_pct']:.1f}%", flush=True)

    # Biological case study table: top-ranked hits and instructive false positives from source_only_histgb & target_only_b500
    d_te_src = exact_min_hamming(data["Xo_te"][:, :194], data["Xo_src"][:, :194])
    d_te_b500 = exact_min_hamming(data["Xo_te"][:, :194], data["Xo_pool"][b500_s0, :194])

    def mut_string(seq: str) -> str:
        diffs = [f"{w}{i+1}{a}" for i, (w, a) in enumerate(zip(wt, seq[:len(wt)])) if w != a]
        if len(seq) < len(wt):
            diffs.append(f"stop@{len(seq)+1}")
        elif len(seq) > len(wt):
            diffs.append(f"+{len(seq)-len(wt)}ins")
        return ":".join(diffs) if diffs else "WT"

    def triplet_of(seq: str) -> str:
        mpos = {i + 1 for i, (w, a) in enumerate(zip(wt, seq[:len(wt)])) if w != a}
        if mpos & {86, 89, 93}:
            return "86-89-93 (contact, 3.67 A)"
        if mpos & {60, 64, 67}:
            return "60-64-67 (distal, 7.75 A)"
        return "other"

    case_rows = []
    for label_src, sc in [("source_only_histgb_b0", raw_te_hgb), ("target_only_b500", sc_A500)]:
        order = np.argsort(-sc, kind="stable")[:96]
        hits_i = [int(i) for i in order if te_pos[i]][:4]
        fps_i = [int(i) for i in order if not te_pos[i]][:3]
        for rank_kind, idxs in [("True hit", hits_i), ("False positive", fps_i)]:
            for idx_te in idxs:
                rk = int(np.where(order == idx_te)[0][0]) + 1
                case_rows.append({
                    "model": label_src, "outcome": rank_kind, "rank_in_top96": rk,
                    "mutations": mut_string(te_seqs[idx_te]),
                    "triplet": triplet_of(te_seqs[idx_te]),
                    "selectivity_margin_log10": round(float(te_margin[idx_te]), 3),
                    "qc_usable": bool(te_usable[idx_te]),
                    "d_min_source_EP": int(d_te_src[idx_te]),
                    "d_min_target_b500": int(d_te_b500[idx_te]),
                })
    df_case = pd.DataFrame(case_rows)
    df_case.to_csv(RUNS / "R-V04_RAMR_CASE_STUDY.csv", index=False)

    out = {
        "_run_id": "R-V04_RECOMMENDED",
        "_script": "pipeline/run_v04_recommended_audits.py",
        "_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "_wall_seconds": round(time.time() - t0, 2),
        "I5_fixed_depth_summary": fd_summary,
        "I5_fixed_depth_rows": all_fd,
        "I6_flip_paired_reversals": flip_paired_reversals,
        "I6_proximity_audit_demos": audit_demos,
        "I7_qc_vs_selectivity_decomp": qc_decomp,
        "I7_ramr_case_study": case_rows,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== Completed R-V04_RECOMMENDED.json in {time.time()-t0:.1f}s ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
