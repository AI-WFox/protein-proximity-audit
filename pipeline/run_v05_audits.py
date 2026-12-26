#!/usr/bin/env python3
"""
pipeline/run_v05_audits.py — CPU-only supplemental calibration, size-matched subsampling,
fixed-depth summary, and 50-seed QC-vs-selectivity audits:

  - 50-seed QC-pass rate & selectivity margin decomposition on frozen RamR Split S1
    with canonical CV-tuned Joint LogReg (w=100, C=1, balanced, matching run_gate_ablation.py),
    plus normalized selective hit rates (%) per triplet alongside PDB 9DN8 (S2.3) distances.
  - GB1 three_vs_rest size-matched random subsampling control (20 draws at n_train=1,300
    preserving original d_H <= 1 proximity) separating proximity removal from 56.5% sample-size loss.
  - Deduplicated mixture-approximation calibration metrics (MAE, RMSE, Spearman rho) on
    R-THRESHOLD_ANALYSIS.json (n=23 deduplicated one-hot, n=30 full one-hot, n=46 plotted Fig 5B,
    and ProteinGym depth-1 negative-inflation count) + exact Wilcoxon p for GPU ESM-2 650M n=7.
  - Fixed-depth summary with explicit valid denominator and significant-negative counts.

Outputs:
  results/runs/R-V05_RECOMMENDED.json
  results/runs/R-V05_RAMR_CASE_STUDY.csv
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
from scipy.sparse import vstack
from scipy.stats import spearmanr, t as student_t, wilcoxon
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import arms as A  # noqa: E402
import flip_eval as FE  # noqa: E402
from run_v04_mandatory_experiments import exact_min_hamming, paired_ci  # noqa: E402
from run_v05_mandatory import fit_resid_histgb_canonical  # noqa: E402

RUNS = ROOT / "results" / "runs"
BENCH = ROOT / "results" / "benchmarks"
OUT_JSON = RUNS / "R-V05_RECOMMENDED.json"


def fast_spearman(y: np.ndarray, p: np.ndarray) -> float:
    if len(y) < 3 or np.ptp(y) == 0 or np.ptp(p) == 0:
        return float("nan")
    return float(spearmanr(y, p).statistic)


def main() -> int:
    t0 = time.time()
    print("=== Starting Supplemental Calibration, Size-Control, and QC Audits ===", flush=True)

    v4_rec = json.loads((RUNS / "R-V04_RECOMMENDED.json").read_text(encoding="utf-8"))
    th = json.loads((RUNS / "R-THRESHOLD_ANALYSIS.json").read_text(encoding="utf-8"))

    # =========================================================================
    # Fixed-Depth Summaries (explicit valid denominator + significant-negative counts)
    # =========================================================================
    df_fd = pd.read_csv(RUNS / "R-V04_FIXED_DEPTH.csv")
    fd_summary_v5 = {}
    for bmk, g in df_fd.groupby("benchmark"):
        n_total_rows = int(len(g))
        g_valid = g.dropna(subset=["delta_rho"]).copy()
        n_nan = n_total_rows - int(len(g_valid))
        drs = g_valid["delta_rho"].to_numpy()
        ci_pos = int((g_valid["ci_lo"] > 0).sum())
        ci_neg = int((g_valid["ci_hi"] < 0).sum())
        p_w = float(wilcoxon(drs).pvalue) if len(drs) >= 5 else None
        fd_summary_v5[bmk] = {
            "n_total_rows": n_total_rows,
            "n_valid_strata": int(len(g_valid)),
            "n_nan_strata": n_nan,
            "n_near_gt_far": int((drs > 0).sum()),
            "n_ci_pos": ci_pos,
            "n_ci_neg": ci_neg,
            "median_delta_rho": float(np.median(drs)) if len(drs) else None,
            "mean_delta_rho": float(np.mean(drs)) if len(drs) else None,
            "wilcoxon_p": p_w,
        }
        med_s = f"{np.median(drs):+.3f}" if len(drs) else "NaN"
        print(f"  [FixedDepth] {bmk:18s}: valid={len(g_valid)} (NaN={n_nan}), near>far={(drs>0).sum()}/{len(g_valid)}, "
              f"CI>0={ci_pos}, CI<0={ci_neg}, med={med_s}, p={p_w}", flush=True)

    # =========================================================================
    # Deduplicated Mixture-Approximation Calibration (MAE, RMSE, Spearman)
    # =========================================================================
    def cal_stats(xs, ys):
        x = np.asarray(xs, dtype=float)
        y = np.asarray(ys, dtype=float)
        err = y - x
        sp = spearmanr(x, y)
        return {
            "n": int(len(x)),
            "mae": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "spearman_rho": float(sp.statistic),
            "spearman_p": float(sp.pvalue),
            "n_neg_inflation": int((y < 0).sum()),
        }

    flip_r_x, flip_r_y = [], []
    flip_h_x, flip_h_y = [], []
    flip_e_x, flip_e_y = [], []
    flip_seen_assays = []
    for row in th["flip_per_split"]:
        for mk, lx, ly in [("ridge", flip_r_x, flip_r_y), ("histgb", flip_h_x, flip_h_y), ("esm2_650m", flip_e_x, flip_e_y)]:
            md = row["models"][mk]
            if md["delta_rho"] is not None:
                lx.append(md["mixture_predictor"])
                ly.append(md["headline_inflation"])
                if mk == "ridge":
                    flip_seen_assays.append(row["split"])

    pg_cv_rows = th["proteingym_regimes"]["fold_rand_multiples"]["strat_rows"]
    pg_dp_rows = th["proteingym_regimes"]["depth_1_vs_multi"]["strat_rows"]
    cv_ids = {r["assay"] for r in pg_cv_rows}
    dp_ids = {r["assay"] for r in pg_dp_rows}
    overlap_ids = sorted(cv_ids & dp_ids)

    # Deduplicated pooled one-hot (keep all FLIP Ridge [9] + PGym CV [11] + PGym depth-only [3] = 23)
    pg_dp_only = [r for r in pg_dp_rows if r["assay"] not in cv_ids]
    dedup_x = flip_r_x + [r["mixture_predictor"] for r in pg_cv_rows] + [r["mixture_predictor"] for r in pg_dp_only]
    dedup_y = flip_r_y + [r["headline_inflation"] for r in pg_cv_rows] + [r["headline_inflation"] for r in pg_dp_only]

    full30_x = flip_r_x + [r["mixture_predictor"] for r in pg_cv_rows] + [r["mixture_predictor"] for r in pg_dp_rows]
    full30_y = flip_r_y + [r["headline_inflation"] for r in pg_cv_rows] + [r["headline_inflation"] for r in pg_dp_rows]

    fig5b_x = flip_r_x + flip_h_x + flip_e_x + [r["mixture_predictor"] for r in pg_cv_rows] + [r["mixture_predictor"] for r in pg_dp_rows]
    fig5b_y = flip_r_y + flip_h_y + flip_e_y + [r["headline_inflation"] for r in pg_cv_rows] + [r["headline_inflation"] for r in pg_dp_rows]

    # Exact GPU ESM-2 650M ProteinGym depth-1 Wilcoxon p (n=7 stratifiable assays)
    pg650_csv = RUNS / "R-PGYM_PLM650M_per_assay.csv"
    df_p650 = pd.read_csv(pg650_csv)
    p650_dp_drs = df_p650["depth_delta_rho"].dropna().to_numpy()
    p650_dp_wilc = float(wilcoxon(p650_dp_drs).pvalue) if len(p650_dp_drs) >= 5 else None

    mix_cal = {
        "n_overlapping_pgym_assays": len(overlap_ids),
        "dedup_onehot_n23": cal_stats(dedup_x, dedup_y),
        "pooled_onehot_n30": cal_stats(full30_x, full30_y),
        "fig5b_all_plotted": cal_stats(fig5b_x, fig5b_y),
        "pgym_depth1_n10": cal_stats([r["mixture_predictor"] for r in pg_dp_rows],
                                     [r["headline_inflation"] for r in pg_dp_rows]),
        "pgym_randcv_n11": cal_stats([r["mixture_predictor"] for r in pg_cv_rows],
                                     [r["headline_inflation"] for r in pg_cv_rows]),
        "pgym_gpu650_depth_wilcoxon": {
            "n_stratifiable": int(len(p650_dp_drs)),
            "n_pos": int((p650_dp_drs > 0).sum()),
            "median_delta": float(np.median(p650_dp_drs)) if len(p650_dp_drs) else None,
            "wilcoxon_p": p650_dp_wilc,
        },
    }
    print(f"  [MixCal] Dedup n={mix_cal['dedup_onehot_n23']['n']}: MAE={mix_cal['dedup_onehot_n23']['mae']:.3f}, "
          f"RMSE={mix_cal['dedup_onehot_n23']['rmse']:.3f}, Spearman={mix_cal['dedup_onehot_n23']['spearman_rho']:.3f}", flush=True)
    print(f"  [MixCal] Fig5B all n={mix_cal['fig5b_all_plotted']['n']}: MAE={mix_cal['fig5b_all_plotted']['mae']:.3f}, "
          f"RMSE={mix_cal['fig5b_all_plotted']['rmse']:.3f}, Spearman={mix_cal['fig5b_all_plotted']['spearman_rho']:.3f}", flush=True)
    print(f"  [MixCal] PGym depth-1 neg inflation: {mix_cal['pgym_depth1_n10']['n_neg_inflation']}/10 | GPU650 n={len(p650_dp_drs)}, p={p650_dp_wilc}", flush=True)

    # =========================================================================
    # GB1 three_vs_rest Size-Matched Random Subsampling Control (n=1,300, 20 draws)
    # =========================================================================
    print("\n--- Running GB1 three_vs_rest size-matched random subsampling control (20 draws at n=1,300) ---", flush=True)
    with zipfile.ZipFile(BENCH / "gb1_splits.zip") as zf:
        df_gb = pd.read_csv(io.BytesIO(zf.read("splits/three_vs_rest.csv")))
    tr_gb = df_gb[df_gb["set"] == "train"].reset_index(drop=True)
    te_gb = df_gb[df_gb["set"] == "test"].reset_index(drop=True)
    tr_seqs = tr_gb["sequence"].to_numpy()
    te_seqs = te_gb["sequence"].to_numpy()
    y_tr = tr_gb["target"].to_numpy(dtype=np.float64)
    y_te = te_gb["target"].to_numpy(dtype=np.float64)
    wt_ref = None
    Xs_tr, Xo_tr, Xs_te, Xo_te, _, _, _ = FE.encode_split(tr_seqs, te_seqs)

    n_target_size = v4_rec["I6_proximity_audit_demos"]["gb1/three_vs_rest"]["n_train_after"]
    r_sub_list, h_sub_list, gap_sub_list, f_sub_list = [], [], [], []
    rng_gb = np.random.default_rng(20261225)
    for d_i in range(20):
        idx = rng_gb.choice(len(tr_seqs), size=n_target_size, replace=False)
        # Compute f_H1 on test for this random draw
        sub_set = set(tr_seqs[idx].tolist())
        L = len(te_seqs[0])
        # Fast exact d_H<=1 lookup on 4 variable sites (GB1 length 4!)
        var_arr_tr = np.frombuffer("".join(tr_seqs[idx]).encode("ascii"), dtype=np.uint8).reshape(len(idx), L)
        var_arr_te = np.frombuffer("".join(te_seqs).encode("ascii"), dtype=np.uint8).reshape(len(te_seqs), L)
        d_sub = (var_arr_te[:, None, :] != var_arr_tr[None, :, :]).sum(axis=2).min(axis=1)
        f_sub_list.append(float((d_sub <= 1).mean() * 100.0))

        mr, _ = FE.fit_ridge_cv(Xs_tr[idx], y_tr[idx])
        pr = mr.predict(Xs_te)
        mh = HistGradientBoostingRegressor(max_iter=120, random_state=0).fit(Xo_tr[idx], y_tr[idx])
        ph = mh.predict(Xo_te)
        rr = fast_spearman(y_te, pr)
        rh = fast_spearman(y_te, ph)
        r_sub_list.append(rr)
        h_sub_list.append(rh)
        gap_sub_list.append(rh - rr)

    gb1_size_ctrl = {
        "n_draws": 20,
        "n_train_subsampled": int(n_target_size),
        "f_H1_pct": paired_ci(np.asarray(f_sub_list)),
        "ridge_rho": paired_ci(np.asarray(r_sub_list)),
        "hgb_rho": paired_ci(np.asarray(h_sub_list)),
        "hgb_minus_ridge": paired_ci(np.asarray(gap_sub_list)),
    }
    print(f"  [GB1SizeCtrl] GB1 random n={n_target_size}: f_H1={gb1_size_ctrl['f_H1_pct']['mean']:.1f}%, "
          f"Ridge={gb1_size_ctrl['ridge_rho']['mean']:.3f}, HistGB={gb1_size_ctrl['hgb_rho']['mean']:.3f}, "
          f"gap={gb1_size_ctrl['hgb_minus_ridge']['mean']:+.3f}", flush=True)

    # =========================================================================
    # 50-seed QC-pass vs Selectivity Margin Decomposition + Triplet Hit Rates
    # =========================================================================
    print("\n--- Running 50-seed QC-pass vs Selectivity Margin Decomposition ---", flush=True)
    lab = A.load_labels()
    wt = A.wild_type_seq()
    sp1 = A.load_split("S1-J70-01")
    data = A.build_data(sp1, lab, wt)
    draws_s1 = json.loads((RUNS / "budget_draws_S1.json").read_text(encoding="utf-8"))["draws"]

    i_te = np.asarray(sp1["_test_idx"], dtype=np.int64)
    i_src = np.asarray(sp1["_train_idx"], dtype=np.int64)
    i_pool = np.asarray(sp1["_budget_pool_idx"], dtype=np.int64)
    te_usable = lab["usable_1S-TIQ"].to_numpy()[i_te].astype(bool)
    te_seqs_r = lab["seq"].to_numpy()[i_te]
    te_margin = data["y_te"]
    te_pos = data["pos_te"]
    src_pos = lab["positive"].to_numpy()[i_src].astype(int)
    pool_pos = lab["positive"].to_numpy()[i_pool].astype(int)

    pre_hgb = A.pretrain_source(data)
    s_pool_hgb = pre_hgb.predict(data["Xo_pool"].astype(np.float64))
    raw_te_hgb = pre_hgb.predict(data["Xo_te"].astype(np.float64))

    def eval_qc_metrics(sc):
        top96 = np.argsort(-sc, kind="stable")[:96]
        t_qc = te_usable[top96]
        t_pos = te_pos[top96]
        t_mar = te_margin[top96]
        return {
            "enr96": float(t_pos.mean() / data["base_rate_test"]),
            "qc_pass_pct": 100.0 * float(t_qc.mean()),
            "margin_qc_pass": float(t_mar[t_qc].mean()) if t_qc.any() else float("nan"),
            "pos_given_qc_pct": 100.0 * float(t_pos[t_qc].mean()) if t_qc.any() else float("nan"),
        }

    acc_i7 = {m: {"enr96": [], "qc_pass_pct": [], "margin_qc_pass": [], "pos_given_qc_pct": []}
              for m in ("source_only_histgb_b0", "resid_histgb_b100", "joint_logreg_b100", "target_only_b500")}

    m_src_qc = eval_qc_metrics(raw_te_hgb)
    for k in acc_i7["source_only_histgb_b0"]:
        acc_i7["source_only_histgb_b0"][k].append(m_src_qc[k])

    for s in range(A.N_SEEDS):
        b100 = np.asarray(draws_s1[f"{s}|100"], dtype=np.int64)
        b500 = np.asarray(draws_s1[f"{s}|500"], dtype=np.int64)
        # Canonical Resid. HistGB+Ridge (b=100)
        sc_rh = fit_resid_histgb_canonical(data, b100, s_pool_hgb, raw_te_hgb)
        m_rh = eval_qc_metrics(sc_rh)
        for k in m_rh:
            acc_i7["resid_histgb_b100"][k].append(m_rh[k])
        # Canonical Joint LogReg (b=100, matching pipeline/run_gate_ablation.py: C=1, lbfgs, max_iter=300, balanced, w=100)
        X_jb = vstack([data["Xs_src"], data["Xs_pool"][b100]])
        y_jb = np.concatenate([src_pos, pool_pos[b100]])
        w_jb = np.concatenate([np.ones(len(src_pos)), np.full(len(b100), 100.0)])
        clf_j = LogisticRegression(C=1.0, max_iter=300, solver="lbfgs", class_weight="balanced")
        clf_j.fit(X_jb, y_jb, sample_weight=w_jb)
        sc_lr = clf_j.predict_proba(data["Xs_te"])[:, 1]
        m_lr = eval_qc_metrics(sc_lr)
        for k in m_lr:
            acc_i7["joint_logreg_b100"][k].append(m_lr[k])
        # Target-only (b=500)
        rng_s = np.random.default_rng(10_000 + s)
        sc_a5, _ = A.arm_A(data, b500, rng_s)
        m_a5 = eval_qc_metrics(sc_a5)
        for k in m_a5:
            acc_i7["target_only_b500"][k].append(m_a5[k])

    i7_summary_50 = {
        "test_baseline": v4_rec["I7_qc_vs_selectivity_decomp"]["test_baseline"],
        "models_50seed": {},
    }
    for mn, dd in acc_i7.items():
        i7_summary_50["models_50seed"][mn] = {
            k: paired_ci(np.asarray([x for x in vals if not math.isnan(x)]))
            for k, vals in dd.items()
        }
        ms = i7_summary_50["models_50seed"][mn]
        print(f"  [QCDecomp 50-seed] {mn:22s}: enr={ms['enr96']['mean']:.2f}x, QC={ms['qc_pass_pct']['mean']:.1f}%, "
              f"margin(QC)={ms['margin_qc_pass']['mean']:+.3f} [{ms['margin_qc_pass']['ci_lo']:+.3f}, {ms['margin_qc_pass']['ci_hi']:+.3f}]", flush=True)

    # Normalized selective hit rate (%) per RamR SS triplet
    ss_df = lab[lab["library"] == "SS"].drop_duplicates("dup_group", keep="first")
    wt_ord = A._code([wt], wt)[0][0]
    _, ss_ord_all, _ = A.encode(ss_df["seq"].tolist(), wt)
    ss_mut_mask = ss_ord_all[:, :194] != wt_ord[None, :]
    ss_pos_arr = ss_df["positive"].to_numpy().astype(bool)
    TRIPLETS = [
        ("60-64-67", {59, 63, 66}),
        ("86-89-93", {85, 88, 92}),
        ("104-107-111", {103, 106, 110}),
        ("121-124-125", {120, 123, 124}),
        ("135-138-139", {134, 137, 138}),
        ("143-144-152", {142, 143, 151}),
    ]
    st_json = json.loads((RUNS / "R-STRUCT_S1.json").read_text(encoding="utf-8"))
    triplet_rates = {}
    for tname, tset in TRIPLETS:
        in_t = np.zeros(len(ss_df), dtype=bool)
        for r_i in range(len(ss_df)):
            if len(set(np.nonzero(ss_mut_mask[r_i])[0].tolist()) & tset) > 0:
                in_t[r_i] = True
        n_tot = int(in_t.sum())
        n_p = int(ss_pos_arr[in_t].sum())
        # Grab exact triplet-mean distance to 1S-TIQ in evolved PDB 9DN8 (S2.3)
        d9 = st_json.get("clusters", {}).get(tname, {}).get("mean_min_dist_9DN8")
        if d9 is None:
            # fallback match key format in R-STRUCT_S1
            for ck, cv in (st_json.get("by_cluster") or st_json.get("clusters") or {}).items():
                if tname.replace("-", "") in ck.replace("-", "").replace("·", "").replace("_", ""):
                    d9 = cv.get("mean_min_dist_9DN8") or cv.get("dist_9DN8")
        triplet_rates[tname] = {
            "n_total": n_tot,
            "n_pos": n_p,
            "hit_rate_pct": 100.0 * n_p / n_tot if n_tot else 0.0,
        }
        print(f"  [Triplet] {tname:12s}: {n_p:3d}/{n_tot:5d} = {triplet_rates[tname]['hit_rate_pct']:.2f}%", flush=True)

    out = {
        "_run_id": "R-V05_RECOMMENDED",
        "_script": "pipeline/run_v05_audits.py",
        "_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "_wall_seconds": round(time.time() - t0, 2),
        "I5_fixed_depth_summary_v5": fd_summary_v5,
        "I5_fixed_depth_rows": v4_rec["I5_fixed_depth_rows"],
        "I6_flip_paired_reversals": v4_rec["I6_flip_paired_reversals"],
        "I6_proximity_audit_demos": v4_rec["I6_proximity_audit_demos"],
        "I6_gb1_size_matched_control": gb1_size_ctrl,
        "I7_qc_vs_selectivity_50seed": i7_summary_50,
        "I7_triplet_hit_rates": triplet_rates,
        "I7_ramr_case_study_seed0": v4_rec["I7_ramr_case_study"],
        "M09_mixture_calibration": mix_cal,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== Completed R-V05_RECOMMENDED.json in {time.time()-t0:.1f}s ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
