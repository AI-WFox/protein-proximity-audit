#!/usr/bin/env python3
"""
pipeline/run_v05_mandatory.py — Unified CPU-only counterfactual, symmetric LOTO/L2TO
confirmation, test-set bootstrap CI, and BH-FDR analysis:

  - Exact hyperparameter grid & per-fold CV objective matching pipeline/run_transfer_strong.py
    (alphas=(0.1,1,10,100,1000) scoring R2 on y for resid_histgb; mean fold R2 on y for joint_ridge),
    ensuring exact agreement across all tables and figures.
  - Saves exact per-seed f_H1(T_b, E) and f_H1(T_S U T_b, E) at b=20 alongside b=100 and b=500.
  - Symmetric source proximity control (removing per-split d_H <= 1 EP rows under strict_dH_ge_2)
    with 5 pre-specified LOTO triplets (>=20 positives) plus LOTO_143-144-152 (3 positives)
    stored separately as an underpowered diagnostic.
  - Test-set bootstrap 95% CIs (resampling frozen E) for key b=0 and b=500 contrasts,
    plus Benjamini-Hochberg FDR q-values across all 8 DiD contrasts.

Outputs:
  results/runs/R-V05_MANDATORY.json
  results/runs/R-V05_B500_COUNTERFACTUAL_per_seed.csv
  results/runs/R-V05_CONFIRMATION_SPLITS.csv
  results/runs/R-V05_B20_PROXIMITY_per_seed.csv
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import arms as A  # noqa: E402
from run_transfer_strong import JointRidgeSolver, cv_splits_grouped, r2_score_safe  # noqa: E402
from run_v04_mandatory_experiments import (  # noqa: E402
    _augment_csr,
    arm_B_detailed,
    build_intermediate_5pct_draw,
    build_matched_far_draw,
    distance_bins,
    draw_covariates,
    exact_min_hamming,
    fast_woodbury_solve,
    full_metrics,
    paired_ci,
    paired_perm_p,
)

RUNS = ROOT / "results" / "runs"
OUT_JSON = RUNS / "R-V05_MANDATORY.json"


def bh_fdr(pvals: list[float]) -> list[float]:
    """Benjamini-Hochberg step-up adjusted q-values preserving input order."""
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    ranked = np.asarray([pvals[i] for i in order], dtype=np.float64)
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        val = min(prev, ranked[i] * m / (i + 1))
        q[i] = val
        prev = val
    out = [0.0] * m
    for idx_pos, orig_i in enumerate(order):
        out[int(orig_i)] = float(q[idx_pos])
    return out


def fit_resid_histgb_canonical(data, bidx, s_pool_hgb, s_te_hgb):
    """Exact match to pipeline/run_transfer_strong.py::fit_residual_ridge."""
    if len(bidx) == 0:
        return s_te_hgb.copy()
    Xs_b = data["Xs_pool"][bidx]
    s_b = s_pool_hgb[bidx]
    y_b = data["y_pool"][bidx]
    grp_b = data["grp_pool"][bidx]
    r_b = y_b - s_b
    splits = cv_splits_grouped(grp_b)
    alphas = (0.1, 1.0, 10.0, 100.0, 1000.0)
    best_a, best_cv = 10.0, -1e18
    for a in alphas:
        sc = []
        for tr, va in splits:
            m = Ridge(alpha=a)
            m.fit(Xs_b[tr], r_b[tr])
            pred = s_b[va] + m.predict(Xs_b[va])
            sc.append(r2_score_safe(y_b[va], pred))
        ms = float(np.mean(sc))
        if ms > best_cv:
            best_cv = ms
            best_a = a
    m_full = Ridge(alpha=best_a)
    m_full.fit(Xs_b, r_b)
    return s_te_hgb + m_full.predict(data["Xs_te"])


def fit_joint_ridge_canonical(solver: JointRidgeSolver, data, bidx):
    """Exact match to pipeline/run_transfer_strong.py T_joint_ridge CV objective (mean fold R2 on y)."""
    if len(bidx) == 0:
        beta = solver.beta_src[10.0]
        return np.asarray(data["Xs_te"] @ beta[:-1]).ravel() + beta[-1]
    U_b = _augment_csr(data["Xs_pool"][bidx])
    y_b = data["y_pool"][bidx].astype(np.float64)
    grp_b = data["grp_pool"][bidx]
    splits = cv_splits_grouped(grp_b)
    best_cfg, best_cv = (10.0, 100.0), -1e18
    for a in solver.alphas:
        fold_cache = []
        for tr, va in splits:
            U_tr = U_b[tr]
            AU_T = (U_tr @ solver.invA[a]).T
            M0 = np.asarray(U_tr @ AU_T)
            fold_cache.append((tr, va, U_tr, AU_T, M0))
        for w in (1.0, 10.0, 100.0, 1000.0):
            sc = []
            for tr, va, U_tr, AU_T, M0 in fold_cache:
                beta = fast_woodbury_solve(solver, a, w, U_tr, y_b[tr], AU_T=AU_T, M0=M0)
                pred = np.asarray(U_b[va] @ beta).ravel()
                sc.append(r2_score_safe(y_b[va], pred))
            ms = float(np.mean(sc))
            if ms > best_cv:
                best_cv = ms
                best_cfg = (a, w)
    beta_full = fast_woodbury_solve(solver, best_cfg[0], best_cfg[1], U_b, y_b)
    return np.asarray(data["Xs_te"] @ beta_full[:-1]).ravel() + beta_full[-1]


def test_set_boot_enr(score: np.ndarray, pos: np.ndarray, K: int = 96, n_boot: int = 1000, seed: int = 42) -> dict:
    """Test-set bootstrap CI resampling the frozen test set E (reflects test-set sampling error)."""
    rng = np.random.default_rng(seed)
    n = len(pos)
    obs_base = float(pos.mean())
    top = np.argpartition(-score, K - 1)[:K]
    obs_p96 = float(pos[top].mean())
    obs_enr = obs_p96 / obs_base if obs_base > 0 else float("nan")
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        pb = pos[idx]
        br = pb.mean()
        if br <= 0:
            continue
        sb = score[idx]
        tk = np.argpartition(-sb, K - 1)[:K]
        boots.append(float(pb[tk].mean() / br))
    return {
        "n_boot": int(n_boot),
        "enr96": obs_enr,
        "ci_lo": float(np.percentile(boots, 2.5)),
        "ci_hi": float(np.percentile(boots, 97.5)),
    }


def test_set_boot_diff_enr(score1: np.ndarray, score2: np.ndarray, pos: np.ndarray, K: int = 96, n_boot: int = 1000, seed: int = 43) -> dict:
    """Test-set bootstrap CI for enrichment@K(score1) - enrichment@K(score2) resampling E."""
    rng = np.random.default_rng(seed)
    n = len(pos)
    obs_base = float(pos.mean())
    t1 = np.argpartition(-score1, K - 1)[:K]
    t2 = np.argpartition(-score2, K - 1)[:K]
    obs_diff = float((pos[t1].mean() - pos[t2].mean()) / obs_base)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        pb = pos[idx]
        br = pb.mean()
        if br <= 0:
            continue
        k1 = np.argpartition(-score1[idx], K - 1)[:K]
        k2 = np.argpartition(-score2[idx], K - 1)[:K]
        boots.append(float((pb[k1].mean() - pb[k2].mean()) / br))
    return {
        "n_boot": int(n_boot),
        "diff_enr96": obs_diff,
        "ci_lo": float(np.percentile(boots, 2.5)),
        "ci_hi": float(np.percentile(boots, 97.5)),
    }


def main() -> int:
    t_start = time.time()
    print("=== Starting Unified Counterfactual and Symmetric Confirmation Analyses ===", flush=True)

    lab = A.load_labels()
    wt = A.wild_type_seq()
    sp1 = A.load_split("S1-J70-01")
    data = A.build_data(sp1, lab, wt)
    draws_s1 = json.loads((RUNS / "budget_draws_S1.json").read_text(encoding="utf-8"))["draws"]

    i_pool = np.asarray(sp1["_budget_pool_idx"], dtype=np.int64)
    wt_ord = A._code([wt], wt)[0][0]
    Xo_src194 = data["Xo_src"][:, :194]
    Xo_te194 = data["Xo_te"][:, :194]
    Xo_pool194 = data["Xo_pool"][:, :194]
    pool_pos = lab["positive"].to_numpy()[i_pool].astype(bool)
    pool_depth = (Xo_pool194 != wt_ord[None, :]).sum(axis=1)

    d_te_to_src = exact_min_hamming(Xo_te194, Xo_src194)
    d_pool_to_te = exact_min_hamming(Xo_pool194, Xo_te194)
    pool_near_idx = np.nonzero(d_pool_to_te <= 1)[0]
    pool_far_idx = np.nonzero(d_pool_to_te >= 2)[0]
    test_groups_set = set(np.unique(data["grp_pool"][pool_near_idx]).tolist())

    # Precompute coverage mask for build_intermediate_5pct_draw (same fast sparse logic)
    from run_v04_mandatory_experiments import _wt_mut_matrices
    Mp_near, Xp_near, mp_near = _wt_mut_matrices(Xo_pool194[pool_near_idx])
    Mt, Xt, mt = _wt_mut_matrices(Xo_te194)
    Mt_T = Mt.T.tocsc()
    Xt_T = Xt.T.tocsc()
    d_pool_to_te_le1_mask: dict[int, np.ndarray] = {}
    for s_i in range(0, len(pool_near_idx), 512):
        e_i = min(len(pool_near_idx), s_i + 512)
        sp_pos = (Mp_near[s_i:e_i] @ Mt_T).toarray()
        sp_aa = (Xp_near[s_i:e_i] @ Xt_T).toarray()
        d_blk = mp_near[s_i:e_i, None] + mt[None, :] - np.rint(sp_pos + sp_aa).astype(np.int16)
        for off in range(e_i - s_i):
            d_pool_to_te_le1_mask[int(pool_near_idx[s_i + off])] = d_blk[off] <= 1

    # Save exact per-seed b=20 proximity CSV (50 seeds)
    b20_rows = []
    for s in range(A.N_SEEDS):
        bidx = np.asarray(draws_s1[f"{s}|20"], dtype=np.int64)
        d_tb = exact_min_hamming(Xo_te194, Xo_pool194[bidx])
        d_un = np.minimum(d_te_to_src, d_tb)
        b20_rows.append({
            "seed": s,
            "f_H1_target_pct": float((d_tb <= 1).mean() * 100.0),
            "f_H1_union_pct": float((d_un <= 1).mean() * 100.0),
        })
    pd.DataFrame(b20_rows).to_csv(RUNS / "R-V05_B20_PROXIMITY_per_seed.csv", index=False)
    print("  Saved R-V05_B20_PROXIMITY_per_seed.csv", flush=True)

    # Pretrain canonical source models
    pre_histgb = A.pretrain_source(data)
    s_pool_hgb = pre_histgb.predict(data["Xo_pool"].astype(np.float64))
    raw_te_histgb = pre_histgb.predict(data["Xo_te"].astype(np.float64))

    solver_ridge = JointRidgeSolver(data["Xs_src"], data["y_src"], alphas=(1.0, 10.0, 100.0))
    beta_src_ridge = solver_ridge.beta_src[10.0]
    raw_te_ridge = np.asarray(data["Xs_te"] @ beta_src_ridge[:-1]).ravel() + beta_src_ridge[-1]

    m_src_histgb = full_metrics(raw_te_histgb, data["y_te"], data["pos_te"], data["base_rate_test"])
    m_src_ridge = full_metrics(raw_te_ridge, data["y_te"], data["pos_te"], data["base_rate_test"])
    boot_src_hgb = test_set_boot_enr(raw_te_histgb, data["pos_te"], K=96, n_boot=1000, seed=42)
    print(f"  Source-only HistGB: {m_src_histgb['enr_at_96']:.4f}x (test-set 95% CI [{boot_src_hgb['ci_lo']:.2f}x, {boot_src_hgb['ci_hi']:.2f}x])", flush=True)

    # Unified Budget-500 (3 regimes) and Budget-100 (2 regimes) counterfactual
    print("\n--- Running Unified Budget-500 & Budget-100 Counterfactual (50 paired seeds) ---", flush=True)
    cf_rows = []
    cov_records = {}
    stratum_hits_b500 = {
        reg: {m: {"near_hits": [], "far_hits": [], "near_pos_avail": [], "far_pos_avail": [], "total_hits": []}
              for m in ("target_only", "recal_1d", "recal_1d_pos", "joint_ridge", "resid_histgb")}
        for reg in ("original", "dH_ge_2_matched")
    }
    ctrl_scores_acc = {m: np.zeros(data["n_te"], dtype=np.float64)
                       for m in ("target_only", "joint_ridge", "resid_histgb")}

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

                rng_m = np.random.default_rng(10_000 + s)
                s_A, _ = A.arm_A(data, bidx, rng_m)
                s_B, s_Bpos, _ = arm_B_detailed(data, bidx, pre_histgb, raw_te_histgb)
                s_JR = fit_joint_ridge_canonical(solver_ridge, data, bidx)
                s_RH = fit_resid_histgb_canonical(data, bidx, s_pool_hgb, raw_te_histgb)

                if budget == 500 and reg_name == "dH_ge_2_matched":
                    ctrl_scores_acc["target_only"] += s_A / A.N_SEEDS
                    ctrl_scores_acc["joint_ridge"] += s_JR / A.N_SEEDS
                    ctrl_scores_acc["resid_histgb"] += s_RH / A.N_SEEDS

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
                    if budget == 500 and reg_name in ("original", "dH_ge_2_matched"):
                        top96 = np.argpartition(-sc, 95)[:96]
                        d_ref = d_te_tb if mname == "target_only" else d_te_un
                        near_m = d_ref <= 1
                        far_m = d_ref >= 2
                        top_mask = np.zeros(data["n_te"], dtype=bool)
                        top_mask[top96] = True
                        sh = stratum_hits_b500[reg_name][mname]
                        nh = int((top_mask & near_m & data["pos_te"]).sum())
                        fh = int((top_mask & far_m & data["pos_te"]).sum())
                        sh["near_hits"].append(nh)
                        sh["far_hits"].append(fh)
                        sh["total_hits"].append(nh + fh)
                        sh["near_pos_avail"].append(int((near_m & data["pos_te"]).sum()))
                        sh["far_pos_avail"].append(int((far_m & data["pos_te"]).sum()))
            if (s + 1) % 10 == 0:
                print(f"  b={budget} seed {s+1}/{A.N_SEEDS} done ({time.time()-t_start:.0f}s)", flush=True)

    df_cf = pd.DataFrame(cf_rows)
    df_cf.to_csv(RUNS / "R-V05_B500_COUNTERFACTUAL_per_seed.csv", index=False)

    # Verify exact match with R-TRANSFER_STRONG_S1.json
    ts_ref = json.loads((RUNS / "R-TRANSFER_STRONG_S1.json").read_text(encoding="utf-8"))["summary"]
    orig_500 = df_cf[(df_cf.budget == 500) & (df_cf.regime == "original")]
    for m_v5, m_ts in [("joint_ridge", "T_joint_ridge"), ("resid_histgb", "T_resid_histgb")]:
        v5_val = float(orig_500[orig_500.model == m_v5].enr_at_96.mean())
        ts_val = float(ts_ref[m_ts]["per_budget"]["b500"]["mean_enrichment"])
        print(f"  [PARITY CHECK] b=500 orig {m_v5}: unified={v5_val:.4f}x vs R-TRANSFER_STRONG={ts_val:.4f}x (|diff|={abs(v5_val-ts_val):.4f}x)", flush=True)

    # Aggregate Counterfactual + DiD + BH-FDR q-values + Test-set bootstrap CIs
    cf_summary = {}
    all_did_keys, all_did_pvals = [], []
    for budget in (500, 100):
        bk = f"b{budget}"
        cf_summary[bk] = {"regimes": {}, "covariate_balance": {}, "did_contrasts": {}}
        sub_b = df_cf[df_cf.budget == budget]
        for reg_name, g_r in sub_b.groupby("regime"):
            dfc = pd.DataFrame(cov_records[bk][reg_name])
            cf_summary[bk]["covariate_balance"][reg_name] = {
                col: {"mean": float(dfc[col].mean()), "sd": float(dfc[col].std())}
                for col in dfc.columns
            }
            reg_out = {}
            piv_p96 = g_r.pivot(index="seed", columns="model", values="P_at_96")
            piv_enr = g_r.pivot(index="seed", columns="model", values="enr_at_96")
            for mname, gm in g_r.groupby("model"):
                src_ref_p96 = m_src_ridge["P_at_96"] if mname == "joint_ridge" else m_src_histgb["P_at_96"]
                diff_vs_A_p96 = piv_p96[mname].to_numpy() - piv_p96["target_only"].to_numpy()
                diff_vs_src_p96 = piv_p96[mname].to_numpy() - src_ref_p96
                diff_vs_A_enr = piv_enr[mname].to_numpy() - piv_enr["target_only"].to_numpy()
                diff_vs_src_enr = piv_enr[mname].to_numpy() - (src_ref_p96 / data["base_rate_test"])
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
                    "source_benefit_vs_target_only_P96": paired_ci(diff_vs_A_p96),
                    "adaptation_benefit_vs_source_only_P96": paired_ci(diff_vs_src_p96),
                    "source_benefit_vs_target_only_enr": paired_ci(diff_vs_A_enr),
                    "adaptation_benefit_vs_source_only_enr": paired_ci(diff_vs_src_enr),
                }
            cf_summary[bk]["regimes"][reg_name] = reg_out

        p_orig = sub_b[sub_b.regime == "original"].pivot(index="seed", columns="model", values="P_at_96")
        p_ctrl = sub_b[sub_b.regime == "dH_ge_2_matched"].pivot(index="seed", columns="model", values="P_at_96")
        for mname in ("recal_1d", "recal_1d_pos", "joint_ridge", "resid_histgb"):
            gap_orig = (p_orig[mname] - p_orig["target_only"]).to_numpy()
            gap_ctrl = (p_ctrl[mname] - p_ctrl["target_only"]).to_numpy()
            did = gap_ctrl - gap_orig
            pv = paired_perm_p(did)
            all_did_keys.append((bk, mname))
            all_did_pvals.append(pv)
            cf_summary[bk]["did_contrasts"][mname] = {
                "gap_original_P96": paired_ci(gap_orig),
                "gap_controlled_P96": paired_ci(gap_ctrl),
                "did_P96": paired_ci(did),
                "did_perm_p": pv,
                "gap_original_enr": float(gap_orig.mean() / data["base_rate_test"]),
                "gap_controlled_enr": float(gap_ctrl.mean() / data["base_rate_test"]),
                "gap_controlled_enr_ci_lo": float(paired_ci(gap_ctrl)["ci_lo"] / data["base_rate_test"]),
                "gap_controlled_enr_ci_hi": float(paired_ci(gap_ctrl)["ci_hi"] / data["base_rate_test"]),
                "did_enr": float(did.mean() / data["base_rate_test"]),
            }

    # Apply Benjamini-Hochberg FDR across all 8 DiD contrasts
    qvals = bh_fdr(all_did_pvals)
    for (bk, mn), qv in zip(all_did_keys, qvals):
        cf_summary[bk]["did_contrasts"][mn]["did_bh_fdr_q"] = qv
        d = cf_summary[bk]["did_contrasts"][mn]
        print(f"  DiD {bk} {mn:14s}: orig={d['gap_original_enr']:+.2f}x -> ctrl={d['gap_controlled_enr']:+.2f}x "
              f"[{d['gap_controlled_enr_ci_lo']:+.2f}, {d['gap_controlled_enr_ci_hi']:+.2f}] | "
              f"DiD={d['did_enr']:+.2f}x (p={d['did_perm_p']:.4f}, q_FDR={qv:.4f})", flush=True)

    # Test-set bootstrap CIs on frozen E
    testset_boots = {
        "source_only_histgb_b0": boot_src_hgb,
        "b500_ctrl_mean_resid_minus_target": test_set_boot_diff_enr(
            ctrl_scores_acc["resid_histgb"], ctrl_scores_acc["target_only"], data["pos_te"], K=96, n_boot=1000, seed=43
        ),
        "b500_ctrl_mean_joint_minus_target": test_set_boot_diff_enr(
            ctrl_scores_acc["joint_ridge"], ctrl_scores_acc["target_only"], data["pos_te"], K=96, n_boot=1000, seed=44
        ),
    }

    # Stratum hits summary with 95% t-CIs on total hits
    stratum_b500_summary = {}
    for reg_name, md in stratum_hits_b500.items():
        stratum_b500_summary[reg_name] = {}
        for mname, dvals in md.items():
            ci_tot = paired_ci(np.asarray(dvals["total_hits"], dtype=float))
            stratum_b500_summary[reg_name][mname] = {
                "near_hits": float(np.mean(dvals["near_hits"])),
                "far_hits": float(np.mean(dvals["far_hits"])),
                "total_hits": float(np.mean(dvals["total_hits"])),
                "total_hits_ci_lo": ci_tot["ci_lo"],
                "total_hits_ci_hi": ci_tot["ci_hi"],
                "near_pos_avail": float(np.mean(dvals["near_pos_avail"])),
                "far_pos_avail": float(np.mean(dvals["far_pos_avail"])),
            }

    # =========================================================================
    # SYMMETRIC LOTO/L2TO CONFIRMATION SPLITS (strict d_H >= 2 on BOTH source EP & target)
    #       and strictly 5 pre-specified LOTO triplets (>=20 positives)
    # =========================================================================
    print("\n--- Symmetric LOTO (5+1) + L2TO (3) Confirmation Splits ---", flush=True)
    ss_df = lab[lab["library"] == "SS"].drop_duplicates("dup_group", keep="first")
    ep_df = lab[lab["library"] == "EP"].drop_duplicates("dup_group", keep="first")
    ss_dups = set(ss_df["dup_group"].to_numpy())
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
    Xs_ss_all, ss_ord_all, _ = A.encode(list(ss_seqs), wt)
    ss_ord194 = ss_ord_all[:, :194]
    ss_mut_mask = ss_ord194 != wt_ord[None, :]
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
    ss_y_all = ss_df["margin"].to_numpy()
    ss_pos_all = ss_df["positive"].to_numpy()
    ep_y_all = ep_df["margin"].to_numpy()

    # Open source models (fitted once on all L0-clean EP)
    src_hgb_open = HistGradientBoostingRegressor(max_iter=120, max_depth=None, random_state=0)
    src_hgb_open.fit(Xo_ep_all.astype(np.float64), ep_y_all)
    solver_open = JointRidgeSolver(Xs_ep_all, ep_y_all, alphas=(1.0, 10.0, 100.0))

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

    N_SEEDS_CONF = 20
    conf_rows = []
    conf_meta = []
    for sp_name, held_trips in conf_split_specs:
        # Deterministic split seed across Python sessions (archived R-V05_MANDATORY.json preserves the published splits).
        import zlib
        rng_sp = np.random.default_rng(202601 + (zlib.crc32(sp_name.encode("utf-8")) % 10000))
        in_held = np.isin(trip_assign, held_trips)
        held_idx = np.nonzero(in_held)[0]
        other_idx = np.nonzero(~in_held)[0]
        perm_h = rng_sp.permutation(held_idx)
        n_te_sp = int(round(0.8 * len(perm_h)))
        te_idx = perm_h[:n_te_sp]
        held_pool_idx = perm_h[n_te_sp:]
        pool_idx = np.concatenate([held_pool_idx, other_idx])

        n_pos_te = int(ss_pos_all[te_idx].sum())
        base_te = float(ss_pos_all[te_idx].mean())

        # Exact distance of every EP source row to this split's test set -> symmetric strict d_H >= 2!
        d_src_open = exact_min_hamming(ss_ord194[te_idx], ep_ord194)
        static_fH1_open = float((d_src_open <= 1).mean() * 100.0)
        d_ep_to_te = exact_min_hamming(ep_ord194, ss_ord194[te_idx])
        ep_keep_mask = d_ep_to_te >= 2
        n_ep_removed = int((~ep_keep_mask).sum())
        pct_ep_removed = 100.0 * n_ep_removed / len(ep_ord194)

        # Fit split-specific SYMMETRIC strict source models on ep_keep_mask (0.0% static f_H1!)
        src_hgb_strict = HistGradientBoostingRegressor(max_iter=120, max_depth=None, random_state=0)
        src_hgb_strict.fit(Xo_ep_all[ep_keep_mask].astype(np.float64), ep_y_all[ep_keep_mask])
        solver_strict = JointRidgeSolver(Xs_ep_all[ep_keep_mask], ep_y_all[ep_keep_mask], alphas=(1.0, 10.0, 100.0))

        d_pool_sp = exact_min_hamming(ss_ord194[pool_idx], ss_ord194[te_idx])
        pool_far_sp = np.nonzero(d_pool_sp >= 2)[0]
        pool_pos_sp = ss_pos_all[pool_idx]
        pool_depth_sp = (ss_ord194[pool_idx] != wt_ord[None, :]).sum(axis=1)

        grp_map = {t: i for i, t in enumerate(sorted(set(trip_assign[pool_idx].tolist())))}
        grp_pool_sp = np.array([grp_map[t] for t in trip_assign[pool_idx]], dtype=np.int32)
        d_sp = {
            "Xs_te": Xs_ss_all[te_idx], "Xo_te": ss_ord_all[te_idx],
            "y_te": ss_y_all[te_idx], "pos_te": ss_pos_all[te_idx],
            "Xs_pool": Xs_ss_all[pool_idx], "Xo_pool": ss_ord_all[pool_idx],
            "y_pool": ss_y_all[pool_idx], "grp_pool": grp_pool_sp,
            "base_rate_test": base_te, "n_te": len(te_idx),
        }
        s_pool_open = src_hgb_open.predict(d_sp["Xo_pool"].astype(np.float64))
        raw_te_open = src_hgb_open.predict(d_sp["Xo_te"].astype(np.float64))
        s_pool_strict = src_hgb_strict.predict(d_sp["Xo_pool"].astype(np.float64))
        raw_te_strict = src_hgb_strict.predict(d_sp["Xo_te"].astype(np.float64))

        conf_meta.append({
            "split": sp_name, "held_triplets": held_trips,
            "n_test": int(len(te_idx)), "n_pos_test": n_pos_te,
            "base_rate_pct": 100.0 * base_te,
            "ge_20_pos": bool(n_pos_te >= 20),
            "static_source_fH1_open_pct": static_fH1_open,
            "static_source_fH1_strict_pct": 0.0,
            "n_ep_removed_strict": n_ep_removed,
            "pct_ep_removed_strict": pct_ep_removed,
        })

        for s in range(N_SEEDS_CONF):
            rng_sd = np.random.default_rng(90_000 + 500 * 50 + s)
            bidx_open = rng_sd.choice(len(pool_idx), size=500, replace=False)
            bidx_far = build_matched_far_draw(bidx_open, pool_pos_sp, pool_depth_sp, pool_far_sp, 500, rng_sd)

            for scen, bidx, shgb, sp_h, rte_h, solv in [
                ("source_only_sep", bidx_open, src_hgb_open, s_pool_open, raw_te_open, solver_open),
                ("strict_dH_ge_2_sym", bidx_far, src_hgb_strict, s_pool_strict, raw_te_strict, solver_strict),
            ]:
                f_tb_sp = float((exact_min_hamming(ss_ord194[te_idx], ss_ord194[pool_idx[bidx]]) <= 1).mean() * 100.0)
                s_A, _ = A.arm_A(d_sp, bidx, rng_sd)
                s_B, _, _ = arm_B_detailed(d_sp, bidx, shgb, rte_h)
                s_JR = fit_joint_ridge_canonical(solv, d_sp, bidx)
                s_RH = fit_resid_histgb_canonical(d_sp, bidx, sp_h, rte_h)
                for mname, sc in [("target_only", s_A), ("recal_1d", s_B),
                                  ("joint_ridge", s_JR), ("resid_histgb", s_RH)]:
                    met = full_metrics(sc, d_sp["y_te"], d_sp["pos_te"], base_te)
                    conf_rows.append({
                        "split": sp_name, "budget": 500, "scenario": scen,
                        "seed": s, "model": mname, "f_H1_target_pct": f_tb_sp, **met,
                    })
        print(f"  {sp_name:20s}: pos={n_pos_te:3d}, open_fH1={static_fH1_open:.2f}%, ep_rem={n_ep_removed} ({pct_ep_removed:.2f}%) done ({time.time()-t_start:.0f}s)", flush=True)

    df_conf = pd.DataFrame(conf_rows)
    df_conf.to_csv(RUNS / "R-V05_CONFIRMATION_SPLITS.csv", index=False)

    # Summarize strictly over 5 pre-specified LOTO triplets (>=20 pos) AND 3 L2TO pairs!
    conf_summary = {"splits_meta": conf_meta, "by_scenario": {}}
    loto5_names = ["LOTO_60-64-67", "LOTO_86-89-93", "LOTO_104-107-111", "LOTO_121-124-125", "LOTO_135-138-139"]
    l2to_names = ["L2TO_pairA_60+86", "L2TO_pairB_104+135", "L2TO_pairC_121+143"]
    for scen in ("source_only_sep", "strict_dH_ge_2_sym"):
        sub = df_conf[df_conf.scenario == scen]
        per_sp = {}
        for sp_name, gsp in sub.groupby("split"):
            piv_enr = gsp.pivot(index="seed", columns="model", values="enr_at_96")
            per_sp[sp_name] = {
                "mean_f_H1_target_pct": float(gsp.f_H1_target_pct.mean()),
                "enr96": {m: paired_ci(piv_enr[m].to_numpy()) for m in ("target_only", "recal_1d", "joint_ridge", "resid_histgb")},
            }
        loto5_sum = {}
        l2to_sum = {}
        for m in ("target_only", "recal_1d", "joint_ridge", "resid_histgb"):
            v5 = [per_sp[k]["enr96"][m]["mean"] for k in loto5_names]
            vt5 = [per_sp[k]["enr96"]["target_only"]["mean"] for k in loto5_names]
            loto5_sum[m] = {
                "mean": float(np.mean(v5)), "median": float(np.median(v5)),
                "n_wins_vs_target": int(sum(a > b for a, b in zip(v5, vt5))),
            }
            v2 = [per_sp[k]["enr96"][m]["mean"] for k in l2to_names]
            vt2 = [per_sp[k]["enr96"]["target_only"]["mean"] for k in l2to_names]
            l2to_sum[m] = {
                "mean": float(np.mean(v2)), "median": float(np.median(v2)),
                "n_wins_vs_target": int(sum(a > b for a, b in zip(v2, vt2))),
            }
        conf_summary["by_scenario"][scen] = {
            "per_split": per_sp,
            "loto5_ge20pos": loto5_sum,
            "l2to3": l2to_sum,
            "loto_143_underpowered_3pos": per_sp.get("LOTO_143-144-152", {}),
        }
        print(f"  [SUMMARY {scen}] LOTO-5 mean: " + ", ".join(f"{m}={loto5_sum[m]['mean']:.2f}x ({loto5_sum[m]['n_wins_vs_target']}/5)" for m in loto5_sum), flush=True)
        print(f"  [SUMMARY {scen}] L2TO-3 mean: " + ", ".join(f"{m}={l2to_sum[m]['mean']:.2f}x ({l2to_sum[m]['n_wins_vs_target']}/3)" for m in l2to_sum), flush=True)

    # Copy distance bins & sensitivity table for self-contained provenance
    v4_m = json.loads((RUNS / "R-V04_MANDATORY.json").read_text(encoding="utf-8"))
    out = {
        "_run_id": "R-V05_MANDATORY",
        "_script": "pipeline/run_v05_mandatory.py",
        "_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "_wall_seconds": round(time.time() - t_start, 2),
        "I1_counterfactual": cf_summary,
        "I1_b500_stratum_hits": stratum_b500_summary,
        "I1_testset_bootstrap_cis": testset_boots,
        "I2_source_distance_bins": v4_m["I2_source_distance_bins"],
        "I2_budget_distance_bins": v4_m["I2_budget_distance_bins"],
        "I2_threshold_sensitivity": v4_m["I2_threshold_sensitivity"],
        "I3_confirmation_splits_symmetric": conf_summary,
        "I4_source_only_baselines": {"histgb": m_src_histgb, "ridge": m_src_ridge},
        "I4_arm_b_slope_diagnostics": v4_m["I4_arm_b_slope_diagnostics"],
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== Completed R-V05_MANDATORY.json in {time.time()-t_start:.1f}s ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
