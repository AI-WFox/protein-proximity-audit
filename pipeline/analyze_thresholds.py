#!/usr/bin/env python3
"""
pipeline/analyze_thresholds.py — Principled, non-arbitrary threshold & causal
relationship audit over frozen run artifacts (RamR, FLIP, AAV-indel, ProteinGym v1.3).

Replaces the arbitrary 5% heuristic with two physically grounded, assay-derived quantities:
1. Screening-capacity ratio kappa = N_near / K = f_H1 / (K / N_test), where K = 96
   is a standard microtiter screening plate. kappa = 1 is the exact physical boundary
   where single-step neighbors (d_H <= 1) alone suffice to fill the screening plate.
2. Headline-score distortion delta_inf = rho_overall - rho_far (and mixture predictor
   f_H1 * delta_rho), directly measuring how much single-step neighbors inflate
   headline Spearman correlation relative to true multi-step extrapolation (d_H >= 2).

Writes frozen artifact: results/runs/R-THRESHOLD_ANALYSIS.json
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from scipy import stats
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
OUT_JSON = RUNS / "R-THRESHOLD_ANALYSIS.json"
K_PLATE = 96


def load_json(name: str) -> dict:
    return json.loads((RUNS / name).read_text(encoding="utf-8"))


def safe_spearman(x: list[float], y: list[float]) -> dict:
    arr = [(a, b) for a, b in zip(x, y) if a is not None and b is not None and not (math.isnan(a) or math.isnan(b))]
    if len(arr) < 3:
        return {"n": len(arr), "rho": None, "p": None}
    xs, ys = zip(*arr)
    res = stats.spearmanr(xs, ys)
    return {"n": len(arr), "rho": float(res.statistic), "p": float(res.pvalue)}


def safe_pearson(x: list[float], y: list[float]) -> dict:
    arr = [(a, b) for a, b in zip(x, y) if a is not None and b is not None and not (math.isnan(a) or math.isnan(b))]
    if len(arr) < 3:
        return {"n": len(arr), "r": None, "p": None}
    xs, ys = zip(*arr)
    res = stats.pearsonr(xs, ys)
    return {"n": len(arr), "r": float(res.statistic), "p": float(res.pvalue)}


def main() -> int:
    curve_s1 = load_json("R-CURVE_S1.json")
    leakg_s1 = load_json("R-LEAKG_S1.json")
    gb1_prox = load_json("R-GB1PROX.json")
    aav_prox = load_json("R-AAVPROX.json")
    flip_eval = load_json("R-FLIP_EVAL.json")
    flip_plm = load_json("R-PLM650M_FLIP.json")
    aav_edit = load_json("R-AAV_EDIT.json")
    pgym = load_json("R-PGYM_AUDIT.json")
    pgym_plm = load_json("R-PGYM_PLM650M.json")
    rank_rev = load_json("R-RANK_REV.json")
    rev_s2 = load_json("R-REV_TRANSFER_S2.json")

    # 1. Exact plate-capacity boundary f_plate = K / N_test and kappa = f_H1 / f_plate
    n_test_s1 = leakg_s1["_n_test"]  # 5732
    f_plate_s1_pct = 100.0 * K_PLATE / n_test_s1  # 1.6748%

    n_test_s2 = rev_s2["split"]["n_test_ep"]  # 32411
    f_plate_s2_pct = 100.0 * K_PLATE / n_test_s2  # 0.2962%

    n_test_gb1 = gb1_prox["_n_test"]  # 2500
    f_plate_gb1_pct = 100.0 * K_PLATE / n_test_gb1  # 3.84%

    n_test_aav = aav_prox["_n_test"]  # 2500
    f_plate_aav_pct = 100.0 * K_PLATE / n_test_aav  # 3.84%

    # RamR S1 static and budget draws
    s1_static_194 = leakg_s1["_reported_in_registry"]  # 0.8025%
    s1_static_all = leakg_s1["source_side_only_recomputed_pct"]  # 1.5003%

    s1_budgets = {}
    for row in leakg_s1["arm_A_budget_draws"]:
        b = row["budget"]
        f_pct = row["mean_leak_pct"]
        s1_budgets[f"b{b}"] = {
            "budget": b,
            "f_H1_pct": f_pct,
            "n_near_expected": f_pct / 100.0 * n_test_s1,
            "kappa": f_pct / f_plate_s1_pct,
            "min_kappa": row["min_leak_pct"] / f_plate_s1_pct,
            "max_kappa": row["max_leak_pct"] / f_plate_s1_pct,
        }

    # RamR S1 positive-matched curve kappa
    s1_curve_kappa = []
    for pt in curve_s1["curve"]:
        f_pct = pt["leak_pct"]
        s1_curve_kappa.append({
            "g": pt["gold"],
            "f_H1_pct": f_pct,
            "kappa": f_pct / f_plate_s1_pct,
            "enrichment": pt["enrichment"],
        })

    # Crossing points in kappa units on RamR
    s1_cross_1x = curve_s1["thresholds"][0]
    s1_cross_2x = curve_s1["thresholds"][1]

    # RamR S2 reverse transfer kappa
    s2_budgets = {}
    for bk, d in rev_s2["dynamic_f_H1"].items():
        f_pct = d["mean_f_H1_pct"]
        s2_budgets[bk] = {
            "f_H1_pct": f_pct,
            "n_near_expected": f_pct / 100.0 * n_test_s2,
            "kappa": f_pct / f_plate_s2_pct,
        }

    # GB1 & AAV g=100 saturation kappa
    gb1_g100 = [c for c in gb1_prox["per_cell"] if c["gold"] == 100][0]
    aav_g100 = [c for c in aav_prox["per_cell"] if c["gold"] == 100][0]

    screening_capacity = {
        "K_plate": K_PLATE,
        "ramr_s1": {
            "n_test": n_test_s1,
            "f_plate_pct": f_plate_s1_pct,
            "static_full_len_f_H1_pct": s1_static_194,
            "static_full_len_kappa": s1_static_194 / f_plate_s1_pct,
            "static_all_rows_f_H1_pct": s1_static_all,
            "static_all_rows_kappa": s1_static_all / f_plate_s1_pct,
            "budgets": s1_budgets,
            "positive_matched_curve": s1_curve_kappa,
            "crossing_1x_f_H1_pct": s1_cross_1x["leak_pct"],
            "crossing_1x_kappa": s1_cross_1x["leak_pct"] / f_plate_s1_pct,
            "crossing_1x_kappa_ci": [
                s1_cross_1x["ci_lo"] / f_plate_s1_pct,
                s1_cross_1x["ci_hi"] / f_plate_s1_pct,
            ],
            "crossing_2x_f_H1_pct": s1_cross_2x["leak_pct"],
            "crossing_2x_kappa": s1_cross_2x["leak_pct"] / f_plate_s1_pct,
            "g100_kappa": s1_curve_kappa[-1]["kappa"],
        },
        "ramr_s2": {
            "n_test": n_test_s2,
            "f_plate_pct": f_plate_s2_pct,
            "static_all_f_H1_pct": rev_s2["split"]["static_f_H1_all_pct"],
            "static_all_kappa": rev_s2["split"]["static_f_H1_all_pct"] / f_plate_s2_pct,
            "budgets": s2_budgets,
        },
        "gb1_sweep": {
            "n_test": n_test_gb1,
            "f_plate_pct": f_plate_gb1_pct,
            "g100_f_H1_pct": gb1_g100["mean_leak_pct"],
            "g100_kappa": gb1_g100["mean_leak_pct"] / f_plate_gb1_pct,
            "g100_enrichment": gb1_g100["mean_enrichment"],
        },
        "aav_sweep": {
            "n_test": n_test_aav,
            "f_plate_pct": f_plate_aav_pct,
            "g100_f_H1_pct": aav_g100["mean_leak_pct"],
            "g100_kappa": aav_g100["mean_leak_pct"] / f_plate_aav_pct,
            "g100_enrichment": aav_g100["mean_enrichment"],
            "g0_enrichment": [c for c in aav_prox["per_cell"] if c["gold"] == 0][0]["mean_enrichment"],
        },
        "combinatorial_geometry": {
            "L3_ramr_triplet_single_variant_space_pct": 100.0 * (19 * 3) / (20 ** 3),
            "L4_gb1_single_variant_space_pct": 100.0 * (19 * 4) / (20 ** 4),
            "L28_aav_neighbors_per_variant": 19 * 28,
        },
    }

    # 2. FLIP modal-length: headline distortion delta_inf = rho_overall - rho_far & kappa
    flip_rows = []
    for sp, d in flip_eval["per_split"].items():
        plm = flip_plm["per_split"][sp]
        f_pct = d["f_H1_pct"]
        f_frac = f_pct / 100.0
        n_test = d["n_test"]
        n_near = d["n_near_test"]
        f_plate = 100.0 * K_PLATE / n_test
        kappa = n_near / K_PLATE
        rr = rank_rev["flip"]["per_split"][sp]

        rec = {
            "split": sp,
            "n_test": n_test,
            "n_near": n_near,
            "f_H1_pct": f_pct,
            "f_plate_pct": f_plate,
            "kappa": kappa,
            "near_vs_far_flip": rr["near_vs_far_winner_flip"],
            "overall_vs_far_flip": rr["overall_vs_far_winner_flip"],
            "models": {},
        }
        for mname, mdict in [
            ("ridge", d["models"]["ridge"]),
            ("histgb", d["models"]["histgb"]),
            ("esm2_650m", plm),
        ]:
            ov = mdict["overall"]["spearman"] if mdict.get("overall") else None
            nr = mdict["near"]["spearman"] if mdict.get("near") else None
            fr = mdict["far"]["spearman"] if mdict.get("far") else None
            # Handle NaN
            ov = None if (ov is None or math.isnan(ov)) else float(ov)
            nr = None if (nr is None or math.isnan(nr)) else float(nr)
            fr = None if (fr is None or math.isnan(fr)) else float(fr)
            delta_rho = (nr - fr) if (nr is not None and fr is not None) else None
            headline_inf = (ov - fr) if (ov is not None and fr is not None) else None
            mix_pred = (f_frac * delta_rho) if delta_rho is not None else None
            rec["models"][mname] = {
                "rho_overall": ov,
                "rho_near": nr,
                "rho_far": fr,
                "delta_rho": delta_rho,
                "headline_inflation": headline_inf,
                "mixture_predictor": mix_pred,
            }
        flip_rows.append(rec)

    flip_distortion = {}
    for mname in ["ridge", "histgb", "esm2_650m"]:
        sub = [
            r for r in flip_rows
            if r["models"][mname]["headline_inflation"] is not None
            and r["models"][mname]["delta_rho"] is not None
        ]
        f_vals = [r["f_H1_pct"] for r in sub]
        inf_vals = [r["models"][mname]["headline_inflation"] for r in sub]
        mix_vals = [r["models"][mname]["mixture_predictor"] for r in sub]
        ov_vals = [r["models"][mname]["rho_overall"] for r in sub]
        flip_distortion[mname] = {
            "n_strat": len(sub),
            "median_headline_inflation": float(np.median(inf_vals)),
            "mean_headline_inflation": float(np.mean(inf_vals)),
            "max_headline_inflation": float(np.max(inf_vals)),
            "n_inflation_gt_0": sum(v > 0 for v in inf_vals),
            "n_inflation_ge_005": sum(v >= 0.05 for v in inf_vals),
            "n_inflation_ge_010": sum(v >= 0.10 for v in inf_vals),
            "spearman_fH1_vs_inflation": safe_spearman(f_vals, inf_vals),
            "pearson_fH1_vs_inflation": safe_pearson(f_vals, inf_vals),
            "spearman_mix_vs_inflation": safe_spearman(mix_vals, inf_vals),
            "pearson_mix_vs_inflation": safe_pearson(mix_vals, inf_vals),
            "spearman_fH1_vs_overall": safe_spearman(f_vals, ov_vals),
        }

    # Sensitivity of FLIP count to natural regime cutoffs (no arbitrary 5%!)
    flip_f_all = [r["f_H1_pct"] for r in flip_rows]
    flip_regimes = {
        "n_total": len(flip_rows),
        "n_any_overlap_gt0": sum(x > 0 for x in flip_f_all),
        "n_kappa_ge_1": sum(r["kappa"] >= 1.0 for r in flip_rows),
        "n_ge_10pct": sum(x >= 10.0 for x in flip_f_all),
        "n_ge_25pct": sum(x >= 25.0 for x in flip_f_all),
        "n_majority_ge_50pct": sum(x >= 50.0 for x in flip_f_all),
        "min_nonzero_f_H1_pct": min(x for x in flip_f_all if x > 0),
        "median_f_H1_pct": float(np.median(flip_f_all)),
        "iqr_f_H1_pct": [float(np.percentile(flip_f_all, 25)), float(np.percentile(flip_f_all, 75))],
        "max_f_H1_pct": max(flip_f_all),
    }

    # 3. Indel-complete AAV regimes & distortion
    aav_rows = []
    for sp, d in aav_edit["per_split"].items():
        kr = d["kmer_ridge"]
        ov = kr["overall"]["spearman"]
        nr = kr["near"]["spearman"]
        fr = kr["far"]["spearman"]
        f_pct = d["f_E1_pct"]
        inf = ov - fr
        aav_rows.append({
            "split": sp,
            "n_test": d["n_test"],
            "n_near": d["n_near"],
            "f_E1_pct": f_pct,
            "kappa": d["n_near"] / K_PLATE,
            "headline_inflation": inf,
            "delta_rho": kr["delta_rho"],
        })
    aav_f_all = [r["f_E1_pct"] for r in aav_rows]
    aav_regimes = {
        "n_total": len(aav_rows),
        "n_kappa_ge_1": sum(r["kappa"] >= 1.0 for r in aav_rows),
        "n_ge_10pct": sum(x >= 10.0 for x in aav_f_all),
        "n_ge_25pct": sum(x >= 25.0 for x in aav_f_all),
        "n_majority_ge_50pct": sum(x >= 50.0 for x in aav_f_all),
        "median_f_E1_pct": float(np.median(aav_f_all)),
        "spearman_fE1_vs_inflation": safe_spearman(
            [r["f_E1_pct"] for r in aav_rows],
            [r["headline_inflation"] for r in aav_rows],
        ),
        "per_split": aav_rows,
    }

    # 4. ProteinGym v1.3 regimes & headline distortion (both random CV and depth)
    pgym_regimes = {}
    for mode_key in ["fold_rand_multiples", "depth_1_vs_multi"]:
        f_all = []
        n_kappa_ge_1 = 0
        n_pure_near_100 = 0
        strat_rows = []
        for aid, ad in pgym["per_assay"].items():
            md = ad[mode_key]
            f_pct = md["f_H1_pct"]
            f_all.append(f_pct)
            if md["n_near"] >= K_PLATE:
                n_kappa_ge_1 += 1
            if md["n_far"] == 0:
                n_pure_near_100 += 1
            if md["n_near"] >= 20 and md["n_far"] >= 20 and md["rho_near"] is not None and md["rho_far"] is not None:
                ov = md["rho_overall"]
                nr = md["rho_near"]
                fr = md["rho_far"]
                delta_rho = nr - fr
                inf = ov - fr
                strat_rows.append({
                    "assay": aid,
                    "f_H1_pct": f_pct,
                    "n_near": md["n_near"],
                    "n_far": md["n_far"],
                    "rho_overall": ov,
                    "rho_near": nr,
                    "rho_far": fr,
                    "delta_rho": delta_rho,
                    "headline_inflation": inf,
                    "mixture_predictor": (f_pct / 100.0) * delta_rho,
                })
        infs = [r["headline_inflation"] for r in strat_rows]
        pgym_regimes[mode_key] = {
            "n_total": len(f_all),
            "n_pure_near_zero_far": n_pure_near_100,
            "n_kappa_ge_1": n_kappa_ge_1,
            "n_ge_10pct": sum(x >= 10.0 for x in f_all),
            "n_ge_25pct": sum(x >= 25.0 for x in f_all),
            "n_majority_ge_50pct": sum(x >= 50.0 for x in f_all),
            "n_ge_90pct": sum(x >= 90.0 for x in f_all),
            "median_f_H1_pct": float(np.median(f_all)),
            "iqr_f_H1_pct": [float(np.percentile(f_all, 25)), float(np.percentile(f_all, 75))],
            "min_f_H1_pct": float(np.min(f_all)),
            "n_strat": len(strat_rows),
            "n_inflation_gt_0": sum(v > 0 for v in infs),
            "n_inflation_ge_005": sum(v >= 0.05 for v in infs),
            "n_inflation_ge_010": sum(v >= 0.10 for v in infs),
            "median_headline_inflation": float(np.median(infs)) if infs else None,
            "mean_headline_inflation": float(np.mean(infs)) if infs else None,
            "max_headline_inflation": float(np.max(infs)) if infs else None,
            "spearman_fH1_vs_inflation": safe_spearman([r["f_H1_pct"] for r in strat_rows], infs),
            "spearman_mix_vs_inflation": safe_spearman([r["mixture_predictor"] for r in strat_rows], infs),
            "pearson_mix_vs_inflation": safe_pearson([r["mixture_predictor"] for r in strat_rows], infs),
            "strat_rows": strat_rows,
        }

    # 5. Pooled across all stratifiable FLIP + ProteinGym splits (one-hot Ridge) to test causal inflation law
    pooled_f = []
    pooled_inf = []
    pooled_mix = []
    for r in flip_rows:
        m = r["models"]["ridge"]
        if m["headline_inflation"] is not None and m["delta_rho"] is not None:
            pooled_f.append(r["f_H1_pct"])
            pooled_inf.append(m["headline_inflation"])
            pooled_mix.append(m["mixture_predictor"])
    for mode_key in ["fold_rand_multiples", "depth_1_vs_multi"]:
        for r in pgym_regimes[mode_key]["strat_rows"]:
            pooled_f.append(r["f_H1_pct"])
            pooled_inf.append(r["headline_inflation"])
            pooled_mix.append(r["mixture_predictor"])

    pooled_inflation_law = {
        "n_pooled_strat_units": len(pooled_f),
        "n_inflation_gt_0": sum(v > 0 for v in pooled_inf),
        "median_inflation": float(np.median(pooled_inf)),
        "spearman_fH1_vs_inflation": safe_spearman(pooled_f, pooled_inf),
        "spearman_mix_vs_inflation": safe_spearman(pooled_mix, pooled_inf),
        "pearson_mix_vs_inflation": safe_pearson(pooled_mix, pooled_inf),
    }

    # 6. Model-ranking reversal vs f_H1 on FLIP (strictly both-strata comparable splits, n=9)
    flip_strat = [r for r in flip_rows if r["models"]["ridge"]["delta_rho"] is not None]
    reversals_summary = {
        "n_strat": len(flip_strat),
        "near_vs_far_flips": [
            {"split": r["split"], "f_H1_pct": r["f_H1_pct"], "kappa": r["kappa"]}
            for r in flip_strat if r["near_vs_far_flip"]
        ],
        "overall_vs_far_flips": [
            {"split": r["split"], "f_H1_pct": r["f_H1_pct"], "kappa": r["kappa"]}
            for r in flip_strat if r["overall_vs_far_flip"]
        ],
        "min_f_H1_near_vs_far_flip_pct": min(r["f_H1_pct"] for r in flip_strat if r["near_vs_far_flip"]),
        "min_f_H1_overall_vs_far_flip_pct": min(r["f_H1_pct"] for r in flip_strat if r["overall_vs_far_flip"]),
        "min_kappa_near_vs_far_flip": min(r["kappa"] for r in flip_strat if r["near_vs_far_flip"]),
        "min_kappa_overall_vs_far_flip": min(r["kappa"] for r in flip_strat if r["overall_vs_far_flip"]),
    }

    out = {
        "_run_id": "R-THRESHOLD_ANALYSIS",
        "_script": "pipeline/analyze_thresholds.py",
        "_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "_label_status": "EXPLORATORY post-hoc derivation over frozen run artifacts; replaces arbitrary 5% cutoff with physical plate-capacity ratio kappa = N_near / K and continuous headline distortion rho_overall - rho_far.",
        "screening_capacity": screening_capacity,
        "flip_regimes": flip_regimes,
        "flip_distortion": flip_distortion,
        "flip_per_split": flip_rows,
        "aav_indel_regimes": aav_regimes,
        "proteingym_regimes": pgym_regimes,
        "pooled_inflation_law": pooled_inflation_law,
        "reversals_summary": reversals_summary,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Print crisp summary
    print("=== 1. EXACT SCREENING-CAPACITY BOUNDARY (kappa = N_near / 96) ===")
    print(f"RamR S1 (N_test={n_test_s1}, f_plate=K/N={f_plate_s1_pct:.2f}%):")
    print(f"  Static EP full-len: f_H1={s1_static_194:.2f}%, kappa={s1_static_194/f_plate_s1_pct:.2f} (<1 plate)")
    print(f"  Static EP all-rows: f_H1={s1_static_all:.2f}%, kappa={s1_static_all/f_plate_s1_pct:.2f} (<1 plate)")
    for k, v in s1_budgets.items():
        print(f"  Arm A {k}: f_H1={v['f_H1_pct']:.2f}%, N_near={v['n_near_expected']:.0f}, kappa={v['kappa']:.2f}x plate")
    print(f"  RamR 1x crossing: f_H1={s1_cross_1x['leak_pct']:.2f}% (kappa={s1_cross_1x['leak_pct']/f_plate_s1_pct:.2f}, CI [{s1_cross_1x['ci_lo']/f_plate_s1_pct:.2f}, {s1_cross_1x['ci_hi']/f_plate_s1_pct:.2f}])")
    print(f"  RamR 2x crossing: f_H1={s1_cross_2x['leak_pct']:.2f}% (kappa={s1_cross_2x['leak_pct']/f_plate_s1_pct:.2f})")
    print(f"  RamR g=100: f_H1={s1_curve_kappa[-1]['f_H1_pct']:.2f}%, kappa={s1_curve_kappa[-1]['kappa']:.2f}x plate")
    print(f"RamR S2 (N_test={n_test_s2}, f_plate={f_plate_s2_pct:.2f}%): static f_H1={rev_s2['split']['static_f_H1_all_pct']:.2f}%, kappa={rev_s2['split']['static_f_H1_all_pct']/f_plate_s2_pct:.1f}x plate")
    print(f"GB1 sweep (N_test={n_test_gb1}, f_plate={f_plate_gb1_pct:.2f}%): g=100 f_H1={gb1_g100['mean_leak_pct']:.2f}%, kappa={gb1_g100['mean_leak_pct']/f_plate_gb1_pct:.2f}x plate")
    print(f"AAV sweep (N_test={n_test_aav}, f_plate={f_plate_aav_pct:.2f}%): g=100 f_H1={aav_g100['mean_leak_pct']:.2f}%, kappa={aav_g100['mean_leak_pct']/f_plate_aav_pct:.2f}x plate")

    print("\n=== 2. FLIP REGIMES & HEADLINE DISTORTION (rho_overall - rho_far) ===")
    print("Regimes:", flip_regimes)
    for m, d in flip_distortion.items():
        print(f"  {m:10s}: med_inf={d['median_headline_inflation']:+.3f}, max_inf={d['max_headline_inflation']:+.3f}, "
              f"n(>0)={d['n_inflation_gt_0']}/{d['n_strat']}, "
              f"Spearman(f_H1, inf)={d['spearman_fH1_vs_inflation']['rho']:.3f} (p={d['spearman_fH1_vs_inflation']['p']:.4f}), "
              f"Pearson(f_H1*d_rho, inf)={d['pearson_mix_vs_inflation']['r']:.3f} (p={d['pearson_mix_vs_inflation']['p']:.4f})")

    print("\n=== 3. INDEL-COMPLETE AAV REGIMES ===")
    print(f"n_kappa>=1: {aav_regimes['n_kappa_ge_1']}/7, >=10%: {aav_regimes['n_ge_10pct']}/7, >=25%: {aav_regimes['n_ge_25pct']}/7, >=50%: {aav_regimes['n_majority_ge_50pct']}/7")
    for r in aav_rows:
        print(f"  {r['split']:18s}: f_E1={r['f_E1_pct']:6.2f}%, kappa={r['kappa']:6.1f}, inf={r['headline_inflation']:+.3f}")

    print("\n=== 4. PROTEINGYM v1.3 REGIMES & DISTORTION ===")
    for mk, d in pgym_regimes.items():
        print(f"  {mk:20s}: pure_near(0 far)={d['n_pure_near_zero_far']}/69, kappa>=1={d['n_kappa_ge_1']}/69, "
              f">=50%={d['n_majority_ge_50pct']}/69, med_inf={d['median_headline_inflation']:+.3f}, max_inf={d['max_headline_inflation']:+.3f}, "
              f"Spearman(f_H1, inf)={d['spearman_fH1_vs_inflation']['rho']:.3f}, "
              f"Pearson(f_H1*d_rho, inf)={d['pearson_mix_vs_inflation']['r']:.3f} (p={d['pearson_mix_vs_inflation']['p']:.4g})")

    print("\n=== 5. POOLED CAUSAL INFLATION LAW (FLIP + ProteinGym, one-hot Ridge) ===")
    print(pooled_inflation_law)

    print("\n=== 6. MODEL-RANKING REVERSALS vs f_H1 ===")
    print(reversals_summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
