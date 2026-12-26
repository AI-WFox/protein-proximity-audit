#!/usr/bin/env python3
"""
pipeline/run_null.py — stage 3 of the analysis pipeline: the `R-NULL` run (§P11).

Runs the WHOLE pipeline with the labels of the TARGET library RANDOMLY PERMUTED — the same
split, the same seeds, the same arms. The SOURCE labels are left untouched. Two pass
conditions:

  (a) `enrichment@K` ~ 1x: the bootstrap CI contains 1.0 for EVERY arm;
  (b) the confidence-interval procedure has a type-0 rate within [4.0%; 6.0%] over >= 2,000
      iterations. That condition is measured by `power_simulation.py` (column
      `type1_at_ratio1`, 20,000 iterations); this script RE-READS that file rather than
      re-estimating it.

If it does not pass, the protocol STOPS: fix the pipeline, run again, and RECORD BOTH RUNS in
the run log.

Out: results/runs/R-NULL.json
"""
from __future__ import annotations
import json, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arms as A
from joblib import parallel_backend

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
SPLIT_ID = "S1-J70-01"          # the confirmatory configuration (§P7)
NULL_SEED = 777                 # the seed of the label permutation, recorded in the run log
N_BOOT = 10_000                 # §P7
N_WT_ROWS_EXPECTED = 44         # §R10.5 trap 7


def git_state():
    try:
        head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                              capture_output=True, text=True, timeout=20).stdout.strip()[:7]
        por = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"],
                             capture_output=True, text=True, timeout=20).stdout
        dirty = [l[3:].strip().replace("\\", "/") for l in por.splitlines() if l[3:].strip()]
        return head + ("-DIRTY" if dirty else ""), dirty
    except Exception:
        return "UNKNOWN", []


def boot_ci(x: np.ndarray, rng: np.random.Generator, n: int = N_BOOT, alpha=0.05):
    idx = rng.integers(0, len(x), size=(n, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))


def main() -> int:
    commit, dirty = git_state()
    RUNS.mkdir(parents=True, exist_ok=True)
    t0 = datetime.now(timezone.utc)

    lab = A.load_labels()
    split = A.load_split(SPLIT_ID)
    wt = A.wild_type_seq()

    # ---- the §R10.5 trap 7 gate, whole-dataset part: the number of rows that MATCH the
    # wild type EXACTLY. The one-hot part of this gate runs inside `build_data` on exactly the
    # sets being encoded (it does not re-encode all 309,439 rows every run: the 77,126 Shuffle
    # rows longer than 194 aa need a real alignment, and that is S3's job).
    n_wt = int((lab.seq.to_numpy() == wt).sum())
    if n_wt != N_WT_ROWS_EXPECTED:
        raise AssertionError(f"wild-type row count = {n_wt}, expected {N_WT_ROWS_EXPECTED}")

    base = A.build_data(split, lab, wt)          # the REAL labels; the permutation is done per iteration
    print(f"split {SPLIT_ID}: source {base['n_src']:,} · test {base['n_te']:,} · "
          f"budget pool {base['n_pool']:,} · base_rate_test {base['base_rate_test']:.4%}")

    pre = A.pretrain_source(base)                # the SOURCE labels are not permuted
    cache = A.source_knn_cache(base)

    rows = []
    for seed in range(A.N_SEEDS):
        rng = np.random.default_rng(10_000 + seed)
        data = A.permute_labels(base, np.random.default_rng(NULL_SEED + seed))
        for budget in A.BUDGETS:
            # ONE set of draws reused for EVERY arm (§P5)
            bidx = A.draw_budget(data["unit_pool"], budget, rng)
            out = {}
            sA, infoA = A.arm_A(data, bidx, rng)
            if sA is not None:
                out["A"] = (sA, infoA)
            sB, infoB = A.arm_B(data, bidx, pre, rng)
            out["B"] = (sB, infoB)
            sC, infoC = A.arm_C(data, bidx, rng, cache)
            out["C"] = (sC, infoC)
            for arm, (score, info) in out.items():
                m = A.evaluate(score, data["y_te"], data["pos_te"], data["base_rate_test"])
                rows.append({"seed": seed, "budget": budget, "arm": arm,
                             "n_budget": int(len(bidx)), **m,
                             "info": json.dumps(info, default=str)})
        if (seed + 1) % 10 == 0:
            print(f"  seed {seed + 1}/{A.N_SEEDS} done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(RUNS / "R-NULL_per_seed.csv", index=False)

    rng = np.random.default_rng(4242)
    gate_a, summary = True, []
    for (budget, arm), g in df.groupby(["budget", "arm"]):
        e = g.enrichment_at_K.to_numpy()
        lo, hi = boot_ci(e, rng)
        ok = lo <= 1.0 <= hi
        gate_a &= ok
        summary.append({"budget": int(budget), "arm": arm, "S": len(e),
                        "mean_enrichment": float(e.mean()), "ci_lo": lo, "ci_hi": hi,
                        "contains_1x": bool(ok),
                        "mean_precision_at_K": float(g.precision_at_K.mean()),
                        "mean_R2": float(g.R2.mean())})

    # the confirmatory contrast under permuted labels: it must be INCONCLUSIVE
    conf = {}
    for budget in A.BUDGETS:
        if budget == 0:
            continue
        a = df[(df.budget == budget) & (df.arm == "A")].sort_values("seed").enrichment_at_K.to_numpy()
        b = df[(df.budget == budget) & (df.arm == "B")].sort_values("seed").enrichment_at_K.to_numpy()
        conf[str(budget)] = A.paired_t_interval(b - a)

    # ---- gate (b): re-read the alpha sensitivity already measured, do not re-estimate ----
    cal = pd.read_csv(ROOT / "power_simulation_results.csv")
    t1 = cal["type1_at_ratio1"].to_numpy() if "type1_at_ratio1" in cal.columns else np.array([])
    gate_b = bool(t1.size and ((t1 >= 0.040) & (t1 <= 0.060)).all())

    res = {
        "_run_id": "R-NULL", "_script": "pipeline/run_null.py",
        "_commit": commit, "_dirty_files_at_start": dirty,
        "_started": t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_finished": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_split": SPLIT_ID, "_split_hash": split["16_hash_of_this_file"],
        "_label_version": split["2_label_version"],
        "_permutation_seed": NULL_SEED, "_seeds": A.N_SEEDS, "_budgets": list(A.BUDGETS),
        "_K": A.K_TOPK, "_base_rate_test_permuted": data["base_rate_test"],
        "_n_bootstrap": N_BOOT,
        "gate_a_enrichment_contains_1x": bool(gate_a),
        "gate_b_interval_type1_in_4_6pct": gate_b,
        # DATA, NOT PROSE — do not translate "gate_b_source" or "representation_note"
        # below. They are written into results/runs/R-NULL.json, which is hash-checked.
        # gate_b_source means "power_simulation_results.csv · column type1_at_ratio1 · 20,000
        # iterations"; representation_note means "one-hot RELATIVE TO THE WT, 21 characters,
        # WT-aligned columns; HistGB uses a 194-column categorical ordinal encoding because
        # sklearn does not accept sparse matrices — see pipeline/arms.py installation
        # decision (III)".
        "gate_b_source": "power_simulation_results.csv · cot type1_at_ratio1 · 20.000 lan lap",
        "gate_b_range_measured": [float(t1.min()), float(t1.max())] if t1.size else None,
        "PASS": bool(gate_a and gate_b),
        "per_arm": summary, "confirmatory_contrast_B_minus_A": conf,
        "representation_note": (
            "one-hot TUONG DOI VOI WT, 21 ky tu, cot alignment-voi-WT; HistGB dung ma "
            "hoa thu tu phan loai 194 cot vi sklearn khong nhan ma tran thua — xem "
            "pipeline/arms.py quyet dinh cai dat (III)")}
    (RUNS / "R-NULL.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    print("\n--- R-NULL, permuted target labels ---")
    for s in summary:
        print(f"  budget {s['budget']:3d}  arm {s['arm']}  enrichment "
              f"{s['mean_enrichment']:.3f}  CI [{s['ci_lo']:.3f}; {s['ci_hi']:.3f}]  "
              f"{'contains 1x' if s['contains_1x'] else 'DOES NOT CONTAIN 1x'}")
    for b, c in conf.items():
        print(f"  B-A @ budget {b}: {c['mean']:+.3f} "
              f"[{c['lo']:+.3f}; {c['hi']:+.3f}] -> {c['outcome']}")
    print(f"\ngate (a) enrichment ~1x : {'PASS' if gate_a else 'FAIL'}")
    print(f"gate (b) alpha 4-6%     : {'PASS' if gate_b else 'FAIL'} "
          f"(measured {t1.min():.4f}-{t1.max():.4f})" if t1.size else "")
    print(f"=> R-NULL {'PASS' if res['PASS'] else 'FAIL — pipeline halted'}")
    return 0 if res["PASS"] else 4


if __name__ == "__main__":
    with parallel_backend("sequential"):
        sys.exit(main())
