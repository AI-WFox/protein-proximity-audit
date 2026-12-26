#!/usr/bin/env python3
"""
pipeline/run_arm_a.py — stage 4 of the analysis pipeline: arm A (target-only) on the REAL labels.

It can only be run after `R-NULL` has PASSED (§P11) — the script checks that and STOPS if it
has not.

`S = 50`, fixed for EVERY budget (§P5) with no adaptive stopping or sample-size rule.

Out: results/runs/R-A.json · results/runs/R-A_per_seed.csv
     results/runs/budget_draws.json — THIS VERY SET OF DRAWS is reused by stage 5, because
     §P5 requires "the same set of draws reused for every arm" for the paired comparison to
     mean anything. Regenerating with the same seed gives the same result, but writing it to
     a file makes it CHECKABLE.
"""
from __future__ import annotations
import json, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import parallel_backend

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arms as A

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
SPLIT_ID = sys.argv[1] if len(sys.argv) > 1 else "S1-J70-01"
TAG = SPLIT_ID.split("-")[0]   # S1 / S0 — names the output files after the split
N_WT_ROWS_EXPECTED = 44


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


def require_null_pass() -> dict:
    p = RUNS / "R-NULL.json"
    if not p.exists():
        raise SystemExit("STOP: results/runs/R-NULL.json missing — run pipeline/run_null.py first")
    r = json.loads(p.read_text(encoding="utf-8"))
    if not r.get("PASS"):
        raise SystemExit("STOP: R-NULL did not pass — fix pipeline and re-run")
    return r


def main() -> int:
    commit, dirty = git_state()
    RUNS.mkdir(parents=True, exist_ok=True)
    null = require_null_pass()
    t0 = datetime.now(timezone.utc)

    lab = A.load_labels()
    split = A.load_split(SPLIT_ID)
    wt = A.wild_type_seq()
    n_wt = int((lab.seq.to_numpy() == wt).sum())
    if n_wt != N_WT_ROWS_EXPECTED:
        raise AssertionError(f"wild-type row count = {n_wt} != {N_WT_ROWS_EXPECTED}")

    data = A.build_data(split, lab, wt)          # THE REAL LABELS
    print(f"split {SPLIT_ID}: source {data['n_src']:,} · test {data['n_te']:,} · "
          f"budget pool {data['n_pool']:,} · base_rate_test {data['base_rate_test']:.4%} · "
          f"{int(data['pos_te'].sum())} true positives")

    rows, draws = [], {}
    for seed in range(A.N_SEEDS):
        rng = np.random.default_rng(10_000 + seed)
        for budget in A.BUDGETS:
            bidx = A.draw_budget(data["unit_pool"], budget, rng)
            draws[f"{seed}|{budget}"] = [int(x) for x in bidx]
            if budget == 0:
                continue                          # there is no arm A at budget 0 (§P5)
            t = time.time()
            score, info = A.arm_A(data, bidx, rng)
            m = A.evaluate(score, data["y_te"], data["pos_te"], data["base_rate_test"])
            rows.append({"seed": seed, "budget": budget, "arm": "A",
                         "n_budget": int(len(bidx)), **m,
                         "seconds": round(time.time() - t, 3),
                         "n_hyperparam_trials": len(info.get("cv_table", [])),
                         "model_selected": info.get("model_selected"),
                         "cv_r2": info.get("cv_r2")})
        if (seed + 1) % 10 == 0:
            print(f"  seed {seed + 1}/{A.N_SEEDS} done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(RUNS / f"R-A_{TAG}_per_seed.csv", index=False)
    (RUNS / f"budget_draws_{TAG}.json").write_text(json.dumps(
        {"_split": SPLIT_ID, "_seeds": A.N_SEEDS, "_budgets": list(A.BUDGETS),
         # DATA, NOT PROSE — do not translate; written into budget_draws_*.json. It means
         # "§P5 — the same set of draws reused for every arm".
         "_rule": "§P5 — cung mot bo draw dung lai cho moi arm", "draws": draws},
        indent=2), encoding="utf-8")

    summary = []
    for budget, g in df.groupby("budget"):
        summary.append({
            "budget": int(budget), "S": len(g),
            "mean_enrichment": float(g.enrichment_at_K.mean()),
            "sd_enrichment": float(g.enrichment_at_K.std(ddof=1)),
            "mean_precision_at_K": float(g.precision_at_K.mean()),
            "mean_R2": float(g.R2.mean()), "mean_spearman": float(g.spearman.mean()),
            "model_counts": g.model_selected.value_counts().to_dict(),
            "median_seconds_adaptation": float(g.seconds.median()),
            "median_hyperparam_trials": float(g.n_hyperparam_trials.median())})

    res = {"_run_id": f"R-A_{TAG}", "_script": "pipeline/run_arm_a.py",
           "_commit": commit, "_dirty_files_at_start": dirty,
           "_started": t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
           "_finished": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "_split": SPLIT_ID, "_split_hash": split["16_hash_of_this_file"],
           "_label_version": split["2_label_version"],
           "_null_control": {"run": "R-NULL", "pass": null["PASS"],
                             "commit": null["_commit"]},
           "_seeds": A.N_SEEDS, "_budgets": list(A.BUDGETS), "_K": A.K_TOPK,
           "_base_rate_test": data["base_rate_test"],
           "_n_positive_test": int(data["pos_te"].sum()),
           "_n_source_labels": int(data["n_src"]),
           # DATA, NOT PROSE — do not translate. Written into results/runs/R-A_*.json,
           # which is hash-checked; means "§P5 cost accounting: arm A uses EXACTLY the budget
           # number of labels, 0 source labels. Arm A's total measurement = the budget."
           "_cost_note": ("§P5 hach toan chi phi: arm A dung DUNG so nhan ngan sach, "
                          "0 nhan nguon. Tong phep do cua arm A = ngan sach."),
           "per_budget": summary}
    (RUNS / f"R-A_{TAG}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    print("\n--- arm A (target-only), real labels ---")
    for s in summary:
        print(f"  budget {s['budget']:3d}  enrichment {s['mean_enrichment']:.3f} "
              f"(sd {s['sd_enrichment']:.3f})  P@96 {s['mean_precision_at_K']:.4f}  "
              f"R2 {s['mean_R2']:+.4f}  rho {s['mean_spearman']:+.3f}  {s['model_counts']}")
    return 0


if __name__ == "__main__":
    with parallel_backend("sequential"):
        sys.exit(main())
