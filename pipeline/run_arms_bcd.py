#!/usr/bin/env python3
"""
pipeline/run_arms_bcd.py — stage 5 of the analysis pipeline: arms B, C, D on the REAL labels.

REUSES exactly the set of draws that stage 4 wrote (`budget_draws.json`) — §P5 requires "the
same set of draws reused for every arm" for the paired comparison to mean anything. It does
not regenerate them.

ARM D: the zero-shot score of **ESM-2 35M** (§P6). This offline run script records
Arm D as NOT RUN (zero-shot ESM-2 35M and 650M evaluations are run separately via
the PLM pipeline scripts).

Out: results/runs/R-BCD.json · results/runs/R-BCD_per_seed.csv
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


def main() -> int:
    commit, dirty = git_state()
    null = json.loads((RUNS / "R-NULL.json").read_text(encoding="utf-8"))
    if not null.get("PASS"):
        raise SystemExit("STOP: R-NULL did not pass")
    dpath = RUNS / f"budget_draws_{TAG}.json"
    if not dpath.exists():
        raise SystemExit("STOP: budget_draws.json missing — run pipeline/run_arm_a.py first")
    draws = json.loads(dpath.read_text(encoding="utf-8"))["draws"]
    t0 = datetime.now(timezone.utc)

    lab = A.load_labels()
    split = A.load_split(SPLIT_ID)
    wt = A.wild_type_seq()
    data = A.build_data(split, lab, wt)

    t = time.time()
    pre = A.pretrain_source(data)
    sec_pretrain = round(time.time() - t, 2)
    t = time.time()
    cache = A.source_knn_cache(data)
    sec_knn = round(time.time() - t, 2)
    print(f"source compute (unmatched): pre-train {sec_pretrain}s · "
          f"source kNN {sec_knn}s · {data['n_src']:,} source labels")

    rows = []
    for seed in range(A.N_SEEDS):
        rng = np.random.default_rng(10_000 + seed)
        for budget in A.BUDGETS:
            bidx = np.asarray(draws[f"{seed}|{budget}"], dtype=np.int64)
            t = time.time()
            sB, iB = A.arm_B(data, bidx, pre, rng)
            secB = time.time() - t
            t = time.time()
            sC, iC = A.arm_C(data, bidx, rng, cache)
            secC = time.time() - t
            for arm, score, info, sec in (("B", sB, iB, secB), ("C", sC, iC, secC)):
                m = A.evaluate(score, data["y_te"], data["pos_te"], data["base_rate_test"])
                rows.append({"seed": seed, "budget": budget, "arm": arm,
                             "n_budget": int(len(bidx)), **m,
                             "seconds": round(sec, 3),
                             "variant": info.get("variant", f"kNN k={info.get('k')}")})
        if (seed + 1) % 10 == 0:
            print(f"  seed {seed + 1}/{A.N_SEEDS} done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(RUNS / f"R-BCD_{TAG}_per_seed.csv", index=False)

    summary = []
    for (budget, arm), g in df.groupby(["budget", "arm"]):
        summary.append({
            "budget": int(budget), "arm": arm, "S": len(g),
            "mean_enrichment": float(g.enrichment_at_K.mean()),
            "sd_enrichment": float(g.enrichment_at_K.std(ddof=1)),
            "mean_precision_at_K": float(g.precision_at_K.mean()),
            "mean_R2": float(g.R2.mean()), "mean_spearman": float(g.spearman.mean()),
            "variant_counts": g.variant.value_counts().to_dict(),
            "median_seconds_adaptation": float(g.seconds.median())})

    res = {"_run_id": f"R-BCD_{TAG}", "_script": "pipeline/run_arms_bcd.py",
           "_commit": commit, "_dirty_files_at_start": dirty,
           "_started": t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
           "_finished": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "_split": SPLIT_ID, "_split_hash": split["16_hash_of_this_file"],
           "_label_version": split["2_label_version"],
           "_draws_from": "results/runs/budget_draws.json (stage 4) — §P5",
           "_seeds": A.N_SEEDS, "_budgets": list(A.BUDGETS), "_K": A.K_TOPK,
           "_base_rate_test": data["base_rate_test"],
           "_n_positive_test": int(data["pos_te"].sum()),
           # DATA, NOT PROSE — do not translate the Vietnamese values in
           # "_source_compute_not_matched" and "arm_D" below. They are written into
           # results/runs/R-BCD_*.json, which is hash-checked. The note means "§P6 item 2 —
           # the SOURCE compute cannot be matched, so there is no matching; reported
           # separately in every table, not concealed". arm_D: status "CHUA CHAY" = "NOT
           # RUN"; reason = "ESM-2 35M: the run environment cannot download the checkpoint;
           # §P6 forbids using a different checkpoint without declaring it";
           # not_substituted_with = "... (the pilot's 30k sample, which does not cover this
           # test set)".
           "_source_compute_not_matched": {
               "pretrain_seconds": sec_pretrain, "source_knn_seconds": sec_knn,
               "n_source_labels": int(data["n_src"]),
               "note": "§P6 muc 2 — compute NGUON khong khop duoc nen khong matching; "
                       "bao cao rieng o moi bang, khong che giau"},
           "arm_D": {"status": "CHUA CHAY",
                     "reason": "ESM-2 35M: moi truong chay khong tai duoc checkpoint; "
                               "§P6 cam dung checkpoint khac ma khong khai",
                     "not_substituted_with": "ramr_feasibility_audit/outputs/"
                                             "esm_embeddings_s0.npy (mau 30k cua pilot, "
                                             "khong phu test set nay)"},
           "per_budget_arm": summary}
    (RUNS / f"R-BCD_{TAG}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    print("\n--- arms B and C, real labels ---")
    for s in summary:
        print(f"  budget {s['budget']:3d}  arm {s['arm']}  enrichment "
              f"{s['mean_enrichment']:.3f} (sd {s['sd_enrichment']:.3f})  "
              f"P@96 {s['mean_precision_at_K']:.4f}  R2 {s['mean_R2']:+.4f}  "
              f"{s['variant_counts']}")
    print("  arm D: NOT RUN in offline classical script (PLM arms run via pipeline/run_plm_650m_gpu.py)")
    return 0


if __name__ == "__main__":
    with parallel_backend("sequential"):
        sys.exit(main())
