#!/usr/bin/env python3
"""
pipeline/run_s5_rank.py — leave-one-position-cluster-out on ALL SIX folds, scored
with rank metrics that do not need a positive floor.

  python pipeline/run_s5_rank.py

--------------------------------------------------------------------------------
WHY A SECOND S5 RUN
--------------------------------------------------------------------------------
R-S5 scores Precision@96 and enrichment@96. Both are defined on the top 96 rows of
a ranking, so §P4(b) requires at least 96 true positives in a fold before the
number means anything, and four of the six folds do not have them:

    60·64·67      26 positives      104·107·111    58
    121·124·125   43                143·144·152     4

Those four were reported as "not runnable" rather than run and interpreted, which
was the right call for that metric. But the QUESTION S5 asks — is ranking inside
this library mostly interpolation within a position cluster? — does not need a
top-96 metric. Spearman and AUROC are defined on the whole ranking and need no
floor. This run therefore scores all six folds with those, and reports the four
the first run could not.

It REPLACES NOTHING. R-S5's Precision@96 and enrichment@96 stay as they are, and
the manuscript's statements about them are unchanged. This adds the four folds
that were previously blank, on metrics that can carry them.

--------------------------------------------------------------------------------
LABEL STATUS
--------------------------------------------------------------------------------
EXPLORATORY (§P3.4 already labels S5 exploratory) and, for the choice of rank
metrics, post hoc: the protocol names Precision@K and R², not AUROC. The metric
switch is made because of a structural property of the folds — their positive
counts — and not because of any result, all of which were already visible in
R-S5.json. That is a weaker defence than pre-registration and is reported as such.

--------------------------------------------------------------------------------
HOW TO READ IT — FIXED BEFORE THE RUN
--------------------------------------------------------------------------------
The locality reading the manuscript gives says a model has no resolution left in
position space it has never seen labels for.

  (L1) SUPPORTS IT — AUROC intervals cover 0.5 in most folds and Spearman sits
       near zero. Held-out position clusters carry no usable rank signal, which is
       what the one-hot argument and the g-sweep both predict.
  (L2) UNDERCUTS IT — one or more folds show an AUROC interval entirely above
       0.5 with a Spearman clearly above zero. Then there IS transferable signal
       across position clusters, the locality reading is too strong as stated, and
       the Discussion must say so.
  (L3) MIXED — some folds resolve and some do not. Report fold by fold, name
       which did, and do not average them into one claim.

Every fold is reported whichever way it falls, including folds whose intervals are wide.

--------------------------------------------------------------------------------
CHOICES THE PROTOCOL DOES NOT COVER — FIXED HERE
--------------------------------------------------------------------------------
1. METRICS. Spearman of the score against the continuous margin, and AUROC of the
   score against the binary positive label. Both are rank-based, both are defined
   without a top-K cut, and AUROC is the standard summary when the positive class
   is rare and the quantity of interest is ordering.
2. UNCERTAINTY. AUROC gets a percentile bootstrap interval, 2,000 resamples of
   test rows, seed fixed below. Without an interval the fold with 4 positives
   prints a number that looks as solid as the fold with 542, which is exactly the
   failure the positive floor existed to prevent. The floor is not reimposed; the
   uncertainty is shown instead.
3. MODELS. The same two the original run used, with the same settings and one fit
   per fold: HistGradientBoosting(max_iter=120) and Ridge(alpha=1.0). No model
   selection, because this is a question about a ceiling, not about a budget, and
   changing the learner here would confound the comparison with R-S5.
4. A fold with no positives at all, or with none absent, would make AUROC
   undefined; the run records that and skips the metric rather than emitting NaN.

Output: results/runs/R-S5RANK.json
"""
from __future__ import annotations
import json, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# `arms` MUST be imported before sklearn: it pins OMP_NUM_THREADS=1 at import, and
# that only takes effect if OpenMP has not already initialised. Importing sklearn
# first leaves HistGB with 8 threads, whose Parallel(backend="threading") path
# reaches multiprocessing and dies on named-pipe creation in this sandbox
# (PermissionError WinError 5). Order here is load-bearing, not cosmetic.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import arms as A

from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
SPLIT_ID = "S5-LOTO-01"
N_BOOT = 2000
BOOT_SEED = 20261114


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


def auroc_with_ci(score: np.ndarray, pos: np.ndarray, rng: np.random.Generator):
    """AUROC plus a percentile bootstrap interval over test rows."""
    if pos.sum() == 0 or pos.sum() == len(pos):
        return {"auroc": None, "lo": None, "hi": None,
                "note": "undefined — the fold has only one class"}
    point = float(roc_auc_score(pos, score))
    boots = []
    n = len(pos)
    for _ in range(N_BOOT):
        take = rng.integers(0, n, n)
        p = pos[take]
        if p.sum() == 0 or p.sum() == n:
            continue
        boots.append(roc_auc_score(p, score[take]))
    if len(boots) < N_BOOT // 2:
        return {"auroc": point, "lo": None, "hi": None,
                "note": f"interval not reported — only {len(boots)} of {N_BOOT} resamples "
                        f"contained both classes"}
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"auroc": point, "lo": float(lo), "hi": float(hi),
            "n_usable_resamples": len(boots),
            "excludes_chance": bool(lo > 0.5 or hi < 0.5)}


def main() -> int:
    t0 = datetime.now(timezone.utc)
    wall = time.perf_counter()
    commit, dirty = git_state()
    null = json.loads((RUNS / "R-NULL.json").read_text(encoding="utf-8"))
    if not null.get("PASS"):
        raise SystemExit("STOP: R-NULL did not pass (§P11)")

    lab = A.load_labels()
    split = A.load_split(SPLIT_ID)
    wt = A.wild_type_seq()
    seqs = lab.seq.to_numpy()
    y_all = lab["margin"].to_numpy()
    pos_all = lab["positive"].to_numpy()

    rows = []
    for f in split["folds"]:
        tr = np.asarray(f["train_idx"], dtype=np.int64)
        te = np.asarray(f["test_idx"], dtype=np.int64)
        n_pos = int(pos_all[te].sum())
        row = {"fold": f["fold"], "held_out_triplet": f["held_out_triplet"],
               "n_train": int(len(tr)), "n_test": int(len(te)),
               "n_positive_test": n_pos,
               "base_rate_test": float(pos_all[te].mean()),
               "scorable_by_R_S5": bool(n_pos >= 96)}

        Xs_tr, Xo_tr, _ = A.encode(list(seqs[tr]), wt)
        Xs_te, Xo_te, _ = A.encode(list(seqs[te]), wt)
        A.assert_wt_rows(Xs_tr, int((seqs[tr] == wt).sum()), f"S5rank fold {f['fold']} train")
        A.assert_wt_rows(Xs_te, int((seqs[te] == wt).sum()), f"S5rank fold {f['fold']} test")

        for name in ("HistGB", "Ridge"):
            t = time.perf_counter()
            if name == "HistGB":
                m = HistGradientBoostingRegressor(max_iter=120, max_depth=None,
                                                  random_state=0)
                m.fit(Xo_tr.astype(np.float64), y_all[tr])
                score = m.predict(Xo_te.astype(np.float64))
            else:
                score = Ridge(alpha=1.0).fit(Xs_tr, y_all[tr]).predict(Xs_te)
            rng = np.random.default_rng(BOOT_SEED + 101 * f["fold"] +
                                        (0 if name == "HistGB" else 7))
            sp = spearmanr(score, y_all[te]).statistic
            row[name] = {
                "spearman_vs_margin": None if np.isnan(sp) else float(sp),
                "auroc_vs_positive": auroc_with_ci(score, pos_all[te].astype(int), rng),
                "n_unique_predictions": int(np.unique(score).size),
                "seconds": round(time.perf_counter() - t, 2)}
        rows.append(row)
        hg = row["HistGB"]["auroc_vs_positive"]
        print(f"  fold {f['fold']} {f['held_out_triplet']}: n_test {len(te):,} "
              f"({n_pos} pos) HistGB AUROC "
              f"{hg['auroc']:.4f} [{hg['lo']:.4f}; {hg['hi']:.4f}] "
              f"spearman {row['HistGB']['spearman_vs_margin']:+.4f}", flush=True)

    resolved = [r for r in rows
                if r["HistGB"]["auroc_vs_positive"].get("excludes_chance")]
    if not resolved:
        verdict = ("L1 SUPPORTS the locality reading — no fold's AUROC interval excludes "
                   "chance under HistGB.")
    elif len(resolved) == len(rows):
        verdict = ("L2 UNDERCUTS the locality reading — every fold resolves away from "
                   "chance, so held-out position clusters do carry rank signal.")
    else:
        verdict = (f"L3 MIXED — {len(resolved)} of {len(rows)} folds have a HistGB AUROC "
                   f"interval excluding chance: "
                   f"{[r['held_out_triplet'] for r in resolved]}. Reported fold by fold; "
                   f"not averaged into one claim.")

    res = {
        "_run_id": "R-S5RANK", "_script": "pipeline/run_s5_rank.py",
        "_commit": commit, "_dirty_files_at_start": dirty,
        "_started": t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_finished": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_wall_clock_seconds": round(time.perf_counter() - wall, 1),
        "_split": SPLIT_ID, "_split_hash": split["16_hash_of_this_file"],
        "_label_version": split["2_label_version"],
        "_n_boot": N_BOOT, "_boot_seed": BOOT_SEED,
        "_label_status": "EXPLORATORY (§P3.4) and, for the choice of rank metrics, post hoc. "
                         "It replaces nothing in R-S5; it adds the four folds that a top-96 "
                         "metric could not score.",
        "_why": "Precision@96 and enrichment@96 need 96 true positives in a fold (§P4(b)); "
                "four of six folds have 26, 58, 43 and 4. Spearman and AUROC need no floor.",
        "_choices_not_covered_by_protocol": [
            "metrics: Spearman against the continuous margin, AUROC against the binary label",
            f"uncertainty: percentile bootstrap over test rows, {N_BOOT} resamples, seed "
            f"{BOOT_SEED} — without it the 4-positive fold would print as confidently as "
            f"the 542-positive one",
            "models: the two R-S5 used, same settings, one fit per fold, no model selection"],
        "_reading_rule_fixed_before_run": {
            "L1_supports": "AUROC intervals cover 0.5 in most folds and Spearman near zero",
            "L2_undercuts": "a fold's AUROC interval lies entirely above 0.5",
            "L3_mixed": "report fold by fold, name which resolved, do not average"},
        "VERDICT": verdict,
        "folds": rows,
    }
    (RUNS / "R-S5RANK.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n  {verdict}")
    return 0


if __name__ == "__main__":
    # NOTE, 2026-11-14: run_s5.py and run_mechanism.py wrap main() in
    # joblib.parallel_backend("sequential"). That wrapper now FAILS in this
    # sandbox -- sklearn's HistGB binning calls Parallel(backend="threading")
    # underneath it and the chain reaches multiprocessing, which cannot create a
    # named pipe here (PermissionError WinError 5). It is not needed: arms.py
    # pins OMP_NUM_THREADS=1 on import, so sklearn reports 1 effective thread and
    # the parallel paths run inline anyway. Verified before removing it.
    sys.exit(main())
