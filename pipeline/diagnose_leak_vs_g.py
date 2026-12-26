#!/usr/bin/env python3
"""
pipeline/diagnose_leak_vs_g.py — the registered leak rule, applied to the training
sets the arms actually used.

  python pipeline/diagnose_leak_vs_g.py

--------------------------------------------------------------------------------
WHY
--------------------------------------------------------------------------------
§P11 registers a leak rule: a split is declared leaking when more than 5% of test
variants lie within Hamming distance 1 of a training variant. The split registry
records 0.8025% for S1-J70-01 and `declared_leaking: false`, and the manuscript
leans on that.

That number was computed against the SOURCE side only — the 107,714 EP rows that
`build_splits.py` passes as `train_full`. Every arm also trains on target budget
labels, and the gold rows among them are the 20% held back from the SAME position
triplets as the test set, by the same 80/20 cut. They were never passed through
the diagnostic.

This diagnostic applies the exact Hamming <= 1 proximity audit to every active
training set reported in the study (source pool, budget draws at b = 20/100/500,
and all cells of the mechanism sweep) to determine whether `g` varies position
overlap alone or co-varies with single-substitution train-test proximity.

--------------------------------------------------------------------------------
WHAT IT MEASURES
--------------------------------------------------------------------------------
1. LEAK AGAINST g. For every cell of the mechanism experiment, rebuilt with the
   same seed base and the same draw code, the percentage of test variants within
   Hamming 1 of one of that cell's 100 training rows. Reported as a mean over
   seeds per (g, filler), with the count of draws that exceed the registered 5%.

2. LEAK FOR THE REGISTERED ARMS. The same rule for arm A's budget draws at 20,
   100 and 500 — the budget points the confirmatory test and the signed-area
   statistic are computed on — and for the source side alone, to reproduce the
   0.8025% already on record and show it is the same computation.

3. CAN THE TWO BE SEPARATED? A third question, which decides what the paper can
   claim. Position overlap and Hamming-1 proximity can only be told apart by
   training rows that SHARE the test set's mutated positions but are NOT within
   one substitution of any test variant. This counts how many such rows exist in
   each candidate pool under BOTH conditions, and how many are positives: a row in
   another position cluster is far from the test set but contributes no overlap, and
   a budget with no positives teaches nothing and would not be a usable contrast.

--------------------------------------------------------------------------------
HOW TO READ IT — FIXED BEFORE THE RUN
--------------------------------------------------------------------------------
  (K1) LEAK IS FLAT IN g — the percentage does not rise materially with `g`.
       Then `g` varies position overlap and not proximity, the mechanism claim
       stands as written, and this file is a diagnostic that cleared it.

  (K2) LEAK RISES WITH g — the experiment varies position overlap and single-step
       proximity simultaneously. Under a fixed budget, local ranking tracks labels
       drawn from the test set's mutated-position cluster, which this design alone
       cannot separate from near-neighbor proximity without a distance-constrained
       control.

  (K3) Independently of K1/K2, if the separating rows of measurement 3 exist in
       usable numbers WITH positives, a separating sweep at d_H >= 2 is feasible.
       Otherwise, the two readings are inseparable in this library by construction.

No outcome here changes a number already published. The confirmatory test, the
mechanism curves and the representation control all stand as measured; what can
change is what the manuscript is entitled to say they mean.

--------------------------------------------------------------------------------
IMPLEMENTATION NOTES
--------------------------------------------------------------------------------
Hamming is counted over the 194 wild-type-aligned columns, which is what
`build_splits.nn_hamming` computes for equal-length rows
(|P(x)| + |P(y)| - |P∩| - |M∩| is the per-position mismatch count). Rows whose
projected length differs are encoded by the same `arms.encode` path the arms use,
so the diagnostic sees exactly the representation the models saw.

For each candidate row the set of test rows within Hamming 1 is precomputed once
as a sparse boolean matrix; a cell's leak percentage is then the size of the union
of its rows' neighbour sets, which makes 650 cells cheap.

Output: results/runs/R-LEAKG_S1.json
"""
from __future__ import annotations
import json, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arms as A

from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
SPLIT_S1 = "S1-J70-01"
SPLIT_S0 = "S0-TRIP-01"
BUDGET = 100
GOLD_LEVELS = (0, 2, 5, 10, 20, 40, 100)
FILLERS = ("SS_other", "EP")
N_SEEDS = 50
SEED_BASE = 20261112              # identical to run_mechanism.py — same draws
ARM_A_BUDGETS = (20, 100, 500)
LEAK_THRESHOLD = 5.0              # §P11, percent of test rows
HAMMING = 1                       # §P11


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


def neighbour_matrix(Cand: np.ndarray, Te: np.ndarray, chunk: int = 256) -> csr_matrix:
    """(n_candidates x n_test) boolean: candidate within Hamming<=1 of that test row."""
    rows, cols = [], []
    for s in range(0, len(Cand), chunk):
        blk = Cand[s:s + chunk]
        for t in range(0, len(Te), 2048):
            d = (blk[:, None, :] != Te[None, t:t + 2048, :]).sum(2)
            r, c = np.nonzero(d <= HAMMING)
            if len(r):
                rows.append(r + s); cols.append(c + t)
    if not rows:
        return csr_matrix((len(Cand), len(Te)), dtype=bool)
    r = np.concatenate(rows); c = np.concatenate(cols)
    return csr_matrix((np.ones(len(r), bool), (r, c)), shape=(len(Cand), len(Te)))


def leak_pct(nbr: csr_matrix, pick: np.ndarray, n_test: int) -> float:
    """Percent of test rows within Hamming<=1 of at least one picked candidate."""
    if len(pick) == 0:
        return 0.0
    hit = np.zeros(n_test, bool)
    sub = nbr[pick]
    hit[sub.indices] = True
    return 100.0 * float(hit.mean())


def main() -> int:
    t0 = datetime.now(timezone.utc)
    wall = time.perf_counter()
    commit, dirty = git_state()

    s1 = A.load_split(SPLIT_S1)
    s0 = A.load_split(SPLIT_S0)
    lab = A.load_labels()
    wt = A.wild_type_seq()
    seqs = lab.seq.to_numpy()
    pos = lab["positive"].to_numpy()

    i_te = np.asarray(s1["_test_idx"], np.int64)
    pool1 = np.asarray(s1["_budget_pool_idx"], np.int64)
    pool0 = np.asarray(s0["_budget_pool_idx"], np.int64)
    i_ep = np.asarray(s1["_train_idx"], np.int64)
    held = list(s1["_held_back_variants"])
    i_gold = pool1[:len(held)]
    assert list(np.asarray(s1["_budget_pool_variants"], dtype=object)[:len(held)]) == held
    i_ss = np.setdiff1d(pool0, i_gold)

    def ordmat(idx):
        _, Xo, _ = A.encode(list(seqs[idx]), wt)
        return Xo[:, :194].astype(np.uint8)

    Te = ordmat(i_te)
    n_test = len(Te)
    cand = {"gold": i_gold, "SS_other": i_ss, "EP": i_ep, "pool": pool1}
    nbr, mind = {}, {}
    for nm, idx in cand.items():
        t = time.perf_counter()
        M = ordmat(idx)
        nbr[nm] = neighbour_matrix(M, Te)
        mind[nm] = np.asarray(nbr[nm].sum(axis=1)).ravel()
        print(f"  neighbours for {nm}: {len(idx)} rows, "
              f"{int((mind[nm] > 0).sum())} with a test neighbour "
              f"({time.perf_counter()-t:.0f}s)", flush=True)

    # ---- 1. leak against g, same draws as run_mechanism.py
    per_cell = []
    for g in GOLD_LEVELS:
        for fill in (("-",) if g == BUDGET else FILLERS):
            vals = []
            for s in range(N_SEEDS):
                rng = np.random.default_rng(SEED_BASE + 1000 * g + 17 * s +
                                            (0 if fill in ("-", "SS_other") else 7))
                hit = np.zeros(n_test, bool)
                if g:
                    p = rng.choice(len(i_gold), size=g, replace=False)
                    hit[nbr["gold"][p].indices] = True
                nf = BUDGET - g
                if nf:
                    key = "SS_other" if fill in ("-", "SS_other") else "EP"
                    p = rng.choice(len(cand[key]), size=nf, replace=False)
                    hit[nbr[key][p].indices] = True
                vals.append(100.0 * float(hit.mean()))
            per_cell.append({"gold": g, "filler": fill, "S": N_SEEDS,
                             "mean_leak_pct": float(np.mean(vals)),
                             "min_leak_pct": float(np.min(vals)),
                             "max_leak_pct": float(np.max(vals)),
                             "n_draws_over_threshold": int(sum(v > LEAK_THRESHOLD for v in vals))})
            print(f"  g={g:3d} {fill:9s} leak {np.mean(vals):6.2f}% "
                  f"({sum(v > LEAK_THRESHOLD for v in vals)}/{N_SEEDS} over)", flush=True)

    # ---- 2. the registered arms
    # Use the exact saved draws the arms trained on (budget_draws_S1.json), rather than
    # regenerating fresh draws. budget_draws_S1.json indexes positions in the split's
    # budget pool, matching nbr["pool"] directly.
    draws = json.loads((RUNS / "budget_draws_S1.json").read_text(encoding="utf-8"))["draws"]
    arm_a = []
    for B in ARM_A_BUDGETS:
        vals = []
        for sd in range(N_SEEDS):
            pick = np.asarray(draws[f"{sd}|{B}"], dtype=np.int64)
            assert len(pick) == B and pick.max() < len(pool1), (sd, B, len(pick))
            vals.append(leak_pct(nbr["pool"], pick, n_test))
        arm_a.append({"budget": B, "S": N_SEEDS, "mean_leak_pct": float(np.mean(vals)),
                      "min_leak_pct": float(np.min(vals)), "max_leak_pct": float(np.max(vals)),
                      "n_draws_over_threshold": int(sum(v > LEAK_THRESHOLD for v in vals)),
                      "draw_source": "budget_draws_S1.json"})
        print(f"  arm A budget {B:3d}: leak {np.mean(vals):6.2f}% "
              f"({arm_a[-1]['n_draws_over_threshold']}/{N_SEEDS} over)", flush=True)
    source_only = leak_pct(nbr["EP"], np.arange(len(i_ep)), n_test)

    # ---- 3. can position overlap be separated from proximity?
    # A separating row must satisfy BOTH conditions: it mutates at least one of the
    # test set's own saturated positions (so it carries position overlap) AND it sits
    # at Hamming >= 2 from every test variant (so it carries no near-duplicate
    # proximity). Counting only the second condition scores rows in OTHER position
    # clusters as separating, which they are not: they have no overlap to contribute.
    test_positions = sorted({int(q) for tri in s1["7_triplet_assignment"]["test"] for q in tri})
    cols = [q - 1 for q in test_positions]
    wt_ord = ordmat(np.array([int(np.flatnonzero(seqs == wt)[0])], dtype=np.int64))[0]
    sep = {}
    for nm in ("gold", "SS_other", "EP"):
        M = ordmat(cand[nm])
        touches = (M[:, cols] != wt_ord[cols]).any(axis=1)
        far = mind[nm] == 0                       # no test row within Hamming 1
        both = touches & far
        sep[nm] = {"n_rows": int(len(cand[nm])),
                   "n_touching_test_positions": int(touches.sum()),
                   "n_at_hamming_ge_2_from_every_test_row": int(far.sum()),
                   "n_separating_rows_both_conditions": int(both.sum()),
                   "n_positive_among_separating": int(pos[cand[nm]][both].sum())}
        print(f"  {nm}: touches test positions {int(touches.sum())}, far {int(far.sum())}, "
              f"SEPARATING {int(both.sum())} "
              f"({sep[nm]['n_positive_among_separating']} positive)", flush=True)

    rise = per_cell[0]["mean_leak_pct"], [c for c in per_cell if c["gold"] == BUDGET][0]["mean_leak_pct"]
    flat = abs(rise[1] - rise[0]) < 2.0
    usable = any(v["n_separating_rows_both_conditions"] >= BUDGET
                 and v["n_positive_among_separating"] > 0 for v in sep.values())
    if flat:
        verdict = ("K1 LEAK IS FLAT IN g — the mechanism experiment varies position overlap "
                   "and not proximity; the claim stands as written.")
    else:
        verdict = (f"K2 LEAK RISES WITH g — from {rise[0]:.2f}% at g=0 to {rise[1]:.2f}% at "
                   f"g={BUDGET}. Position overlap and single-step proximity co-vary in this "
                   "sweep and require a distance-constrained control to separate.")
    verdict += (" K3: a separating draw IS possible — rerun the sweep on rows that share the "
                "test positions at Hamming >= 2." if usable else
                " K3: NO separating draw exists with positives in it, so position overlap and "
                "Hamming-1 proximity are inseparable in this library by construction — that is "
                "the finding to report, not a gap to apologise for.")

    res = {
        "_run_id": "R-LEAKG_S1", "_script": "pipeline/diagnose_leak_vs_g.py",
        "_commit": commit, "_dirty_files_at_start": dirty,
        "_started": t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_finished": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_wall_clock_seconds": round(time.perf_counter() - wall, 1),
        "_split": SPLIT_S1, "_split_hash": s1["16_hash_of_this_file"],
        "_n_test": n_test, "_threshold_pct": LEAK_THRESHOLD, "_hamming": HAMMING,
        "_seed_base": SEED_BASE, "_seeds": N_SEEDS,
        "_label_status": "DIAGNOSTIC, exploratory — measures active-training-set proximity "
                         "across all reported draws without altering any model fit.",
        "_rule_as_registered": s1["_leak_diagnostic"]["rule"],
        "_reported_in_registry": s1["_leak_diagnostic"]["pct_test_with_nn_le_1"],
        "_reading_rule_fixed_before_run": {
            "K1_flat": "leak does not rise materially with g — claim stands",
            "K2_rises": "leak rises with g — the experiment varies two things",
            "K3_separable": "enough rows share the positions at Hamming >= 2, with positives, "
                            "to run a separating sweep"},
        "VERDICT": verdict,
        "source_side_only_recomputed_pct": source_only,
        "leak_vs_gold": per_cell,
        "arm_A_budget_draws": arm_a,
        "separability": sep,
    }
    (RUNS / "R-LEAKG_S1.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n  source side alone, recomputed: {source_only:.4f}% "
          f"(registry records {res['_reported_in_registry']:.4f}%)")
    print(f"  {verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
