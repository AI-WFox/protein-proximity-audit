#!/usr/bin/env python3
"""
pipeline/run_mechanism_matched.py — position overlap WITHOUT near-duplicate
proximity: the experiment that decides what the paper is allowed to claim.

  python pipeline/run_mechanism_matched.py

--------------------------------------------------------------------------------
WHAT THIS SETTLES
--------------------------------------------------------------------------------
R-MECH_S1 varies `g`, the number of budget labels drawn from the test set's own
position cluster, and finds enrichment rising from 0.7852x to 3.9015x. The paper
reads that as a statement about position overlap.

R-LEAKG_S1 shows the reading is not safe as it stands. Raising `g` also raises the
share of test variants sitting within Hamming 1 of a training variant, from 0.00%
at g=0 to 32.42% at g=100, crossing the registered 5% leak threshold between g=10
and g=20. The gold rows are the 20% held back from the SAME triplets by the same
80/20 cut, so in that design position overlap and near-duplicate proximity are the
same move. 1,378 of the 1,434 gold rows sit at Hamming 1 from some test variant.

They can be separated, but not with gold rows — only 56 are far enough and none of
those is a positive. The error-prone PCR library supplies the separation instead:
8,988 EP rows mutate at least one of the test set's saturated positions while
sitting at Hamming >= 2 from EVERY test variant, and 87 of them are positive. Those
rows carry position overlap and carry no near-duplicate proximity.

This run sweeps `g` over exactly those rows.

--------------------------------------------------------------------------------
DESIGN
--------------------------------------------------------------------------------
Held fixed, as in run_mechanism.py: the frozen S1 test set, budget 100, arm A's
model-selection procedure (§P6), S = 50 seeds, Precision@K=96 and enrichment.

Varied: `g` = how many of the 100 budget labels come from `EP_overlap_far` —
error-prone PCR rows that mutate a test position and lie at Hamming >= 2 from every
test variant. The remaining 100 - g come from `EP_nonoverlap` — EP rows that touch
no test position at all. Both sources are EP, so the library of origin is constant
across the whole sweep and cannot explain any trend.

`g` in {0, 2, 5, 10, 20, 40, 100}, the levels of the original sweep.

The leak percentage of every cell is computed and recorded alongside the
enrichment, so the claim "this sweep does not leak" is a number in the artifact
rather than an assertion. By construction it should stay at 0.00%; the run asserts
it and aborts if any cell exceeds the registered 5%.

--------------------------------------------------------------------------------
HOW TO READ IT — FIXED BEFORE THE RUN
--------------------------------------------------------------------------------
Primary quantity: Spearman of mean enrichment@96 against `g`, matching the
quantity R-MECH_S1 reports (+0.9643 there).

  (D1) OVERLAP SURVIVES — Spearman >= +0.70. Position overlap raises ranking even
       when every label is at least two substitutions from every test variant. The
       mechanism claim is earned, and is stronger than before because the
       proximity reading has been excluded by construction rather than argued away.

  (D2) OVERLAP DIES — Spearman <= +0.30 while the arm is not degenerate. What
       R-MECH_S1 measured was single-step proximity rather than position overlap
       alone, showing that local ranking gains require d_H <= 1 neighbors rather
       than shared mutated positions at d_H >= 2.

  (D3) DOES NOT RESOLVE — enrichment at or below the 1x chance line across all
       `g`, or constant scores in a majority of cells. Then this sweep carries no
       information about the mechanism and neither reading is supported by it;
       report that and leave the question open.

Between +0.30 and +0.70 is PARTIAL: report the number, do not round it into a bin.

--------------------------------------------------------------------------------
WHAT THIS CANNOT DO, DECLARED BEFORE SEEING THE RESULT
--------------------------------------------------------------------------------
1. The separating rows are EP rows, so they carry mutations at other positions as
   well. "Position overlap without proximity" here means "touches a test position
   and is far", not "differs from the test variants only at test positions" — the
   latter does not exist in this dataset in usable numbers. A trend here is
   evidence that overlap matters without proximity; a flat result is evidence that
   the original trend needed proximity. Neither is evidence about overlap in
   isolation from everything else.
2. The positive rate of the separating pool is far below the gold pool's, so the
   LEVELS are not comparable with R-MECH_S1 and nothing is predicted about them.
   The positive rates of both sources are measured and recorded here so the
   label-balance objection can be checked the way it was for the first experiment.
3. This is EXPLORATORY and post hoc, like the experiment it adjudicates. It does
   not touch the locked confirmatory test.

Outputs: results/runs/R-MECHMATCH_S1.json · R-MECHMATCH_S1_per_seed.csv
"""
from __future__ import annotations
import json, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arms as A                      # BEFORE sklearn: pins OMP_NUM_THREADS=1

import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
SPLIT_S1 = "S1-J70-01"
BUDGET = 100
GOLD_LEVELS = (0, 2, 5, 10, 20, 40, 100)
N_SEEDS = 50
SEED_BASE = 20261114
LEAK_THRESHOLD = 5.0
TREND_SURVIVES = 0.70
TREND_DIES = 0.30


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
    t0 = datetime.now(timezone.utc)
    wall = time.perf_counter()
    commit, dirty = git_state()
    if not json.loads((RUNS / "R-NULL.json").read_text(encoding="utf-8")).get("PASS"):
        raise SystemExit("STOP: R-NULL did not pass (§P11)")

    s1 = A.load_split(SPLIT_S1)
    lab = A.load_labels()
    wt = A.wild_type_seq()
    seqs = lab.seq.to_numpy()
    y = lab["margin"].to_numpy()
    pos = lab["positive"].to_numpy()
    i_te = np.asarray(s1["_test_idx"], np.int64)
    i_ep = np.asarray(s1["_train_idx"], np.int64)
    base = float(pos[i_te].mean())

    def ordmat(idx):
        _, Xo, _ = A.encode(list(seqs[idx]), wt)
        return Xo[:, :194].astype(np.uint8)

    Te = ordmat(i_te)
    EP = ordmat(i_ep)
    wt_ord = ordmat(np.array([int(np.flatnonzero(seqs == wt)[0])], dtype=np.int64))[0]
    cols = [q - 1 for q in sorted({int(x) for tri in s1["7_triplet_assignment"]["test"]
                                   for x in tri})]

    touches = (EP[:, cols] != wt_ord[cols]).any(axis=1)
    rows, colsn = [], []
    for s in range(0, len(EP), 256):
        blk = EP[s:s + 256]
        for t in range(0, len(Te), 2048):
            d = (blk[:, None, :] != Te[None, t:t + 2048, :]).sum(2)
            r, c = np.nonzero(d <= 1)
            if len(r):
                rows.append(r + s); colsn.append(c + t)
    nbr = (csr_matrix((np.ones(len(np.concatenate(rows)), bool),
                       (np.concatenate(rows), np.concatenate(colsn))),
                      shape=(len(EP), len(Te)))
           if rows else csr_matrix((len(EP), len(Te)), dtype=bool))
    far = np.asarray(nbr.sum(axis=1)).ravel() == 0

    sel_overlap = np.flatnonzero(touches & far)        # overlap, no proximity
    sel_plain = np.flatnonzero(~touches & far)         # neither
    print(f"EP_overlap_far {len(sel_overlap)} ({int(pos[i_ep[sel_overlap]].sum())} positive, "
          f"{100*pos[i_ep[sel_overlap]].mean():.4f}%) · "
          f"EP_nonoverlap {len(sel_plain)} ({int(pos[i_ep[sel_plain]].sum())} positive, "
          f"{100*pos[i_ep[sel_plain]].mean():.4f}%) · test {len(i_te)}", flush=True)
    if len(sel_overlap) < BUDGET:
        raise SystemExit("STOP: not enough separating rows to fill the budget")

    Xs_te, Xo_te, _ = A.encode(list(seqs[i_te]), wt)
    enc = {}
    for nm, sel in (("overlap", sel_overlap), ("plain", sel_plain)):
        idx = i_ep[sel]
        Xs, Xo, _ = A.encode(list(seqs[idx]), wt)
        enc[nm] = (Xs, Xo, idx, sel)

    rows_out = []
    for g in GOLD_LEVELS:
        for s in range(N_SEEDS):
            rng = np.random.default_rng(SEED_BASE + 1000 * g + 17 * s)
            parts_s, parts_o, ytr, groups, picked = [], [], [], [], []
            if g:
                Xs_g, Xo_g, idx_g, sel_g = enc["overlap"]
                p = rng.choice(len(idx_g), size=g, replace=False)
                parts_s.append(Xs_g[p]); parts_o.append(Xo_g[p])
                ytr.append(y[idx_g[p]]); groups.append(np.arange(len(p)))
                picked.append(sel_g[p])
            nf = BUDGET - g
            if nf:
                Xs_f, Xo_f, idx_f, sel_f = enc["plain"]
                p = rng.choice(len(idx_f), size=nf, replace=False)
                parts_s.append(Xs_f[p]); parts_o.append(Xo_f[p])
                ytr.append(y[idx_f[p]]); groups.append(10**6 + np.arange(len(p)))
                picked.append(sel_f[p])
            from scipy.sparse import vstack as spv
            Xs_tr = spv(parts_s).tocsr(); Xo_tr = np.vstack(parts_o)
            y_tr = np.concatenate(ytr); grp = np.concatenate(groups)
            pick_all = np.concatenate(picked)
            hit = np.zeros(len(i_te), bool); hit[nbr[pick_all].indices] = True
            leak = 100.0 * float(hit.mean())
            if leak > LEAK_THRESHOLD:
                raise SystemExit(f"STOP: cell g={g} seed={s} leaks {leak:.2f}% — "
                                 "the separating pool is not separating")
            t_fit = time.perf_counter()
            name, model, cv_r2, _ = A.select_model_by_cv(Xs_tr, Xo_tr, y_tr, grp, BUDGET, rng)
            m = A._clone(model)
            if A._family(name) == "kNN" and m.n_neighbors > len(y_tr):
                m.n_neighbors = len(y_tr)
            score = A._fit_predict(name, m, Xs_tr, Xo_tr, y_tr, Xs_te, Xo_te)
            ev = A.evaluate(score, y[i_te], pos[i_te], base)
            rows_out.append({"gold": g, "seed": s, "model": name,
                             "precision_at_K": ev["precision_at_K"],
                             "enrichment_at_K": ev["enrichment_at_K"],
                             "R2": ev["R2"], "spearman": ev["spearman"],
                             "leak_pct": leak,
                             "constant_score": bool(np.ptp(score) == 0),
                             "seconds": time.perf_counter() - t_fit})
        print(f"  g={g:3d} done", flush=True)

    df = pd.DataFrame(rows_out)
    df.to_csv(RUNS / "R-MECHMATCH_S1_per_seed.csv", index=False)

    per_cell, xs, ys = [], [], []
    for g in GOLD_LEVELS:
        sub = df[df.gold == g]
        e = sub.enrichment_at_K.to_numpy()
        per_cell.append({"gold": int(g), "S": len(sub),
                         "mean_enrichment": float(e.mean()),
                         "sd_enrichment": float(e.std(ddof=1)),
                         "se_enrichment": float(e.std(ddof=1) / np.sqrt(len(e))),
                         "mean_precision_at_K": float(sub.precision_at_K.mean()),
                         "mean_leak_pct": float(sub.leak_pct.mean()),
                         "n_constant_score": int(sub.constant_score.sum()),
                         "model_counts": sub.model.map(A._family).value_counts().to_dict()})
        xs.append(g); ys.append(float(e.mean()))
    rho = float(spearmanr(xs, ys).statistic)
    frac_const = float(df.constant_score.mean())
    if all(v <= 1.0 for v in ys) or frac_const > 0.5:
        verdict = ("D3 DOES NOT RESOLVE — the matched sweep is at or below chance everywhere, "
                   "or constant in a majority of cells. It supports neither reading.")
    elif rho >= TREND_SURVIVES:
        verdict = (f"D1 OVERLAP SURVIVES — rho {rho:+.4f} with every label at Hamming >= 2 "
                   "from every test variant. Position overlap raises ranking without "
                   "near-duplicate proximity.")
    elif rho <= TREND_DIES:
        verdict = (f"D2 OVERLAP DIES — rho {rho:+.4f}. Position overlap at d_H >= 2 "
                   "does not reproduce the R-MECH_S1 trend, isolating single-step proximity.")
    else:
        verdict = (f"PARTIAL — rho {rho:+.4f} lies between the pre-fixed {TREND_DIES} and "
                   f"{TREND_SURVIVES}. Report the number; do not bin it.")

    res = {
        "_run_id": "R-MECHMATCH_S1", "_script": "pipeline/run_mechanism_matched.py",
        "_commit": commit, "_dirty_files_at_start": dirty,
        "_started": t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_finished": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_wall_clock_seconds": round(time.perf_counter() - wall, 1),
        "_split_test_from": SPLIT_S1, "_split_hash": s1["16_hash_of_this_file"],
        "_K": A.K_TOPK, "_budget": BUDGET, "_seeds": N_SEEDS, "_seed_base": SEED_BASE,
        "_base_rate_test": base, "_n_test": int(len(i_te)),
        "_pools": {
            "EP_overlap_far": {"n": int(len(sel_overlap)),
                               "n_positive": int(pos[i_ep[sel_overlap]].sum()),
                               "positive_rate_pct": float(100 * pos[i_ep[sel_overlap]].mean()),
                               "definition": "EP rows mutating at least one test position and "
                                             "at Hamming >= 2 from every test variant"},
            "EP_nonoverlap": {"n": int(len(sel_plain)),
                              "n_positive": int(pos[i_ep[sel_plain]].sum()),
                              "positive_rate_pct": float(100 * pos[i_ep[sel_plain]].mean()),
                              "definition": "EP rows touching no test position, Hamming >= 2"}},
        "_label_status": "EXPLORATORY — tests whether position overlap alone drives "
                         "enrichment when Hamming-1 proximity is held strictly at 0%.",
        "_reading_rule_fixed_before_run": {
            "primary_quantity": "Spearman of mean enrichment@96 against g",
            "D1_overlap_survives": f"rho >= {TREND_SURVIVES}",
            "D2_overlap_dies": f"rho <= {TREND_DIES} — overlap without d_H <= 1 proximity does not drive ranking",
            "D3_does_not_resolve": "at or below 1x across all g, or constant in most cells",
            "partial": f"between {TREND_DIES} and {TREND_SURVIVES} — report, do not bin"},
        "_what_this_cannot_do": [
            "the separating rows are EP rows carrying mutations elsewhere, so this tests "
            "'touches a test position and is far', not overlap in isolation",
            "the separating pool's positive rate is far below the gold pool's, so LEVELS are "
            "not comparable with R-MECH_S1 and nothing is predicted about them",
            "both sources are EP, so library of origin is constant and cannot explain a trend"],
        "VERDICT": verdict,
        "spearman_vs_gold": rho,
        "fraction_constant_score": frac_const,
        "max_cell_leak_pct": float(df.leak_pct.max()),
        "per_cell": per_cell,
    }
    (RUNS / "R-MECHMATCH_S1.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    for c in per_cell:
        print(f"  g={c['gold']:3d} enrichment {c['mean_enrichment']:.4f} "
              f"(se {c['se_enrichment']:.4f}) leak {c['mean_leak_pct']:.2f}% "
              f"const {c['n_constant_score']:2d}/50")
    print(f"\n  rho = {rho:+.4f} · max cell leak {df.leak_pct.max():.2f}%")
    print(f"  {verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
