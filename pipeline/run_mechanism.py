#!/usr/bin/env python3
"""
pipeline/run_mechanism.py — CONTROLLED measurement of the "local ranking within a
position cluster" mechanism, on the frozen test set of S1-J70-01.

  python pipeline/run_mechanism.py

--------------------------------------------------------------------------------
LABELLED `post hoc` — AT THE MOMENT OF DOING IT, §P11
--------------------------------------------------------------------------------
This experiment is NOT in the protocol. It grew out of a POST HOC observation: on
the same test set, the S0 interpretive ceiling (SS->SS) sits BELOW S1 (EP->SS), and
the reading offered at the time was that S0's label pool is DILUTED — the share of
budget-pool labels lying inside the test set's own position cluster is 8.6678% for
S1 against 4.8027% for S0.

That reading is an interpretation rather than a direct measurement, because the
two splits differ in overall pool composition rather than a single controlled
variable. This script turns it into a controlled measurement by holding
everything else fixed and varying exactly one quantity (`g`).

NOTHING HERE MAY CHANGE THE LOCKED CONFIRMATORY TEST (§P7: B - A at budget 100,
"inconclusive"). This answers a DIFFERENT question.

--------------------------------------------------------------------------------
DESIGN
--------------------------------------------------------------------------------
Held fixed: the test set (5,732 rows, 146 positives, base rate 2.5471%), the budget
size (100 — the confirmatory budget point), arm A's model-selection procedure (§P6:
three models, CV grouped by cluster, inside TRAIN only), the metric
(Precision@K=96), and the number of seeds (50).

Varied, and only this: `g` = how many of the 100 budget labels lie inside the test
set's position cluster (triplets 60·64·67 and 86·89·93). Call these GOLD labels.

  g in {0, 2, 5, 10, 20, 40, 100}

The remaining 100 - g labels come from ONE source, which separates "position
overlap" from "same library":

  filler = SS_other : same SS library, but the four OTHER triplets (no position
                      overlap with the test set)
  filler = EP       : a DIFFERENT library (error-prone PCR) — arm B's own source

How to read the result (fixed before the run):
  - enrichment tracks `g` and barely moves when the filler changes
      => the mechanism is local coverage within the test position cluster.
  - enrichment tracks the filler and not `g`
      => the mechanism is library identity rather than position-cluster coverage.
  - neither moves => this measurement does not resolve; report as inconclusive.

All three outcomes are pre-specified and reported verbatim.

--------------------------------------------------------------------------------
DEVIATIONS FROM THE PROTOCOL, DECLARED
--------------------------------------------------------------------------------
1. §P5 draws budgets by CLUSTER. Here budgets are drawn by ROW, stratified by
   source, because the controlled variable IS the number of gold rows and cluster
   draws cannot hit an exact `g`. This is a controlled experiment, not an arm, and
   it replaces no arm.
2. At g = 100 the two fillers coincide (no room left for filler) — run once,
   filler recorded as '-'.
3. CV grouping uses the real cluster ids where the registry has them (the S1 and S0
   budget pools both record `_budget_pool_groups`). The EP side has no cluster ids
   in the split file, so each EP row forms its own group — the conservative choice,
   since it cannot leak inside CV.
4. No separate R-NULL gate for this experiment: it reuses the same pipeline and the
   same test set, which already passed R-NULL. R-NULL.PASS is still checked first.

Outputs: results/runs/R-MECH_S1.json · results/runs/R-MECH_S1_per_seed.csv
"""
from __future__ import annotations
import json, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import parallel_backend
from scipy.sparse import vstack as spvstack
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arms as A

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
SPLIT_S1 = "S1-J70-01"
SPLIT_S0 = "S0-TRIP-01"
BUDGET = 100                      # the confirmatory budget point (§P7)
GOLD_LEVELS = (0, 2, 5, 10, 20, 40, 100)
FILLERS = ("SS_other", "EP")
N_SEEDS = 50                      # §P5
SEED_BASE = 20261112              # fixed, recorded in the output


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


def require_null_pass() -> None:
    p = RUNS / "R-NULL.json"
    if not p.exists():
        raise SystemExit("STOP: R-NULL.json missing — §P11")
    if not json.loads(p.read_text(encoding="utf-8")).get("PASS"):
        raise SystemExit("STOP: R-NULL did not pass (§P11)")


def main() -> int:
    t0 = datetime.now(timezone.utc)
    wall = time.perf_counter()
    commit, dirty = git_state()
    require_null_pass()

    s1 = A.load_split(SPLIT_S1)
    s0 = A.load_split(SPLIT_S0)
    lab = A.load_labels()
    wt = A.wild_type_seq()

    i_te = np.asarray(s1["_test_idx"], dtype=np.int64)
    pool1 = np.asarray(s1["_budget_pool_idx"], dtype=np.int64)
    pool0 = np.asarray(s0["_budget_pool_idx"], dtype=np.int64)
    i_ep = np.asarray(s1["_train_idx"], dtype=np.int64)          # EP source side

    # --- GOLD labels: the 1,434 rows held back (20%) from the two TEST triplets.
    # Do not assume ordering: verify against the variant names recorded in the registry.
    held = list(s1["_held_back_variants"])
    pv = np.asarray(s1["_budget_pool_variants"], dtype=object)
    gold_mask = np.zeros(len(pool1), dtype=bool)
    gold_mask[:len(held)] = True
    assert list(pv[gold_mask]) == held, "_budget_pool_variants order does not match _held_back_variants"
    i_gold = pool1[gold_mask]
    # --- SS rows outside the test triplets: the whole SS pool (S0) minus the gold rows
    i_ss_other = np.setdiff1d(pool0, i_gold, assume_unique=False)
    assert len(np.intersect1d(i_gold, i_te)) == 0, "gold labels must not be in the test set"
    assert len(np.intersect1d(i_ss_other, i_te)) == 0, "SS_other must not be in the test set"
    assert len(np.intersect1d(i_ep, i_te)) == 0, "EP must not be in the test set"

    y = lab["margin"].to_numpy()
    pos = lab["positive"].to_numpy()
    base = float(pos[i_te].mean())
    assert abs(base - float(s1["base_rate_test"])) < 1e-12

    print(f"gold {len(i_gold)} · SS_other {len(i_ss_other)} · EP {len(i_ep)} · "
          f"test {len(i_te)} ({int(pos[i_te].sum())} positives, base {base*100:.4f}%)")

    # --- CV groups. §P6 wants CV grouped by cluster inside train. Use the real cluster
    # ids where the registry has them; give each EP row its own group (see deviation 3).
    g1 = np.asarray(s1["_budget_pool_groups"], dtype=np.int64)
    g0 = np.asarray(s0["_budget_pool_groups"], dtype=np.int64)
    grp_of = {int(i): int(g) for i, g in zip(pool0, g0)}
    grp_of.update({int(i): int(g) for i, g in zip(pool1, g1)})
    OFF = int(max(g1.max(), g0.max())) + 1
    grp_gold = np.array([grp_of[int(i)] for i in i_gold], dtype=np.int64)
    grp_ss = np.array([grp_of[int(i)] for i in i_ss_other], dtype=np.int64)
    grp_ep = OFF + np.arange(len(i_ep), dtype=np.int64)

    # encode each candidate set once
    enc = {}
    for nm, idx, grp in (("gold", i_gold, grp_gold), ("SS_other", i_ss_other, grp_ss),
                         ("EP", i_ep, grp_ep), ("test", i_te, None)):
        Xs, Xo, _ = A.encode(list(lab["seq"].to_numpy()[idx]), wt)
        enc[nm] = (Xs, Xo, idx, grp)
        print(f"  encoded {nm}: {Xs.shape}", flush=True)
    Xs_te, Xo_te, _, _ = enc["test"]

    rows = []
    for g in GOLD_LEVELS:
        fills = ("-",) if g == BUDGET else FILLERS
        for fill in fills:
            for s in range(N_SEEDS):
                rng = np.random.default_rng(SEED_BASE + 1000 * g + 17 * s +
                                            (0 if fill in ("-", "SS_other") else 7))
                parts_s, parts_o, ytr, groups = [], [], [], []
                if g:
                    Xs_g, Xo_g, idx_g, grp_g = enc["gold"]
                    pick_g = rng.choice(len(idx_g), size=g, replace=False)
                    parts_s.append(Xs_g[pick_g]); parts_o.append(Xo_g[pick_g])
                    ytr.append(y[idx_g[pick_g]]); groups.append(grp_g[pick_g])
                nf = BUDGET - g
                if nf:
                    Xs_f, Xo_f, idx_f, grp_f = enc[fill]
                    pick_f = rng.choice(len(idx_f), size=nf, replace=False)
                    parts_s.append(Xs_f[pick_f]); parts_o.append(Xo_f[pick_f])
                    ytr.append(y[idx_f[pick_f]]); groups.append(grp_f[pick_f])
                Xs_tr = spvstack(parts_s).tocsr()
                Xo_tr = np.vstack(parts_o)
                y_tr = np.concatenate(ytr)
                grp = np.concatenate(groups)

                t_fit = time.perf_counter()
                # exactly arm A's procedure (§P6), including the clone and the
                # n_neighbors cap — copied from arms.arm_A so no step drifts
                name, model, cv_r2, _tbl = A.select_model_by_cv(
                    Xs_tr, Xo_tr, y_tr, grp, BUDGET, rng)
                m = A._clone(model)
                if A._family(name) == "kNN" and m.n_neighbors > len(y_tr):
                    m.n_neighbors = len(y_tr)
                score = A._fit_predict(name, m, Xs_tr, Xo_tr, y_tr, Xs_te, Xo_te)
                ev = A.evaluate(score, y[i_te], pos[i_te], base)
                rows.append({"gold": g, "filler": fill, "seed": s, "model": name,
                             "cv_r2": cv_r2,
                             "precision_at_K": ev["precision_at_K"],
                             "enrichment_at_K": ev["enrichment_at_K"],
                             "R2": ev["R2"], "spearman": ev["spearman"],
                             "seconds": time.perf_counter() - t_fit})
            print(f"  g={g:3d} filler={fill:9s} done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(RUNS / "R-MECH_S1_per_seed.csv", index=False)

    summary = []
    for (g, fill), sub in df.groupby(["gold", "filler"], sort=True):
        e = sub.enrichment_at_K.to_numpy()
        summary.append({
            "gold": int(g), "filler": fill, "S": len(sub),
            "mean_enrichment": float(e.mean()),
            "sd_enrichment": float(e.std(ddof=1)),
            "se_enrichment": float(e.std(ddof=1) / np.sqrt(len(e))),
            "mean_precision_at_K": float(sub.precision_at_K.mean()),
            "mean_R2": float(sub.R2.mean()),
            "mean_spearman": float(sub.spearman.mean()),
            "model_counts": sub.model.map(A._family).value_counts().to_dict(),
            "median_seconds": float(sub.seconds.median())})

    def mean_at(g, fill):
        m = df[(df.gold == g) & (df.filler == fill)]
        return float(m.enrichment_at_K.mean()) if len(m) else None

    # trend against g, per filler (g = 100 is shared, append it to both)
    trend = {}
    for fill in FILLERS:
        xs, ys = [], []
        for g in GOLD_LEVELS:
            v = mean_at(g, fill) if g != BUDGET else mean_at(g, "-")
            if v is not None:
                xs.append(g); ys.append(v)
        if len(xs) >= 2:
            trend[fill] = {"gold_levels": xs, "mean_enrichment": ys,
                           "spearman_vs_gold": float(spearmanr(xs, ys).statistic)}

    filler_gap = {str(g): {"SS_other": mean_at(g, "SS_other"), "EP": mean_at(g, "EP"),
                           "diff_SS_minus_EP": (
                               None if mean_at(g, "SS_other") is None or mean_at(g, "EP") is None
                               else mean_at(g, "SS_other") - mean_at(g, "EP"))}
                  for g in GOLD_LEVELS}

    # paired contrast between the two fillers at each g, over the shared seed index
    filler_contrast = {}
    for g in GOLD_LEVELS:
        if g == BUDGET:
            continue
        a = df[(df.gold == g) & (df.filler == "SS_other")].sort_values("seed").enrichment_at_K.to_numpy()
        b = df[(df.gold == g) & (df.filler == "EP")].sort_values("seed").enrichment_at_K.to_numpy()
        if len(a) == len(b) == N_SEEDS:
            filler_contrast[str(g)] = A.paired_t_interval(a - b)

    res = {
        "_run_id": "R-MECH_S1", "_script": "pipeline/run_mechanism.py",
        "_commit": commit, "_dirty_files_at_start": dirty,
        "_started": t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_finished": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_wall_clock_seconds": round(time.perf_counter() - wall, 1),
        "_split_test_from": SPLIT_S1, "_split_hash": s1["16_hash_of_this_file"],
        "_label_version": s1["2_label_version"],
        "_K": A.K_TOPK, "_budget": BUDGET, "_seeds": N_SEEDS, "_seed_base": SEED_BASE,
        "_base_rate_test": base, "_n_positive_test": int(pos[i_te].sum()),
        "_label_status": "POST HOC — this experiment is not in the protocol; labelled at the "
                         "moment of doing it per §P11. It does not touch the locked "
                         "confirmatory test.",
        "_design": {
            "fixed": ["test set", f"budget = {BUDGET}", "arm A model selection (§P6)",
                      f"S = {N_SEEDS}", "Precision@K=96"],
            "varied": "g = number of budget labels inside the test set's position cluster "
                      "(triplets 60·64·67 and 86·89·93)",
            "gold_levels": list(GOLD_LEVELS), "fillers": list(FILLERS),
            "n_gold_available": int(len(i_gold)),
            "n_SS_other_available": int(len(i_ss_other)),
            "n_EP_available": int(len(i_ep))},
        "_deviations_from_protocol": [
            "§P5 draws budgets by CLUSTER; here they are drawn by ROW, stratified by source, "
            "because the controlled variable is the number of gold rows. This is a controlled "
            "experiment, not an arm, and it replaces no arm.",
            "At g = 100 the two fillers coincide — run once, filler recorded as '-'.",
            "EP rows have no cluster ids in the split file, so each EP row is its own CV "
            "group (conservative: it cannot leak inside CV)."],
        "_reading_rule_fixed_before_run": {
            "position_overlap": "enrichment tracks g and barely moves when the filler changes",
            "library_identity": "enrichment tracks the filler and not g",
            "inconclusive": "neither moves — report exactly that"},
        "per_cell": summary,
        "trend_vs_gold": trend,
        "filler_gap_at_each_gold": filler_gap,
        "filler_contrast_paired_by_seed": filler_contrast,
    }
    (RUNS / "R-MECH_S1.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    print("\n--- controlled mechanism measurement (post hoc) ---")
    for s in summary:
        print(f"  g={s['gold']:3d} filler={s['filler']:9s} enrichment "
              f"{s['mean_enrichment']:.4f} (se {s['se_enrichment']:.4f})  "
              f"P@96 {s['mean_precision_at_K']:.4f}  {s['model_counts']}")
    for fill, tr in trend.items():
        print(f"  trend vs g, filler {fill}: spearman {tr['spearman_vs_gold']:+.4f}")
    return 0


if __name__ == "__main__":
    with parallel_backend("sequential"):
        sys.exit(main())
