#!/usr/bin/env python3
"""
pipeline/run_mechanism_replication.py — repeat the position-cluster experiment on a
position cluster that has never been used, under a prediction fixed in advance.

  python pipeline/run_mechanism_replication.py

--------------------------------------------------------------------------------
WHY THIS EXISTS, AND WHAT IT CHANGES ABOUT THE CLAIM
--------------------------------------------------------------------------------
R-MECH_S1 was specified after inspecting the primary S1/S0 split results and is
therefore exploratory. To test whether the observed mechanism generalizes out of
sample, this script evaluates a pre-specified shape prediction on an untouched
held-out triplet.

The mechanism makes a prediction that can be checked on data the first experiment
never touched. Triplet 135-138-139 is one of the two clusters §P5 designated INTACT:
no arm was permitted to draw from it, it was never part of a test set, and it was
never in a budget pool. If ranking is governed by position overlap rather than by
library of origin, rebuilding the same design around that cluster must reproduce
the same SHAPE of curve.

PREDICTION, FIXED BEFORE THIS FILE WAS RUN AND COMMITTED WITH IT:
  P1  Mean enrichment rises with `g` for BOTH fillers — positive rank correlation
      against `g`, for the same grid as the original.
  P2  The two fillers do not separate at a majority of the levels where both exist
      (the paired interval covers zero at more than half of them).
  P3  NOT predicted: the LEVELS. This cluster's base rate is far higher than the
      original test set's, so enrichment values are not comparable in magnitude and
      no claim is made about them. Only the shape is under test.

A failure of P1 falsifies the mechanism as stated. A failure of P2 would indicate that
library of origin matters. Either outcome is reported verbatim.

This experiment is STILL not in the registered protocol. What it buys is narrower
and worth stating exactly: the claim moves from "specified after the results were
known" to "specified after the results were known, then reproduced on a held-out
cluster under a prediction registered before the replication ran".

--------------------------------------------------------------------------------
DESIGN — identical to run_mechanism.py except for the target cluster
--------------------------------------------------------------------------------
Target cluster: triplet 135-138-139, rows taken from the leave-one-triplet-out
registry entry. Split 80/20 with rng(2026), mirroring the registered rule in §P4:
80% of the cluster's rows become the frozen test set, the held-back 20% become the
gold label source. Fillers: SS_other = the other five triplets; EP = the same
error-prone-PCR source side as the original. Budget 100, S = 50, arm A's selection
procedure, Precision@K=96.

Deviations carried over from the original, unchanged: budgets are drawn by ROW
stratified by source rather than by cluster, because the controlled variable is the
gold count; at g = 100 the fillers coincide and the cell is run once; EP rows have
no cluster ids so each is its own CV group.

Outputs: results/runs/R-MECH2_T135.json · results/runs/R-MECH2_T135_per_seed.csv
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
TARGET_TRIPLET = [135, 138, 139]
TEST_FRACTION = 0.80              # §P4 rule, mirrored
SPLIT_SEED = 2026                 # §P4 rule, mirrored
BUDGET = 100
GOLD_LEVELS = (0, 2, 5, 10, 20, 40, 100)
FILLERS = ("SS_other", "EP")
N_SEEDS = 50
SEED_BASE = 20261113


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

    s1 = A.load_split("S1-J70-01")
    s5 = A.load_split("S5-LOTO-01")
    lab = A.load_labels()
    wt = A.wild_type_seq()

    fold = [f for f in s5["folds"] if f["held_out_triplet"] == TARGET_TRIPLET]
    if len(fold) != 1:
        raise SystemExit(f"STOP: triplet {TARGET_TRIPLET} not found in S5-LOTO-01")
    fold = fold[0]

    # the target cluster must be one §P5 kept intact, or this is not a held-out check
    intact = [list(x) for x in s1["_budget_pool"]["intact_triplets"]]
    if TARGET_TRIPLET not in intact:
        raise SystemExit(f"STOP: {TARGET_TRIPLET} was not an intact triplet in S1 "
                         f"({intact}); it is not untouched and cannot serve here")

    cluster = np.asarray(fold["test_idx"], dtype=np.int64)
    rng_split = np.random.default_rng(SPLIT_SEED)
    perm = rng_split.permutation(len(cluster))
    n_test = int(round(TEST_FRACTION * len(cluster)))
    i_te = np.sort(cluster[perm[:n_test]])
    i_gold = np.sort(cluster[perm[n_test:]])

    i_ss = np.asarray(fold["train_idx"], dtype=np.int64)      # the other five triplets
    i_ep = np.asarray(s1["_train_idx"], dtype=np.int64)

    for nm, idx in (("gold", i_gold), ("SS_other", i_ss), ("EP", i_ep)):
        if len(np.intersect1d(idx, i_te)):
            raise SystemExit(f"STOP: {nm} overlaps the test set")

    y = lab["margin"].to_numpy()
    pos = lab["positive"].to_numpy()
    base = float(pos[i_te].mean())
    n_pos = int(pos[i_te].sum())
    if n_pos < 96:
        raise SystemExit(f"STOP: test set holds {n_pos} positives, below the §P4 floor of 96")

    print(f"target cluster {TARGET_TRIPLET} · test {len(i_te)} rows ({n_pos} positives, "
          f"base {base*100:.4f}%) · gold {len(i_gold)} · SS_other {len(i_ss)} · EP {len(i_ep)}")

    g_ss = {int(i): int(g) for i, g in zip(np.asarray(s1["_budget_pool_idx"]),
                                           np.asarray(s1["_budget_pool_groups"]))}
    OFF = (max(g_ss.values()) if g_ss else 0) + 1
    # rows of this cluster and of the other triplets have no registry cluster id for
    # this design, so each row forms its own CV group — the conservative choice, and
    # the same one the original run applied to the EP side
    grp_gold = OFF + np.arange(len(i_gold), dtype=np.int64)
    grp_ss = OFF + len(i_gold) + np.arange(len(i_ss), dtype=np.int64)
    grp_ep = OFF + len(i_gold) + len(i_ss) + np.arange(len(i_ep), dtype=np.int64)

    enc = {}
    for nm, idx, grp in (("gold", i_gold, grp_gold), ("SS_other", i_ss, grp_ss),
                         ("EP", i_ep, grp_ep), ("test", i_te, None)):
        Xs, Xo, _ = A.encode(list(lab["seq"].to_numpy()[idx]), wt)
        enc[nm] = (Xs, Xo, idx, grp)
        print(f"  encoded {nm}: {Xs.shape}", flush=True)
    Xs_te, Xo_te, _, _ = enc["test"]

    rows = []
    for g in GOLD_LEVELS:
        for fill in (("-",) if g == BUDGET else FILLERS):
            for s in range(N_SEEDS):
                rng = np.random.default_rng(SEED_BASE + 1000 * g + 17 * s +
                                            (0 if fill in ("-", "SS_other") else 7))
                parts_s, parts_o, ytr, groups = [], [], [], []
                if g:
                    Xs_g, Xo_g, idx_g, grp_g = enc["gold"]
                    pick = rng.choice(len(idx_g), size=g, replace=False)
                    parts_s.append(Xs_g[pick]); parts_o.append(Xo_g[pick])
                    ytr.append(y[idx_g[pick]]); groups.append(grp_g[pick])
                nf = BUDGET - g
                if nf:
                    Xs_f, Xo_f, idx_f, grp_f = enc[fill]
                    pick = rng.choice(len(idx_f), size=nf, replace=False)
                    parts_s.append(Xs_f[pick]); parts_o.append(Xo_f[pick])
                    ytr.append(y[idx_f[pick]]); groups.append(grp_f[pick])
                Xs_tr = spvstack(parts_s).tocsr()
                Xo_tr = np.vstack(parts_o)
                y_tr = np.concatenate(ytr)
                grp = np.concatenate(groups)

                t_fit = time.perf_counter()
                name, model, cv_r2, _tbl = A.select_model_by_cv(
                    Xs_tr, Xo_tr, y_tr, grp, BUDGET, rng)
                m = A._clone(model)
                if A._family(name) == "kNN" and m.n_neighbors > len(y_tr):
                    m.n_neighbors = len(y_tr)
                score = A._fit_predict(name, m, Xs_tr, Xo_tr, y_tr, Xs_te, Xo_te)
                ev = A.evaluate(score, y[i_te], pos[i_te], base)
                rows.append({"gold": g, "filler": fill, "seed": s, "model": name,
                             "precision_at_K": ev["precision_at_K"],
                             "enrichment_at_K": ev["enrichment_at_K"],
                             "R2": ev["R2"], "spearman": ev["spearman"],
                             "seconds": time.perf_counter() - t_fit})
            print(f"  g={g:3d} filler={fill:9s} done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(RUNS / "R-MECH2_T135_per_seed.csv", index=False)

    summary = []
    for (g, fill), sub in df.groupby(["gold", "filler"], sort=True):
        e = sub.enrichment_at_K.to_numpy()
        summary.append({"gold": int(g), "filler": fill, "S": len(sub),
                        "mean_enrichment": float(e.mean()),
                        "sd_enrichment": float(e.std(ddof=1)),
                        "se_enrichment": float(e.std(ddof=1) / np.sqrt(len(e))),
                        "mean_precision_at_K": float(sub.precision_at_K.mean()),
                        "n_constant_score": int(sub.spearman.isna().sum()),
                        "model_counts": sub.model.map(A._family).value_counts().to_dict()})

    def mean_at(g, fill):
        sub = df[(df.gold == g) & (df.filler == fill)]
        return float(sub.enrichment_at_K.mean()) if len(sub) else None

    trend = {}
    for fill in FILLERS:
        xs, ys = [], []
        for g in GOLD_LEVELS:
            v = mean_at(g, fill if g != BUDGET else "-")
            if v is not None:
                xs.append(g); ys.append(v)
        trend[fill] = {"gold_levels": xs, "mean_enrichment": ys,
                       "spearman_vs_gold": float(spearmanr(xs, ys).statistic)}

    contrast = {}
    for g in GOLD_LEVELS:
        if g == BUDGET:
            continue
        a = df[(df.gold == g) & (df.filler == "SS_other")].sort_values("seed").enrichment_at_K.to_numpy()
        b = df[(df.gold == g) & (df.filler == "EP")].sort_values("seed").enrichment_at_K.to_numpy()
        if len(a) == len(b) == N_SEEDS:
            contrast[str(g)] = A.paired_t_interval(a - b)

    # arms.paired_t_interval is registered code and returns its verdict in Vietnamese;
    # "khong ket luan duoc" = "inconclusive" (the interval contains 0). Compared as a literal,
    # so it must not be translated here.
    n_cov0 = sum(1 for c in contrast.values() if c["outcome"] == "khong ket luan duoc")
    verdict = {
        "P1_trend_rises_with_gold": bool(all(t["spearman_vs_gold"] > 0 for t in trend.values())),
        "P1_spearman": {k: v["spearman_vs_gold"] for k, v in trend.items()},
        "P2_fillers_do_not_separate_at_majority": bool(n_cov0 > len(contrast) / 2),
        "P2_n_levels_covering_zero": n_cov0, "P2_n_levels": len(contrast),
        "note": "P3 made no prediction about levels; this cluster's base rate differs "
                "from the original test set's and the magnitudes are not comparable."}

    res = {
        "_run_id": "R-MECH2_T135", "_script": "pipeline/run_mechanism_replication.py",
        "_commit": commit, "_dirty_files_at_start": dirty,
        "_started": t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_finished": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_wall_clock_seconds": round(time.perf_counter() - wall, 1),
        "_label_version": s1["2_label_version"],
        "_target_triplet": TARGET_TRIPLET,
        "_target_was_intact_in_S1": True,
        "_cluster_rows_from": "results/registry/split_S5-LOTO-01.json, fold "
                              f"{fold['fold']} test_idx",
        "_test_split_rule": f"{int(TEST_FRACTION*100)}/{100-int(TEST_FRACTION*100)} with "
                            f"rng({SPLIT_SEED}), mirroring §P4",
        "_n_test": int(len(i_te)), "_n_positive_test": n_pos, "_base_rate_test": base,
        "_n_gold": int(len(i_gold)), "_n_SS_other": int(len(i_ss)), "_n_EP": int(len(i_ep)),
        "_K": A.K_TOPK, "_budget": BUDGET, "_seeds": N_SEEDS, "_seed_base": SEED_BASE,
        "_label_status": "REPLICATION of a post hoc experiment, on a cluster §P5 kept "
                         "intact, under a prediction committed before the run. Still not "
                         "part of the registered protocol.",
        "_prediction_registered_before_run": {
            "P1": "mean enrichment rises with g for both fillers (positive rank correlation)",
            "P2": "the two fillers do not separate at a majority of levels",
            "P3": "no prediction about the levels — base rates differ, magnitudes are "
                  "not comparable"},
        "verdict_against_prediction": verdict,
        "per_cell": summary,
        "trend_vs_gold": trend,
        "filler_contrast_paired_by_seed": contrast,
    }
    (RUNS / "R-MECH2_T135.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    print("\n--- replication on triplet " + "-".join(map(str, TARGET_TRIPLET)) + " ---")
    for s in summary:
        print(f"  g={s['gold']:3d} {s['filler']:9s} enrichment {s['mean_enrichment']:.4f} "
              f"(se {s['se_enrichment']:.4f})  constant {s['n_constant_score']:2d}/{s['S']}")
    print(f"  P1 trend rises: {verdict['P1_trend_rises_with_gold']} "
          f"{verdict['P1_spearman']}")
    print(f"  P2 fillers do not separate at a majority: "
          f"{verdict['P2_fillers_do_not_separate_at_majority']} "
          f"({n_cov0}/{len(contrast)} levels cover zero)")
    return 0


if __name__ == "__main__":
    with parallel_backend("sequential"):
        sys.exit(main())
