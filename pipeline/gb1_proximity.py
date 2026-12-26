"""Does the proximity curve exist on a second protein? FLIP's GB1 four-site landscape.

The RamR result is one protein, one ligand pair, one assay. The objection that
survives every control in this paper is that the curve is a property of that
landscape. GB1 is the cleanest available second case: a four-site combinatorial
library on an unrelated protein, with a fitness label rather than a selectivity
margin, distributed as part of a published benchmark.

There is no transfer question here - GB1 is one library, not three. What carries
over is the proximity question: at a fixed label budget, does ranking depend on how
many of those labels sit one substitution from the variants being ranked?

DESIGN, mirroring R-MECHPOS_S1:
  landscape  the union of FLIP's published gb1 split files (sequences and targets)
  positives  top 5% of the landscape by fitness
  test set   2500 variants, frozen by SEED_TEST, never trained on
  budget     100 labels, K = 96, 50 seeds
  g          how many of the 100 labels come from the NEAR pool - pool variants
             within Hamming 1 of at least one test variant. The rest come from the
             FAR pool, which is at Hamming 2 or more from every test variant.
  positives  every budget was to hold exactly N_POS positives, split between near
             and far in proportion to g, so positive supply could not drive the
             curve. ON THIS LANDSCAPE THAT IS IMPOSSIBLE - see the deviation below.
  encoding   one-hot of the four variable sites for Ridge and kNN, ordinal for HistGB
  selection  arms.select_model_by_cv - the same arm A procedure. CV groups are keyed
             on which of the four sites differ from the landscape's MODAL residue
             (WWGG), which is not GB1's wild type (VDGV): a true wild-type variant
             is therefore coded as differing at three of four sites. The grouping
             only decides how the budget is folded for model selection, never the
             test labels or the metric, but it is a choice and it is declared here
             and in the artifact rather than left implicit.

The leak rule is the manuscript's §P11 rule unchanged: a test variant is leaked if
any training variant lies within Hamming 1 of it over the full sequence. Only the
four sites vary, so that is the same as Hamming 1 over the four sites.

READING RULE, fixed before execution, on the Spearman of mean enrichment against g:
  G1 REPLICATES        rho >= +0.70 and the curve crosses 1x somewhere
  G2 PARTIAL           rho >= +0.30 but below 0.70, or it never crosses 1x
  G3 DOES NOT REPLICATE rho < +0.30
All three are reported.

DEVIATION, recorded after the first execution failed its own feasibility check.
The run above aborted on an assertion written before it: the far pool holds 971
variants and NOT ONE of them is a positive. The concentration is not marginal -
no far variant reaches even the 60th percentile of fitness, their median fitness
is 0.0025 against 1.0 for near variants, and 25.1% of them are exactly dead. On
this landscape, sitting two substitutions from every test variant and being
non-functional are nearly the same condition, because the published variant set
was assembled from sequencing counts and isolated variants are the ones that did
not grow.

So the matched design cannot be run here, and that infeasibility is the primary
GB1 result. What follows it is the UNMATCHED sweep: budgets drawn by g alone, with
realised positives reported per cell as an acknowledged confound. Its reading rule
is deliberately not the one above, because a rising curve here would not isolate
proximity from label supply:
  H1 CURVE PRESENT BUT CONFOUNDED  rho >= +0.70 - the shape appears, and on this
     landscape it cannot be separated from positive supply, so it is NOT counted
     as a replication of the mechanism
  H2 NO CURVE                      rho < +0.70 - no dependence on proximity even
     with the confound pushing in its favour The near-neighbour shares at which this landscape reaches
1x and 2x are reported alongside RamR's for comparison; they are not expected to
match, and the claim under test is the shape, not the numbers.

Limits: one benchmark distribution of one landscape, a fitness label rather than a
selectivity one, and a far pool of under a thousand variants that by construction
sits in sparsely measured regions of sequence space. The pool positive rates are
reported so that a reader can see whether that sparsity carries a label gradient.
"""
import csv, io, json, subprocess, sys, time, zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import arms as A  # noqa: E402

RUNS = ROOT / "results" / "runs"
ZIP = ROOT / "results" / "benchmarks" / "gb1_splits.zip"
OUT = RUNS / "R-GB1PROX.json"
OUT_CSV = RUNS / "R-GB1PROX_per_seed.csv"

VAR_POS = [38, 39, 40, 53]
TOP_FRAC = 0.05
N_TEST = 2500
BUDGET = 100
K = 96
N_SEEDS = 50
N_POS = 5
GOLDS = [0, 2, 5, 10, 20, 40, 100]
SEED_TEST = 20261115
SEED_BASE = 20261116
N_BOOT = 2000


def git_state():
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True).stdout.strip()
        dirty = [l[3:] for l in subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                 capture_output=True, text=True).stdout.splitlines() if l.strip()]
        return head + ("-DIRTY" if dirty else ""), dirty
    except Exception:
        return "UNKNOWN", []


def load_landscape():
    z = zipfile.ZipFile(ZIP)
    frames = []
    for n in z.namelist():
        if n.endswith(".csv") and "DS_Store" not in n:
            with z.open(n) as f:
                frames.append(pd.read_csv(io.BytesIO(f.read()))[["sequence", "target"]])
    df = pd.concat(frames).drop_duplicates(subset="sequence").reset_index(drop=True)
    codes = np.array([[s[i] for i in VAR_POS] for s in df["sequence"].values])
    return df["target"].values.astype(float), codes, df["sequence"].values


def main() -> int:
    t0 = datetime.now(timezone.utc)
    wall = time.perf_counter()
    commit, dirty = git_state()

    y, codes, seqs = load_landscape()
    n = len(y)
    thr = float(np.quantile(y, 1.0 - TOP_FRAC))
    pos = y >= thr
    aas = sorted({c for row in codes for c in row})
    tup = [tuple(r) for r in codes]
    index = {t: i for i, t in enumerate(tup)}

    rng0 = np.random.default_rng(SEED_TEST)
    test_idx = np.sort(rng0.choice(n, N_TEST, replace=False))
    test_set = set(test_idx.tolist())
    test_tups = {tup[i] for i in test_idx}

    pool_idx = np.array([i for i in range(n) if i not in test_set])

    def neighbours(t):
        for k in range(4):
            for a in aas:
                if a != t[k]:
                    yield t[:k] + (a,) + t[k + 1:]

    near_mask = np.array([any(nb in test_tups for nb in neighbours(tup[i])) for i in pool_idx])
    near_pool, far_pool = pool_idx[near_mask], pool_idx[~near_mask]

    # which pool variants sit next to which test variants, for the leak count
    test_nb = {}
    pool_pos_in = {int(i): j for j, i in enumerate(pool_idx)}
    for ti in test_idx:
        nb = [index[x] for x in neighbours(tup[ti]) if x in index]
        test_nb[int(ti)] = np.array([x for x in nb if x in pool_pos_in], dtype=np.int64)

    base_rate = float(pos[test_idx].mean())
    concentration = []
    for q in (0.95, 0.90, 0.80, 0.70, 0.60, 0.50, 0.25):
        th = float(np.quantile(y, q))
        pz = y >= th
        concentration.append({"quantile": q, "threshold": th,
                              "near_pct": float(100 * pz[near_pool].mean()),
                              "far_pct": float(100 * pz[far_pool].mean()),
                              "far_n": int(pz[far_pool].sum())})
    matched = all(len(arr) >= BUDGET and pos[arr].sum() >= N_POS
                  for arr in (near_pool, far_pool))
    if not matched:
        print(f"  positive matching INFEASIBLE: far pool {len(far_pool)} rows, "
              f"{int(pos[far_pool].sum())} positives - running the unmatched sweep")

    # groups: which of the four sites are mutated relative to the landscape's modal residue
    modal = tuple(pd.Series(codes[:, k]).mode()[0] for k in range(4))
    grp_all = np.array([sum((1 << k) for k in range(4) if tup[i][k] != modal[k]) for i in range(n)])

    onehot = np.zeros((n, 4 * len(aas)), dtype=np.float32)
    aidx = {a: j for j, a in enumerate(aas)}
    for i in range(n):
        for k in range(4):
            onehot[i, k * len(aas) + aidx[tup[i][k]]] = 1.0
    ordinal = np.array([[aidx[tup[i][k]] for k in range(4)] for i in range(n)], dtype=np.float64)

    Xs_te, Xo_te = onehot[test_idx], ordinal[test_idx]
    y_te, pos_te = y[test_idx], pos[test_idx]

    rows = []
    for g in GOLDS:
        n_near_pos = int(round(N_POS * g / BUDGET))
        n_far_pos = N_POS - n_near_pos
        for seed in range(N_SEEDS):
            rng = np.random.default_rng(SEED_BASE + 1000 * g + seed)
            take = []
            for arr, n_take, n_p in ((near_pool, g, n_near_pos),
                                     (far_pool, BUDGET - g, n_far_pos)):
                if n_take == 0:
                    continue
                if matched:
                    p_arr, q_arr = arr[pos[arr]], arr[~pos[arr]]
                    n_p = min(n_p, n_take, len(p_arr))
                    take.append(rng.choice(p_arr, n_p, replace=False))
                    take.append(rng.choice(q_arr, n_take - n_p, replace=False))
                else:
                    take.append(rng.choice(arr, n_take, replace=False))
            bidx = np.concatenate(take)
            assert len(bidx) == BUDGET and len(set(bidx.tolist())) == BUDGET
            bset = set(bidx.tolist())
            leak = sum(1 for ti in test_idx if any(int(x) in bset for x in test_nb[int(ti)]))

            score, meta = A.arm_A({"Xs_pool": onehot, "Xo_pool": ordinal, "y_pool": y,
                                   "grp_pool": grp_all, "Xs_te": Xs_te, "Xo_te": Xo_te},
                                  bidx, rng)
            order = np.argsort(-score, kind="stable")[:K]
            prec = float(pos_te[order].mean())
            rows.append({"gold": g, "seed": seed, "model": meta.get("model_selected"),
                         "n_positive_in_budget": int(pos[bidx].sum()),
                         "precision_at_K": prec,
                         "enrichment_at_K": prec / base_rate,
                         "spearman": float(spearmanr(y_te, score).statistic)
                         if np.ptp(score) > 0 else float("nan"),
                         "leak_pct": 100.0 * leak / N_TEST,
                         "constant_score": bool(np.ptp(score) == 0)})
        print(f"  g={g:3d} done")

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    cells = []
    for g in GOLDS:
        s = df[df.gold == g]
        cells.append({"gold": g, "mean_enrichment": float(s.enrichment_at_K.mean()),
                      "mean_leak_pct": float(s.leak_pct.mean()),
                      "mean_positives_in_budget": float(s.n_positive_in_budget.mean()),
                      "pct_constant": float(100.0 * s.constant_score.mean())})
    xs = np.array([c["mean_leak_pct"] for c in cells])
    ys = np.array([c["mean_enrichment"] for c in cells])
    rho = float(spearmanr(GOLDS, ys).statistic)
    crosses = bool(ys.min() < 1.0 <= ys.max())

    def thr_at(x, yv, t):
        for i in range(len(x) - 1):
            if (yv[i] - t) * (yv[i + 1] - t) <= 0 and yv[i] != yv[i + 1]:
                return float(x[i] + (t - yv[i]) / (yv[i + 1] - yv[i]) * (x[i + 1] - x[i]))
        return None

    rngb = np.random.default_rng(SEED_BASE)
    wide_e = np.array([[df[(df.gold == g) & (df.seed == s)].enrichment_at_K.iloc[0]
                        for s in range(N_SEEDS)] for g in GOLDS])
    wide_l = np.array([[df[(df.gold == g) & (df.seed == s)].leak_pct.iloc[0]
                        for s in range(N_SEEDS)] for g in GOLDS])
    br, bt = [], {1.0: [], 2.0: []}
    for _ in range(N_BOOT):
        j = rngb.integers(0, N_SEEDS, N_SEEDS)
        yb, xb = wide_e[:, j].mean(axis=1), wide_l[:, j].mean(axis=1)
        br.append(spearmanr(GOLDS, yb).statistic)
        for t in (1.0, 2.0):
            v = thr_at(xb, yb, t)
            if v is not None:
                bt[t].append(v)
    if matched:
        verdict = ("G1 THE SHAPE REPLICATES" if (rho >= 0.70 and crosses) else
                   "G3 DOES NOT REPLICATE" if rho < 0.30 else "G2 PARTIAL")
    else:
        verdict = ("H1 CURVE PRESENT BUT CONFOUNDED - proximity and positive supply "
                   "cannot be separated on this landscape, so this is not a replication "
                   "of the mechanism" if rho >= 0.70 else
                   "H2 NO CURVE even with the confound pushing in its favour")

    out = {
        "_run_id": "R-GB1PROX", "_script": "pipeline/gb1_proximity.py",
        "_commit": commit, "_dirty_files_at_start": dirty,
        "_started": t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_finished": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_wall_clock_seconds": round(time.perf_counter() - wall, 1),
        "_source": "FLIP gb1 published split files (results/benchmarks/gb1_splits.zip)",
        "_landscape_n": int(n), "_n_test": N_TEST, "_K": K, "_budget": BUDGET,
        "_seeds": N_SEEDS, "_seed_test": SEED_TEST, "_seed_base": SEED_BASE,
        "_positive_threshold": thr, "_base_rate_test": base_rate,
        "_label_status": "EXPLORATORY, post hoc, second landscape. Does not touch the "
                         "locked confirmatory test and is not a transfer experiment.",
        "_reading_rule_fixed_before_run": {
            "applied": ("H-family" if not matched else "G-family"),
            "G_family": ("Written before the first execution, for the POSITIVE-MATCHED design: "
                         "G1 rho>=0.70 and the curve crosses 1x; G2 rho>=0.30 otherwise; "
                         "G3 rho<0.30. NOT APPLIED when positive matching is infeasible - "
                         "on this landscape the first execution aborted on its own feasibility "
                         "assertion, so the design it governs was never run."),
            "H_family": ("Written after that abort and before the unmatched re-run, and "
                         "deliberately weaker because a rising curve here cannot separate "
                         "proximity from label supply: H1 rho>=0.70, curve present but "
                         "confounded, NOT counted as a replication of the mechanism; "
                         "H2 rho<0.70, no curve."),
            "disclosure": ("The applied rule was fixed after the feasibility result was known. "
                           "That is a deviation and is declared as one in the manuscript; the "
                           "abort itself was on an assertion written before any data was seen."),
            "G_family_outcome_if_applied": "G2 (rho = 1.0 but crosses_chance = false)",
        },
        "_what_this_cannot_do": "One benchmark distribution of one landscape, a fitness "
                                "label rather than a selectivity one, and a far pool that "
                                "sits in sparsely measured sequence space by construction. "
                                "The test set is a SINGLE draw and the near/far pools are "
                                "defined by it; no sensitivity analysis over draws was run, "
                                "so the empty far pool is a property of this draw plus the "
                                "landscape's sampling, not a quantity with an interval. "
                                "CV groups are keyed on the landscape's MODAL residue at the "
                                "four sites (WWGG), not on GB1's wild type (VDGV); that "
                                "affects model selection only, never the test labels.",
        "positive_matching_feasible": bool(matched),
        "positive_concentration": concentration,
        "far_pool_median_fitness": float(np.median(y[far_pool])),
        "near_pool_median_fitness": float(np.median(y[near_pool])),
        "far_pool_dead_pct": float(100 * (y[far_pool] == 0).mean()),
        "near_pool_dead_pct": float(100 * (y[near_pool] == 0).mean()),
        "pool_sizes": {"near": int(len(near_pool)), "far": int(len(far_pool))},
        "pool_positive_rate": {"near": float(100 * pos[near_pool].mean()),
                               "far": float(100 * pos[far_pool].mean())},
        "per_cell": cells,
        "spearman_vs_gold": rho,
        "spearman_ci": [float(np.percentile(br, 2.5)), float(np.percentile(br, 97.5))],
        "crosses_chance": crosses,
        "thresholds": [{"level": t, "leak_pct": thr_at(xs, ys, t),
                        "ci_lo": float(np.percentile(bt[t], 2.5)) if bt[t] else None,
                        "ci_hi": float(np.percentile(bt[t], 97.5)) if bt[t] else None,
                        "crossed_frac": len(bt[t]) / N_BOOT} for t in (1.0, 2.0)],
        "verdict": verdict,
    }
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"  landscape {n} variants, test {N_TEST}, base rate {100*base_rate:.2f}%")
    print(f"  pools: near {len(near_pool)} ({100*pos[near_pool].mean():.2f}% positive), "
          f"far {len(far_pool)} ({100*pos[far_pool].mean():.2f}% positive)")
    for c in cells:
        print(f"  g={c['gold']:3d}  leak {c['mean_leak_pct']:6.2f}%  "
              f"enrichment {c['mean_enrichment']:.4f}x  "
              f"positives {c['mean_positives_in_budget']:.2f}  "
              f"constant {c['pct_constant']:.0f}%")
    print(f"  Spearman vs g = {rho:+.4f} [{out['spearman_ci'][0]:+.4f}; {out['spearman_ci'][1]:+.4f}]")
    for t in out["thresholds"]:
        print(f"  {t['level']:.0f}x at leak {t['leak_pct']}" if t["leak_pct"] is None else
              f"  {t['level']:.0f}x at leak {t['leak_pct']:.2f}% "
              f"[{t['ci_lo']:.2f}; {t['ci_hi']:.2f}] in {100*t['crossed_frac']:.0f}% of resamples")
    print("  " + verdict)
    return 0


if __name__ == "__main__":
    sys.exit(main())
