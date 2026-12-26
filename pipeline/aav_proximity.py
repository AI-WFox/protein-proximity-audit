#!/usr/bin/env python3
"""
pipeline/aav_proximity.py — unconfounded positive-matched proximity test on a
second independent protein landscape: FLIP AAV (28-site viral capsid library).

WHY THIS RUN EXISTS
-------------------
On RamR, the positive-matched control (R-MECHPOS_S1) isolated Hamming-1 proximity
from positive supply and showed that enrichment@96 tracks near-neighbor share
f_H1 (2x at 13.98%). On FLIP GB1 (R-GB1PROX), positive matching was structurally
infeasible because the far pool (d_H >= 2 from every test variant) held 0 of 971
positives in 100% of 50 independent draws, leaving GB1 confounded.

FLIP AAV (modal length 735 aa, 28 variable capsid sites, ~38,265 unique sequences)
is a completely unrelated protein and assay (packaging fitness). Pre-run
feasibility inspection showed that AAV's far pool retains >4% top-5% positives
(>1,200 variants), enabling the exact positive-matched causal control that GB1
could not execute.

DESIGN (mirrors R-GB1PROX and R-MECHPOS_S1)
-------------------------------------------
  landscape  union of FLIP published AAV split files (modal length 735 aa,
             unique sequences)
  positives  top 5% of landscape by fitness (y >= q95)
  test set   2,500 variants, frozen by SEED_TEST = 20261120, never trained on
  budget     100 labels, K = 96, 50 seeds
  g          number of budget labels drawn from the NEAR pool (d_H <= 1 to >=1
             test variant); remaining 100 - g drawn from the FAR pool (d_H >= 2
             to EVERY test variant), over g in {0, 2, 5, 10, 20, 40, 100}
  positives  POSITIVE-MATCHED: every budget draw holds exact N_POS = 5 positives
             (split proportionally round(5*g/100) near, remainder far), so
             positive supply is constant (5.0%) across every cell of g
  encoding   sparse one-hot over the 28 variable positions for Ridge/kNN,
             28-column integer ordinal for HistGB
  selection  arms.arm_A (5-fold GroupKFold CV grouped by binary mutation mask
             relative to the modal residue at each of the 28 sites)
  draw check 50 independent random test draws (N_TEST = 2,500) to verify
             far-pool positive availability is a landscape property, not a draw
             artifact (directly paralleling R-GB1DRAW)

READING RULE (FIXED BEFORE EXECUTION, ALL OUTCOMES REPORTED)
------------------------------------------------------------
Primary quantity: Spearman correlation of mean enrichment@96 against g, and
paired gain Delta = enrichment(g=100) - enrichment(g=0) with 95% bootstrap CI.

  G1 REPLICATES (UNCONFOUNDED):
     positive_matching_feasible == True AND Spearman >= +0.70 AND
     paired gain Delta 95% CI > 0.
     (Also reports whether the curve crosses 1x chance, matching R-GB1PROX's
     strict G1 criterion.)
  G2 PARTIAL:
     positive_matching_feasible == True AND (0.30 <= Spearman < 0.70 OR
     Delta 95% CI covers 0 while Spearman >= 0.30).
  G3 DOES NOT REPLICATE:
     positive_matching_feasible == True AND Spearman < 0.30.

Label status: EXPLORATORY, post hoc, second unconfounded protein landscape.
Does not alter any locked confirmatory test or registered number.

Outputs:
  results/runs/R-AAVPROX.json
  results/runs/R-AAVPROX_per_seed.csv
"""
from __future__ import annotations

import io
import json
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import arms as A  # noqa: E402  (pins OMP_NUM_THREADS=1 before sklearn)

RUNS = ROOT / "results" / "runs"
ZIP = ROOT / "results" / "benchmarks" / "aav_splits.zip"
OUT = RUNS / "R-AAVPROX.json"
OUT_CSV = RUNS / "R-AAVPROX_per_seed.csv"

TOP_FRAC = 0.05
N_TEST = 2500
BUDGET = 100
K = 96
N_SEEDS = 50
N_POS = 5
GOLDS = [0, 2, 5, 10, 20, 40, 100]
SEED_TEST = 20261120
SEED_BASE = 20261121
SEED_DRAWS = 20261122
N_DRAW_CHECKS = 50
N_BOOT = 2000


def git_state() -> tuple[str, list[str]]:
    try:
        head = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=20,
        ).stdout.strip()
        por = subprocess.run(
            ["git", "-C", str(ROOT), "status", "--porcelain"],
            capture_output=True, text=True, timeout=20,
        ).stdout
        dirty = [l[3:].strip().replace("\\", "/") for l in por.splitlines() if l.strip()]
        return head + ("-DIRTY" if dirty else ""), dirty
    except Exception:
        return "UNKNOWN", []


def load_aav_landscape() -> tuple[np.ndarray, np.ndarray, np.ndarray, int, list[int]]:
    """Load unique modal-length sequences from FLIP AAV split zip."""
    frames = []
    with zipfile.ZipFile(ZIP) as zf:
        for name in sorted(zf.namelist()):
            if name.endswith(".csv") and "DS_Store" not in name:
                with zf.open(name) as f:
                    frames.append(pd.read_csv(io.BytesIO(f.read()))[["sequence", "target"]])
    df_all = pd.concat(frames, ignore_index=True)
    lens = df_all["sequence"].str.len()
    modal_len = int(lens.mode().iloc[0])
    df = df_all[lens == modal_len].copy()
    # Average target across exact duplicates if any exist across split files
    df = df.groupby("sequence", sort=True, as_index=False)["target"].mean()
    seqs = df["sequence"].to_numpy()
    y = df["target"].to_numpy(dtype=np.float64)

    arr = np.frombuffer("".join(seqs).encode("ascii"), dtype=np.uint8).reshape(len(seqs), modal_len)
    var_cols = np.where((arr != arr[0]).any(axis=0))[0]
    X_bytes = arr[:, var_cols].copy()
    return y, X_bytes, seqs, modal_len, var_cols.tolist()


def build_h1_adjacency(X_bytes: np.ndarray, test_idx: np.ndarray, pool_idx: np.ndarray):
    """Exact Hamming-1 membership via masked hash buckets (O(N * L), exact)."""
    n_pos = X_bytes.shape[1]
    # Index test sequences by (masked_position, remaining_tuple)
    test_bytes = X_bytes[test_idx]
    buckets: dict[tuple[int, bytes], list[int]] = {}
    for ti_local, row in enumerate(test_bytes):
        b = row.tobytes()
        for pos in range(n_pos):
            key = (pos, b[:pos] + b[pos + 1:])
            buckets.setdefault(key, []).append(ti_local)

    test_exact = {row.tobytes(): ti_local for ti_local, row in enumerate(test_bytes)}

    near_mask = np.zeros(len(pool_idx), dtype=bool)
    # Map each test sequence (local index 0..N_TEST-1) to list of pool global indices at d_H <= 1
    test_neighbors: list[set[int]] = [set() for _ in range(len(test_idx))]

    for j, pi in enumerate(pool_idx):
        b = X_bytes[pi].tobytes()
        hit = False
        if b in test_exact:
            ti_local = test_exact[b]
            test_neighbors[ti_local].add(int(pi))
            hit = True
        for pos in range(n_pos):
            key = (pos, b[:pos] + b[pos + 1:])
            t_list = buckets.get(key)
            if t_list:
                hit = True
                for ti_local in t_list:
                    test_neighbors[ti_local].add(int(pi))
        near_mask[j] = hit

    test_nb_arr = [np.fromiter(s, dtype=np.int64) if s else np.empty(0, dtype=np.int64)
                   for s in test_neighbors]
    return near_mask, test_nb_arr


def draw_sensitivity(X_bytes: np.ndarray, y: np.ndarray, pos_q95: np.ndarray, pos_q80: np.ndarray) -> dict:
    """50 independent test draws to check far-pool positive stability."""
    n = len(y)
    n_pos = X_bytes.shape[1]
    rng = np.random.default_rng(SEED_DRAWS)
    far_n_list, far_pos95_pct, far_pos80_pct, empty95, empty80 = [], [], [], 0, 0
    for _ in range(N_DRAW_CHECKS):
        t_idx = rng.choice(n, N_TEST, replace=False)
        t_mask = np.zeros(n, dtype=bool)
        t_mask[t_idx] = True
        p_idx = np.nonzero(~t_mask)[0]
        # Fast exact masked lookup
        t_buckets = set()
        for row in X_bytes[t_idx]:
            b = row.tobytes()
            for p in range(n_pos):
                t_buckets.add((p, b[:p] + b[p + 1:]))
        near = np.zeros(len(p_idx), dtype=bool)
        for j, pi in enumerate(p_idx):
            b = X_bytes[pi].tobytes()
            for p in range(n_pos):
                if (p, b[:p] + b[p + 1:]) in t_buckets:
                    near[j] = True
                    break
        far = p_idx[~near]
        far_n_list.append(int(len(far)))
        p95 = float(100.0 * pos_q95[far].mean()) if len(far) else 0.0
        p80 = float(100.0 * pos_q80[far].mean()) if len(far) else 0.0
        far_pos95_pct.append(p95)
        far_pos80_pct.append(p80)
        if int(pos_q95[far].sum()) == 0:
            empty95 += 1
        if int(pos_q80[far].sum()) == 0:
            empty80 += 1
    return {
        "n_draws": N_DRAW_CHECKS,
        "far_n_min": int(min(far_n_list)),
        "far_n_max": int(max(far_n_list)),
        "far_pos_q95_pct_min": round(min(far_pos95_pct), 2),
        "far_pos_q95_pct_max": round(max(far_pos95_pct), 2),
        "far_pos_q95_pct_mean": round(float(np.mean(far_pos95_pct)), 2),
        "pct_empty_q95": round(100.0 * empty95 / N_DRAW_CHECKS, 1),
        "pct_empty_q80": round(100.0 * empty80 / N_DRAW_CHECKS, 1),
    }


def main() -> int:
    t0 = datetime.now(timezone.utc)
    wall = time.perf_counter()
    commit, dirty = git_state()
    RUNS.mkdir(parents=True, exist_ok=True)

    y, X_bytes, seqs, modal_len, var_cols = load_aav_landscape()
    n, n_var = X_bytes.shape
    thr = float(np.quantile(y, 1.0 - TOP_FRAC))
    pos = y >= thr
    pos_q80 = y >= float(np.quantile(y, 0.80))

    rng0 = np.random.default_rng(SEED_TEST)
    test_idx = np.sort(rng0.choice(n, N_TEST, replace=False))
    test_mask = np.zeros(n, dtype=bool)
    test_mask[test_idx] = True
    pool_idx = np.nonzero(~test_mask)[0]

    near_mask, test_nb = build_h1_adjacency(X_bytes, test_idx, pool_idx)
    near_pool = pool_idx[near_mask]
    far_pool = pool_idx[~near_mask]
    base_rate = float(pos[test_idx].mean())

    concentration = []
    for q in (0.95, 0.90, 0.80, 0.70, 0.60, 0.50, 0.25):
        th = float(np.quantile(y, q))
        pz = y >= th
        concentration.append({
            "quantile": q,
            "threshold": th,
            "near_pct": float(100.0 * pz[near_pool].mean()),
            "far_pct": float(100.0 * pz[far_pool].mean()),
            "far_n": int(pz[far_pool].sum()),
        })

    matched = all(len(arr) >= BUDGET and int(pos[arr].sum()) >= N_POS for arr in (near_pool, far_pool))
    assert matched, "AAV positive matching unexpectedly infeasible"

    # Encode 28 variable sites: sparse one-hot for Ridge/kNN, dense ordinal for HistGB
    uniq_bytes = sorted(set(X_bytes.ravel().tolist()))
    bmap = np.full(256, -1, dtype=np.int32)
    for j, bv in enumerate(uniq_bytes):
        bmap[bv] = j
    ordinal = bmap[X_bytes].astype(np.float64)
    n_aa = len(uniq_bytes)

    # Modal residue at each of the 28 sites -> CV group = bitmask of mutated sites
    modal_ord = np.array([int(np.bincount(ordinal[:, k].astype(int)).argmax()) for k in range(n_var)])
    mut_mask = (ordinal.astype(int) != modal_ord[None, :])
    # Hash boolean mutation pattern to integer group IDs
    pat_map: dict[bytes, int] = {}
    grp_all = np.empty(n, dtype=np.int64)
    for i in range(n):
        key = mut_mask[i].tobytes()
        gid = pat_map.get(key)
        if gid is None:
            gid = len(pat_map)
            pat_map[key] = gid
        grp_all[i] = gid

    # Sparse one-hot relative to modal residue (only non-modal entries stored)
    rows_sp, cols_sp = np.nonzero(mut_mask)
    vals_ord = ordinal[rows_sp, cols_sp].astype(np.int32)
    col_ids = cols_sp * n_aa + vals_ord
    Xs_all = csr_matrix((np.ones(len(rows_sp), dtype=np.float32), (rows_sp, col_ids)),
                        shape=(n, n_var * n_aa))

    Xs_te = Xs_all[test_idx]
    Xo_te = ordinal[test_idx]
    y_te, pos_te = y[test_idx], pos[test_idx]

    data_stub = {
        "Xs_pool": Xs_all,
        "Xo_pool": ordinal,
        "y_pool": y,
        "grp_pool": grp_all,
        "Xs_te": Xs_te,
        "Xo_te": Xo_te,
    }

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
                p_arr = arr[pos[arr]]
                q_arr = arr[~pos[arr]]
                n_p = min(n_p, n_take, len(p_arr))
                take.append(rng.choice(p_arr, n_p, replace=False))
                take.append(rng.choice(q_arr, n_take - n_p, replace=False))
            bidx = np.concatenate(take)
            assert len(bidx) == BUDGET and len(set(bidx.tolist())) == BUDGET
            bset = set(bidx.tolist())
            leak = sum(1 for nb in test_nb if len(nb) and any(int(x) in bset for x in nb))

            score, meta = A.arm_A(data_stub, bidx, rng)
            order = np.argsort(-score, kind="stable")[:K]
            prec = float(pos_te[order].mean())
            sp = float(spearmanr(y_te, score).statistic) if np.ptp(score) > 0 else float("nan")
            rows.append({
                "gold": g,
                "seed": seed,
                "model": meta.get("model_selected"),
                "n_positive_in_budget": int(pos[bidx].sum()),
                "precision_at_K": prec,
                "enrichment_at_K": prec / base_rate,
                "spearman": sp,
                "leak_pct": 100.0 * leak / N_TEST,
                "constant_score": bool(np.ptp(score) == 0),
            })
        print(f"  AAV g={g:3d} done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)

    cells = []
    for g in GOLDS:
        s = df[df.gold == g]
        cells.append({
            "gold": g,
            "mean_enrichment": float(s.enrichment_at_K.mean()),
            "sd_enrichment": float(s.enrichment_at_K.std(ddof=1)),
            "mean_precision": float(s.precision_at_K.mean()),
            "mean_spearman": float(s.spearman.mean()),
            "mean_leak_pct": float(s.leak_pct.mean()),
            "mean_positives_in_budget": float(s.n_positive_in_budget.mean()),
            "pct_constant": float(100.0 * s.constant_score.mean()),
        })

    xs = np.array([c["mean_leak_pct"] for c in cells])
    ys = np.array([c["mean_enrichment"] for c in cells])
    rho = float(spearmanr(GOLDS, ys).statistic)
    crosses = bool(ys.min() < 1.0 <= ys.max())

    def thr_at(x: np.ndarray, yv: np.ndarray, t: float) -> float | None:
        for i in range(len(x) - 1):
            if (yv[i] - t) * (yv[i + 1] - t) <= 0 and yv[i] != yv[i + 1]:
                return float(x[i] + (t - yv[i]) / (yv[i + 1] - yv[i]) * (x[i + 1] - x[i]))
        return None

    rngb = np.random.default_rng(SEED_BASE)
    wide_e = np.array([[df[(df.gold == g) & (df.seed == s)].enrichment_at_K.iloc[0]
                        for s in range(N_SEEDS)] for g in GOLDS])
    wide_l = np.array([[df[(df.gold == g) & (df.seed == s)].leak_pct.iloc[0]
                        for s in range(N_SEEDS)] for g in GOLDS])
    delta_seeds = wide_e[-1] - wide_e[0]
    delta_mean = float(delta_seeds.mean())
    br, bd, bt = [], [], {1.0: [], 2.0: [], 3.0: []}
    for _ in range(N_BOOT):
        j = rngb.integers(0, N_SEEDS, N_SEEDS)
        yb, xb = wide_e[:, j].mean(axis=1), wide_l[:, j].mean(axis=1)
        br.append(spearmanr(GOLDS, yb).statistic)
        bd.append(float((wide_e[-1, j] - wide_e[0, j]).mean()))
        for t in (1.0, 2.0, 3.0):
            v = thr_at(xb, yb, t)
            if v is not None:
                bt[t].append(v)

    delta_ci = [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))]
    if rho >= 0.70 and delta_ci[0] > 0:
        verdict = "G1 REPLICATES (UNCONFOUNDED POSITIVE-MATCHED)"
    elif rho >= 0.30:
        verdict = "G2 PARTIAL"
    else:
        verdict = "G3 DOES NOT REPLICATE"

    print("  running 50-draw far-pool sensitivity...", flush=True)
    draws_check = draw_sensitivity(X_bytes, y, pos, pos_q80)

    out = {
        "_run_id": "R-AAVPROX",
        "_script": "pipeline/aav_proximity.py",
        "_commit": commit,
        "_dirty_files_at_start": dirty,
        "_started": t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_finished": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_wall_clock_seconds": round(time.perf_counter() - wall, 1),
        "_source": "FLIP AAV published split files (results/benchmarks/aav_splits.zip), modal length 735 aa",
        "_landscape_n": int(n),
        "_modal_length": int(modal_len),
        "_n_variable_sites": int(n_var),
        "_n_test": N_TEST,
        "_K": K,
        "_budget": BUDGET,
        "_n_pos_per_budget": N_POS,
        "_seeds": N_SEEDS,
        "_seed_test": SEED_TEST,
        "_seed_base": SEED_BASE,
        "_positive_threshold": thr,
        "_base_rate_test": base_rate,
        "_label_status": "EXPLORATORY, post hoc, second unconfounded protein landscape (FLIP AAV). "
                         "Does not touch the locked confirmatory test.",
        "_reading_rule_fixed_before_run": {
            "G1": "positive_matching_feasible and Spearman >= +0.70 and paired gain (g=100 - g=0) 95% CI > 0",
            "G2": "positive_matching_feasible and Spearman >= +0.30 (otherwise)",
            "G3": "positive_matching_feasible and Spearman < +0.30",
        },
        "positive_matching_feasible": True,
        "pool_sizes": {"near": int(len(near_pool)), "far": int(len(far_pool))},
        "pool_positive_counts": {"near": int(pos[near_pool].sum()), "far": int(pos[far_pool].sum())},
        "pool_positive_rate": {
            "near": float(100.0 * pos[near_pool].mean()),
            "far": float(100.0 * pos[far_pool].mean()),
        },
        "far_pool_median_fitness": float(np.median(y[far_pool])),
        "near_pool_median_fitness": float(np.median(y[near_pool])),
        "positive_concentration": concentration,
        "draw_sensitivity_50": draws_check,
        "per_cell": cells,
        "spearman_vs_gold": rho,
        "spearman_ci": [float(np.percentile(br, 2.5)), float(np.percentile(br, 97.5))],
        "gain_g100_minus_g0": delta_mean,
        "gain_g100_minus_g0_ci": delta_ci,
        "crosses_chance": crosses,
        "pct_constant_overall": float(100.0 * df.constant_score.mean()),
        "thresholds": [
            {
                "level": t,
                "leak_pct": thr_at(xs, ys, t),
                "ci_lo": float(np.percentile(bt[t], 2.5)) if bt[t] else None,
                "ci_hi": float(np.percentile(bt[t], 97.5)) if bt[t] else None,
                "crossed_frac": len(bt[t]) / N_BOOT,
            }
            for t in (1.0, 2.0, 3.0)
        ],
        "verdict": verdict,
    }
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"AAV landscape {n} unique modal rows, {n_var} variable sites, test {N_TEST}, base rate {100*base_rate:.2f}%")
    print(f"  pools: near {len(near_pool)} ({out['pool_positive_rate']['near']:.2f}% pos), "
          f"far {len(far_pool)} ({out['pool_positive_rate']['far']:.2f}% pos)")
    for c in cells:
        print(f"  g={c['gold']:3d}  leak={c['mean_leak_pct']:5.2f}%  "
              f"enr={c['mean_enrichment']:.4f}x  sp={c['mean_spearman']:.4f}  "
              f"pos={c['mean_positives_in_budget']:.2f}  const={c['pct_constant']:.1f}%")
    print(f"  Spearman={rho:+.4f} [{out['spearman_ci'][0]:+.4f}, {out['spearman_ci'][1]:+.4f}]  "
          f"gain={delta_mean:+.4f}x [{delta_ci[0]:+.4f}, {delta_ci[1]:+.4f}]")
    for t in out["thresholds"]:
        if t["leak_pct"] is not None:
            print(f"  {t['level']:.0f}x at leak {t['leak_pct']:.2f}% [{t['ci_lo']:.2f}, {t['ci_hi']:.2f}]")
    print(f"  50-draw check: far empty q95={draws_check['pct_empty_q95']}%, "
          f"far pos q95={draws_check['far_pos_q95_pct_min']}..{draws_check['far_pos_q95_pct_max']}%")
    print(f"  VERDICT: {verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
