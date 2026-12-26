"""Design curve: what proximity buys, and whether one curve describes both routes to it.

Two independent ways of making a budget sit closer to the variants being ranked:
vary the budget's composition at fixed size (the positive-matched sweep, R-MECHPOS_S1),
or vary its size at fixed composition (arm A across budgets 20/100/500). If the same
relation between near-neighbour share and enrichment describes both, the share is the
quantity that matters and the paper can state a design rule in those terms.

READING RULE, fixed before execution:
  Curve: the seven positive-matched cells, each a mean over 50 seeds, read as
  (mean leak%, mean enrichment). Thresholds are the leak% where linear interpolation
  between adjacent cells first crosses 1x and 2x; a bootstrap resample that never
  crosses contributes no threshold and is counted separately.
  Placement: each arm A budget point is compared with the curve interpolated at that
  point's own leak%.
    C1 - all three placement intervals cover zero: one relation describes both routes.
    C2 - any interval excludes zero: the routes differ and the curve is specific to
         how proximity was created.
  Both outcomes are reported.

Limit: seven cells on one landscape, and the two routes are resampled independently
because they were drawn from different seed streams.
"""
import csv, json, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
N_BOOT = 2000
SEED_BASE = 20261115
TARGETS = (1.0, 2.0)


def git_state():
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True).stdout.strip()
        dirty = [l[3:] for l in subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                 capture_output=True, text=True).stdout.splitlines() if l.strip()]
        return head + ("-DIRTY" if dirty else ""), dirty
    except Exception:
        return "UNKNOWN", []


def cell_table(rows, key):
    out = {}
    for r in rows:
        out.setdefault(float(r[key]), []).append(r)
    return out


def interp_threshold(x, y, t):
    """First crossing of level t by the piecewise-linear curve through (x, y)."""
    for i in range(len(x) - 1):
        if (y[i] - t) * (y[i + 1] - t) <= 0 and y[i] != y[i + 1]:
            f = (t - y[i]) / (y[i + 1] - y[i])
            return x[i] + f * (x[i + 1] - x[i])
    return None


def interp_at(x, y, x0):
    return float(np.interp(x0, x, y))


def main():
    t0 = datetime.now(timezone.utc)
    wall = time.perf_counter()
    commit, dirty = git_state()
    pos = list(csv.DictReader((RUNS / "R-MECHPOS_S1_per_seed.csv").read_text(encoding="utf-8").splitlines()))
    by_gold = cell_table(pos, "gold")
    golds = sorted(by_gold)
    seeds = sorted({int(r["seed"]) for r in pos})
    S = len(seeds)
    enr = np.array([[float(r["enrichment_at_K"]) for r in sorted(by_gold[g], key=lambda q: int(q["seed"]))] for g in golds])
    leak = np.array([[float(r["leak_pct"]) for r in sorted(by_gold[g], key=lambda q: int(q["seed"]))] for g in golds])

    bcd = list(csv.DictReader((RUNS / "R-A_S1_per_seed.csv").read_text(encoding="utf-8").splitlines()))
    budgets = (20, 100, 500)
    armA = {b: np.array([float(r["enrichment_at_K"]) for r in bcd if int(r["budget"]) == b])
            for b in budgets}
    for b in budgets:
        if armA[b].size == 0 or not np.isfinite(armA[b]).all():
            raise SystemExit(f"arm A budget {b}: {armA[b].size} usable rows - refusing to read a verdict")
    lg = json.loads((RUNS / "R-LEAKG_S1.json").read_text(encoding="utf-8"))
    armA_leak = {int(r["budget"]): float(r["mean_leak_pct"]) for r in lg["arm_A_budget_draws"]}

    x0 = leak.mean(axis=1)
    y0 = enr.mean(axis=1)
    thr0 = {t: interp_threshold(x0, y0, t) for t in TARGETS}
    place0 = {b: float(armA[b].mean() - interp_at(x0, y0, armA_leak[b])) for b in budgets}

    rng = np.random.default_rng(SEED_BASE)
    bt = {t: [] for t in TARGETS}
    bp = {b: [] for b in budgets}
    # Track how many bootstrap resamples are non-monotone across the seven cells
    # to audit any linear-interpolation bias on the inverted threshold.
    n_nonmono = 0
    for _ in range(N_BOOT):
        idx = rng.integers(0, S, S)
        xb, yb = leak[:, idx].mean(axis=1), enr[:, idx].mean(axis=1)
        if np.any(np.diff(yb) < 0):
            n_nonmono += 1
        for t in TARGETS:
            v = interp_threshold(xb, yb, t)
            if v is not None:
                bt[t].append(v)
        for b in budgets:
            jdx = rng.integers(0, len(armA[b]), len(armA[b]))
            bp[b].append(armA[b][jdx].mean() - interp_at(xb, yb, armA_leak[b]))

    out = {
        "_run_id": "R-CURVE_S1", "_script": "pipeline/design_curve.py",
        "_commit": commit, "_dirty_files_at_start": dirty,
        "_started": t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_finished": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_wall_clock_seconds": round(time.perf_counter() - wall, 1),
        "_inputs": ["R-MECHPOS_S1_per_seed.csv", "R-A_S1_per_seed.csv", "R-LEAKG_S1.json"],
        "_label_status": "EXPLORATORY, post hoc. Inverts the positive-matched sweep into a "
                         "planning threshold and tests whether one relation covers both routes "
                         "to proximity. Does not touch the locked confirmatory test.",
        "_reading_rule_fixed_before_run": "C1 if all three placement intervals cover zero; "
                                          "C2 if any excludes zero. Both reported.",
        "_what_this_cannot_do": "Seven composition levels on one protein and one ligand pair. "
                                "The two routes come from different seed streams and are "
                                "resampled independently, so the placement intervals are not "
                                "paired. No model is fitted here.",
        "id": "R-CURVE_S1",
        "n_boot": N_BOOT,
        "seed_base": SEED_BASE,
        "n_seeds": S,
        "curve": [{"gold": int(g), "leak_pct": float(x0[i]), "enrichment": float(y0[i])}
                  for i, g in enumerate(golds)],
        "n_nonmonotone_resamples": None,
        "thresholds": [],
        "placement": [],
    }
    for t in TARGETS:
        v = bt[t]
        out["thresholds"].append({
            "level": t,
            "leak_pct": thr0[t],
            "ci_lo": float(np.percentile(v, 2.5)) if v else None,
            "ci_hi": float(np.percentile(v, 97.5)) if v else None,
            "crossed_frac": len(v) / N_BOOT,
        })
    verdict_c2 = False
    for b in budgets:
        v = np.array(bp[b])
        lo, hi = float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
        if lo > 0 or hi < 0:
            verdict_c2 = True
        out["placement"].append({
            "budget": b, "leak_pct": armA_leak[b], "arm_A_enrichment": float(armA[b].mean()),
            "curve_enrichment": interp_at(x0, y0, armA_leak[b]),
            "diff": place0[b], "ci_lo": lo, "ci_hi": hi,
        })
    out["n_nonmonotone_resamples"] = int(n_nonmono)
    out["pct_nonmonotone_resamples"] = round(100.0 * n_nonmono / N_BOOT, 2)
    out["verdict"] = "C2" if verdict_c2 else "C1"
    (RUNS / "R-CURVE_S1.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    for c in out["curve"]:
        print(f"  g={c['gold']:3d}  leak {c['leak_pct']:6.2f}%  enrichment {c['enrichment']:.4f}x")
    for t in out["thresholds"]:
        if t["ci_lo"] is None:
            print(f"  {t['level']:.0f}x : never crossed")
        else:
            print(f"  {t['level']:.0f}x needs leak >= {t['leak_pct']:.2f}% "
                  f"[{t['ci_lo']:.2f}; {t['ci_hi']:.2f}]  crossed in {t['crossed_frac']*100:.1f}% of resamples")
    for p in out["placement"]:
        print(f"  arm A budget {p['budget']:4d}: leak {p['leak_pct']:5.2f}%  observed {p['arm_A_enrichment']:.4f}x "
              f"vs curve {p['curve_enrichment']:.4f}x  diff {p['diff']:+.4f} [{p['ci_lo']:+.4f}; {p['ci_hi']:+.4f}]")
    print(f"  non-monotone resamples: {n_nonmono}/{N_BOOT}")
    print("  " + ("C2 THE ROUTES DIFFER - the curve is specific to how proximity was created."
                  if verdict_c2 else
                  "C1 ONE RELATION DESCRIBES BOTH ROUTES - near-neighbour share is the quantity that matters."))
    return 0


if __name__ == "__main__":
    sys.exit(main())
