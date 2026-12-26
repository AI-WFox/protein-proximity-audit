#!/usr/bin/env python3
"""
pipeline/run_mechanism_posmatched.py — R-MECHPOS_S1

WHY THIS EXISTS. R-MECHMATCH_S1 holds Hamming-1 proximity at 0% and finds
enrichment 0.8834x to 1.1614x, against 0.7852x to 3.9015x for the original
sweep. However, R-MECHMATCH_S1's positive rate is lower by construction, so
expected positives per 100-label budget differ between the two sweeps:

    original sweep        2.276  ->  2.859
    proximity-free sweep  0.391  ->  0.968

To separate single-step proximity from positive-label supply, this control
equalizes the expected-positive gradient across both sweeps.

WHAT THIS RUN DOES. It re-runs the original design -- gold rows from the test
set's own position clusters, filler from the same library's other clusters, so
proximity is present and rises with g -- with the positive rates of both pools
subsampled down to the proximity-free sweep's rates. The two experiments then
carry the SAME expected-positive gradient and differ in proximity alone.

Subsampling keeps every negative and draws the positives afresh per seed, so the
choice of which positives survive is inside the between-seed variance rather than
fixed by one lucky draw.

READING RULE, FIXED HERE BEFORE THE RUN. The primary quantity is

    delta = mean enrichment@96 at g=100 here
          - mean enrichment@96 at g=100 in R-MECHMATCH_S1   (1.1614)

with a 95% Welch interval over the two sets of 50 seed-level values.

  E1 PROXIMITY ADDS      interval entirely above 0 -> at an equal positive
                         gradient, the proximity-bearing design ranks better than
                         the proximity-free one. The paper may say proximity
                         contributes what position overlap alone does not.
  E2 NOTHING TO ATTRIBUTE interval covers 0 -> once positives are equalized the
                         two designs are indistinguishable, so neither proximity
                         nor overlap is established as the driver.
  E3 DOES NOT RESOLVE    more than half the fits emit a constant score, or the
                         sweep sits at or below 1x throughout -> the cell carries
                         no ranking information and decides nothing.

WHAT THIS RUN CANNOT DO, written before the numbers exist:
  * Subsampling positives removes information from the budget. Absolute levels
    here are lower than the original sweep BY CONSTRUCTION and are not comparable
    with it -- the only legitimate comparison is against R-MECHMATCH_S1, which
    now shares the gradient.
  * After subsampling the gold pool holds about 14 positives, so at high g the
    budget is drawn from a small positive set and between-seed variance will be
    wide. A wide interval covering zero is a weak E2, not a strong one, and the
    interval is reported rather than binned away.
  * Exploratory and post hoc, like the two experiments it adjudicates. It does
    not touch the locked confirmatory test.
"""
from __future__ import annotations
import json, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import arms as A  # noqa: E402  (pins OMP_NUM_THREADS at import; must precede sklearn)

from scipy.sparse import csr_matrix, vstack as spv  # noqa: E402
from scipy.stats import spearmanr, t as student_t   # noqa: E402

RUNS = ROOT / "results" / "runs"
SPLIT_S1 = "S1-J70-01"
SPLIT_S0 = "S0-TRIP-01"
BUDGET = 100
GOLD_LEVELS = [0, 2, 5, 10, 20, 40, 100]
N_SEEDS = 50
SEED_BASE = 20261114
HAMMING = 1
REF = RUNS / "R-MECHMATCH_S1.json"
OUT = RUNS / "R-MECHPOS_S1.json"


def git_state():
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True).stdout.strip()
        dirty = [l[3:] for l in subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                 capture_output=True, text=True).stdout.splitlines() if l.strip()]
        return head + ("-DIRTY" if dirty else ""), dirty
    except Exception:
        return "UNKNOWN", []


def n_positives_for_rate(n_neg: int, rate: float) -> int:
    """How many positives to keep so that k/(n_neg+k) is closest to `rate`."""
    k = rate * n_neg / (1.0 - rate)
    lo, hi = int(np.floor(k)), int(np.ceil(k))
    f = lambda m: abs(m / (n_neg + m) - rate)
    return lo if f(lo) <= f(hi) else hi


def main() -> int:
    t0 = datetime.now(timezone.utc)
    wall = time.perf_counter()
    commit, dirty = git_state()

    ref = json.loads(REF.read_text(encoding="utf-8"))
    rate_gold = ref["_pools"]["EP_overlap_far"]["positive_rate_pct"] / 100.0
    rate_fill = ref["_pools"]["EP_nonoverlap"]["positive_rate_pct"] / 100.0
    ref_endpoint = [c for c in ref["per_cell"] if c["gold"] == BUDGET][0]
    ref_seeds = pd.read_csv(str(REF).replace(".json", "_per_seed.csv"))
    ref_vals = ref_seeds[ref_seeds.gold == BUDGET].enrichment_at_K.to_numpy()

    s1 = A.load_split(SPLIT_S1)
    s0 = A.load_split(SPLIT_S0)
    lab = A.load_labels()
    wt = A.wild_type_seq()
    seqs = lab.seq.to_numpy()
    y = lab["margin"].to_numpy()
    pos = lab["positive"].to_numpy()

    i_te = np.asarray(s1["_test_idx"], np.int64)
    pool1 = np.asarray(s1["_budget_pool_idx"], np.int64)
    pool0 = np.asarray(s0["_budget_pool_idx"], np.int64)
    held = list(s1["_held_back_variants"])
    i_gold = pool1[:len(held)]
    assert list(np.asarray(s1["_budget_pool_variants"], dtype=object)[:len(held)]) == held
    i_ss = np.setdiff1d(pool0, i_gold)
    base = float(pos[i_te].mean())

    def ordmat(idx):
        _, Xo, _ = A.encode(list(seqs[idx]), wt)
        return Xo[:, :194].astype(np.uint8)

    Te = ordmat(i_te)
    cand = np.concatenate([i_gold, i_ss])
    Cand = ordmat(cand)
    rows, colsn = [], []
    for s in range(0, len(Cand), 256):
        blk = Cand[s:s + 256]
        for t in range(0, len(Te), 2048):
            dm = (blk[:, None, :] != Te[None, t:t + 2048, :]).sum(2)
            r, c = np.nonzero(dm <= HAMMING)
            if len(r):
                rows.append(r + s); colsn.append(c + t)
    nbr = (csr_matrix((np.ones(len(np.concatenate(rows)), bool),
                       (np.concatenate(rows), np.concatenate(colsn))),
                      shape=(len(Cand), len(Te)))
           if rows else csr_matrix((len(Cand), len(Te)), dtype=bool))
    off_gold, off_fill = 0, len(i_gold)

    g_pos = np.flatnonzero(pos[i_gold]); g_neg = np.flatnonzero(~pos[i_gold])
    f_pos = np.flatnonzero(pos[i_ss]);   f_neg = np.flatnonzero(~pos[i_ss])
    k_gold = n_positives_for_rate(len(g_neg), rate_gold)
    k_fill = n_positives_for_rate(len(f_neg), rate_fill)
    print(f"gold  {len(i_gold)} rows, {len(g_pos)} positive ({100*len(g_pos)/len(i_gold):.4f}%) "
          f"-> keep {k_gold} ({100*k_gold/(len(g_neg)+k_gold):.4f}%, target {100*rate_gold:.4f}%)")
    print(f"filler {len(i_ss)} rows, {len(f_pos)} positive ({100*len(f_pos)/len(i_ss):.4f}%) "
          f"-> keep {k_fill} ({100*k_fill/(len(f_neg)+k_fill):.4f}%, target {100*rate_fill:.4f}%)",
          flush=True)

    Xs_te, Xo_te, _ = A.encode(list(seqs[i_te]), wt)
    enc = {}
    for nm, idx in (("gold", i_gold), ("fill", i_ss)):
        Xs, Xo, _ = A.encode(list(seqs[idx]), wt)
        enc[nm] = (Xs, Xo, idx)

    rows_out = []
    for g in GOLD_LEVELS:
        for s in range(N_SEEDS):
            rng = np.random.default_rng(SEED_BASE + 1000 * g + 17 * s)
            keep_g = np.sort(np.concatenate([g_neg, rng.choice(g_pos, k_gold, replace=False)]))
            keep_f = np.sort(np.concatenate([f_neg, rng.choice(f_pos, k_fill, replace=False)]))
            parts_s, parts_o, ytr, groups, picked, labidx = [], [], [], [], [], []
            if g:
                Xs_g, Xo_g, idx_g = enc["gold"]
                p = keep_g[rng.choice(len(keep_g), size=g, replace=False)]
                parts_s.append(Xs_g[p]); parts_o.append(Xo_g[p])
                ytr.append(y[idx_g[p]]); groups.append(np.arange(len(p)))
                picked.append(off_gold + p); labidx.append(idx_g[p])
            nf = BUDGET - g
            if nf:
                Xs_f, Xo_f, idx_f = enc["fill"]
                p = keep_f[rng.choice(len(keep_f), size=nf, replace=False)]
                parts_s.append(Xs_f[p]); parts_o.append(Xo_f[p])
                ytr.append(y[idx_f[p]]); groups.append(10**6 + np.arange(len(p)))
                picked.append(off_fill + p); labidx.append(idx_f[p])
            Xs_tr = spv(parts_s).tocsr(); Xo_tr = np.vstack(parts_o)
            y_tr = np.concatenate(ytr); grp = np.concatenate(groups)
            pick_all = np.concatenate(picked)
            hit = np.zeros(len(i_te), bool); hit[nbr[pick_all].indices] = True
            t_fit = time.perf_counter()
            name, model, cv_r2, _ = A.select_model_by_cv(Xs_tr, Xo_tr, y_tr, grp, BUDGET, rng)
            m = A._clone(model)
            if A._family(name) == "kNN" and m.n_neighbors > len(y_tr):
                m.n_neighbors = len(y_tr)
            score = A._fit_predict(name, m, Xs_tr, Xo_tr, y_tr, Xs_te, Xo_te)
            ev = A.evaluate(score, y[i_te], pos[i_te], base)
            rows_out.append({"gold": g, "seed": s, "model": name,
                             "n_positive_in_budget": int(pos[np.concatenate(labidx)].sum()),
                             "precision_at_K": ev["precision_at_K"],
                             "enrichment_at_K": ev["enrichment_at_K"],
                             "R2": ev["R2"], "spearman": ev["spearman"],
                             "leak_pct": 100.0 * float(hit.mean()),
                             "constant_score": bool(np.ptp(score) == 0),
                             "seconds": time.perf_counter() - t_fit})
        print(f"  g={g:3d} done", flush=True)

    df = pd.DataFrame(rows_out)
    df.to_csv(RUNS / "R-MECHPOS_S1_per_seed.csv", index=False)

    per_cell, xs, ys = [], [], []
    for g in GOLD_LEVELS:
        sub = df[df.gold == g]
        e = sub.enrichment_at_K.to_numpy()
        per_cell.append({"gold": int(g), "S": len(sub),
                         "mean_enrichment": float(e.mean()),
                         "sd_enrichment": float(e.std(ddof=1)),
                         "se_enrichment": float(e.std(ddof=1) / np.sqrt(len(e))),
                         "mean_leak_pct": float(sub.leak_pct.mean()),
                         "max_leak_pct": float(sub.leak_pct.max()),
                         "n_constant_score": int(sub.constant_score.sum()),
                         "model_counts": sub.model.map(A._family).value_counts().to_dict()})
        xs.append(g); ys.append(float(e.mean()))

    here = df[df.gold == BUDGET].enrichment_at_K.to_numpy()
    m1, m2 = float(here.mean()), float(ref_vals.mean())
    v1 = here.var(ddof=1) / len(here); v2 = ref_vals.var(ddof=1) / len(ref_vals)
    se = float(np.sqrt(v1 + v2))
    dfree = (v1 + v2) ** 2 / (v1 ** 2 / (len(here) - 1) + v2 ** 2 / (len(ref_vals) - 1))
    tc = float(student_t.ppf(0.975, dfree))
    delta, lo, hi = m1 - m2, (m1 - m2) - tc * se, (m1 - m2) + tc * se

    rng_b = np.random.default_rng(SEED_BASE)
    piv = df.pivot(index="seed", columns="gold", values="enrichment_at_K")
    boot = []
    for _ in range(5000):
        pick = rng_b.choice(len(piv), len(piv), replace=True)
        boot.append(spearmanr(GOLD_LEVELS,
                              [piv[g].to_numpy()[pick].mean() for g in GOLD_LEVELS]).statistic)
    boot = np.asarray(boot)
    rho = float(spearmanr(xs, ys).statistic)
    frac_const = float(df.constant_score.mean())

    if frac_const > 0.5 or all(v <= 1.0 for v in ys):
        verdict = ("E3 DOES NOT RESOLVE — more than half the fits emit a constant score, or the "
                   "sweep never clears the 1x baseline. The cell decides nothing.")
    elif lo > 0:
        verdict = (f"E1 PROXIMITY ADDS — at an equal expected-positive gradient the "
                   f"proximity-bearing design ranks {delta:+.4f} above the proximity-free one "
                   f"[{lo:+.4f}; {hi:+.4f}]. Proximity contributes what position overlap alone "
                   "does not.")
    else:
        verdict = (f"E2 NOTHING TO ATTRIBUTE — {delta:+.4f} [{lo:+.4f}; {hi:+.4f}] covers zero. "
                   "With positives equalized the two designs are indistinguishable; neither "
                   "proximity nor position overlap is established as the driver.")

    res = {
        "_run_id": "R-MECHPOS_S1", "_script": "pipeline/run_mechanism_posmatched.py",
        "_commit": commit, "_dirty_files_at_start": dirty,
        "_started": t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_finished": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_wall_clock_seconds": round(time.perf_counter() - wall, 1),
        "_split_test_from": SPLIT_S1, "_split_hash": s1["16_hash_of_this_file"],
        "_K": A.K_TOPK, "_budget": BUDGET, "_seeds": N_SEEDS, "_seed_base": SEED_BASE,
        "_base_rate_test": base, "_n_test": int(len(i_te)),
        "_compared_against": {"run": "R-MECHMATCH_S1",
                              "g100_mean": ref_endpoint["mean_enrichment"],
                              "g100_se": ref_endpoint["se_enrichment"]},
        "_pools": {
            "gold_subsampled": {"n_rows_full": int(len(i_gold)),
                                "n_positive_full": int(len(g_pos)),
                                "n_positive_kept": int(k_gold),
                                "positive_rate_pct": float(100 * k_gold / (len(g_neg) + k_gold)),
                                "target_rate_pct": float(100 * rate_gold),
                                "definition": "held-back variants from the test set's own "
                                              "position clusters, positives subsampled"},
            "filler_subsampled": {"n_rows_full": int(len(i_ss)),
                                  "n_positive_full": int(len(f_pos)),
                                  "n_positive_kept": int(k_fill),
                                  "positive_rate_pct": float(100 * k_fill / (len(f_neg) + k_fill)),
                                  "target_rate_pct": float(100 * rate_fill),
                                  "definition": "same library, other position clusters, "
                                                "positives subsampled"}},
        "_label_status": "EXPLORATORY, post hoc — addresses the finding that the "
                         "two earlier sweeps carry different expected-positive gradients and "
                         "therefore cannot be compared on magnitude.",
        "_reading_rule_fixed_before_run": {
            "primary": "Welch 95% interval on (this g=100 mean) - (R-MECHMATCH_S1 g=100 mean)",
            "E1_proximity_adds": "interval entirely above 0",
            "E2_nothing_to_attribute": "interval covers 0 — designs indistinguishable after positive matching",
            "E3_does_not_resolve": ">50% constant-score fits, or at/below 1x throughout"},
        "_what_this_cannot_do": [
            "subsampling removes information, so levels here are NOT comparable with the "
            "original sweep R-MECH_S1 — only with R-MECHMATCH_S1, which shares the gradient",
            "the gold pool keeps about 14 positives, so high-g cells draw from a small positive "
            "set and between-seed variance is wide; a wide interval covering zero is weak "
            "evidence for E2, not strong evidence",
            "exploratory and post hoc, like the experiments it adjudicates"],
        "VERDICT": verdict,
        "delta_vs_matched": delta, "delta_ci_lo": lo, "delta_ci_hi": hi,
        "spearman_vs_gold": rho,
        "spearman_boot_ci_lo": float(np.percentile(boot, 2.5)),
        "spearman_boot_ci_hi": float(np.percentile(boot, 97.5)),
        "fraction_constant_score": frac_const,
        "per_cell": per_cell,
    }
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    for c in per_cell:
        print(f"  g={c['gold']:3d} enrichment {c['mean_enrichment']:.4f} "
              f"(se {c['se_enrichment']:.4f}) leak {c['mean_leak_pct']:5.2f}% "
              f"const {c['n_constant_score']:2d}/{c['S']}")
    print(f"\n  rho {rho:+.4f} [{res['spearman_boot_ci_lo']:+.4f}; "
          f"{res['spearman_boot_ci_hi']:+.4f}] · constant {100*frac_const:.2f}%")
    print(f"  delta vs R-MECHMATCH_S1 {delta:+.4f} [{lo:+.4f}; {hi:+.4f}]")
    print("  " + verdict)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
