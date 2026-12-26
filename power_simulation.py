#!/usr/bin/env python3
"""
power_simulation.py — Pre-specified statistical power simulation and MDE analysis.

Estimates the minimum detectable effect (MDE) for arm contrast B - A at 80% power
on Split S1 (EP -> SS), ligand 1S-THIQ (1S-TIQ), K = 96, across S paired seeds.

All input parameters are explicit assumptions; outputs report MDE conditional on
those assumptions.

Outputs: power_simulation_results.csv, interval_calibration.csv, power_curve.png
"""
import numpy as np, pandas as pd
from scipy import stats

# ----------------------------------------------------------------- ASSUMPTIONS
# (1) SS target-library base rate after protein-level deduplication (L0):
#     842 positives / 37,544 unique SS sequences (from split_build_report.json).
#     The denominator is the entire target library (variants failing the assay
#     usability gate remain in the ranked pool as certain negatives).
BASE_RATE = 842 / 37544            # 0.0224270 — deduplicated SS pool
K         = 96                      # standard 96-well screening plate
# (2) Between-seed coefficient of variation (CV) of enrichment@96:
#     within-SS ~ 0.16, EP -> SS ~ 0.40.
CV_GRID   = (0.16, 0.40)
# (3) Shared seed-level variance fraction across paired arms (same budget draws):
#     primary value 0.5, swept across {0.0, 0.5, 0.8}.
RHO       = 0.5
RHO_GRID  = (0.0, 0.5, 0.8)
# (4) Baseline target-only enrichment@96 values swept across {2.0, 3.0, 5.0}.
EA_GRID   = (2.0, 3.0, 5.0)
# (5) Number of paired seeds swept across {10, 20, 50}.
S_GRID    = (10, 20, 50)

N_SIM   = 20_000
RATIO   = np.round(np.arange(1.00, 2.51, 0.025), 3)
SEED    = 2026


def _diffs(e_a, ratio, cv, s, n, rng, rho=None):
    """Paired seed-level Precision@K differences between two arms."""
    rho    = RHO if rho is None else rho
    sig    = np.sqrt(np.log1p(cv ** 2))                  # lognormal -> CV = cv
    shared = rng.normal(0, sig * np.sqrt(rho),     (n, s, 1))
    indiv  = rng.normal(0, sig * np.sqrt(1 - rho), (n, s, 2))
    fac    = np.exp(shared + indiv - sig ** 2 / 2)       # E[fac] = 1
    rate   = np.stack([np.full((n, s), e_a),
                       np.full((n, s), e_a * ratio)], -1) * BASE_RATE * fac
    h      = rng.binomial(K, np.clip(rate, 0, 1))
    return (h[:, :, 1] - h[:, :, 0]) / K


def power_t(e_a, ratio, cv, s, rng, n=N_SIM, rho=None):
    """Power of the 95% paired t-interval across S seed-level differences."""
    d = _diffs(e_a, ratio, cv, s, n, rng, rho)
    m, sd = d.mean(1), d.std(1, ddof=1)
    return float((np.abs(m) > stats.t.ppf(0.975, s - 1) * sd / np.sqrt(s)).mean())


def power_percentile(e_a, ratio, cv, s, rng, n=5_000, n_boot=800):
    """Power of a 95% percentile bootstrap CI (for type-I calibration comparison)."""
    d = _diffs(e_a, ratio, cv, s, n, rng)
    out = np.zeros(n, bool)
    for lo in range(0, n, 250):
        blk = d[lo:lo + 250]
        idx = rng.integers(0, s, size=(blk.shape[0], n_boot, s))
        bm  = np.take_along_axis(blk[:, None, :], idx, axis=2).mean(axis=2)
        q   = np.quantile(bm, [0.025, 0.975], axis=1)
        out[lo:lo + 250] = (q[0] > 0) | (q[1] < 0)
    return float(out.mean())


def main():
    rng = np.random.default_rng(SEED)

    # --- 1. Type-I error calibration at ratio = 1 (null effect)
    cal = [dict(cv=cv, S=s,
                t_interval=round(power_t(3.0, 1.0, cv, s, rng), 4),
                percentile_boot=round(power_percentile(3.0, 1.0, cv, s, rng), 4))
           for cv in CV_GRID for s in S_GRID]
    cal = pd.DataFrame(cal)
    cal.to_csv('interval_calibration.csv', index=False)
    print('=== Type-I calibration (target alpha = 0.05)\n', cal.to_string(index=False), sep='')

    # --- 2. MDE using paired t-interval
    rows, curves = [], {}
    for e_a in EA_GRID:
        for cv in CV_GRID:
            for s in S_GRID:
                pw = np.array([power_t(e_a, r, cv, s, rng) for r in RATIO])
                curves[(e_a, cv, s)] = pw
                hit = np.where(pw >= 0.80)[0]
                mr  = RATIO[hit[0]] if len(hit) else np.nan
                rows.append(dict(
                    e_A=e_a, cv=cv, S=s, mde_ratio=mr,
                    mde_enrichment_B=None if np.isnan(mr) else round(e_a * mr, 2),
                    mde_delta_precision=None if np.isnan(mr) else
                        round(e_a * (mr - 1) * BASE_RATE, 4),
                    type1_at_ratio1=round(float(pw[0]), 4)))
    res = pd.DataFrame(rows)
    res.to_csv('power_simulation_results.csv', index=False)
    print('\n=== MDE (paired t-interval)\n', res.to_string(index=False), sep='')

    # --- 2b. Sensitivity to shared seed-variance fraction RHO (CV = 0.40)
    srows = []
    for rho in RHO_GRID:
        for e_a in EA_GRID:
            for s in S_GRID:
                pw  = np.array([power_t(e_a, r, 0.40, s, rng, rho=rho) for r in RATIO])
                hit = np.where(pw >= 0.80)[0]
                mr  = RATIO[hit[0]] if len(hit) else np.nan
                srows.append(dict(rho=rho, e_A=e_a, cv=0.40, S=s, mde_ratio=mr,
                                  mde_enrichment_B=None if np.isnan(mr) else round(e_a * mr, 2),
                                  MEI_1_5_detectable=bool(mr <= 1.5)))
    sens = pd.DataFrame(srows)
    sens.to_csv('power_sensitivity_rho.csv', index=False)
    print('\n=== RHO sensitivity (CV=0.40) — MDE vs 1.5x effect threshold\n',
          sens[sens.S == 50].to_string(index=False), sep='')

    # --- 3. Power curve figure
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    for s, c, lw in zip(S_GRID, ('0.76', '0.52', '#1f77b4'), (1.3, 1.3, 2.3)):
        pw = curves[(3.0, 0.40, s)]
        ax.plot(RATIO, pw, color=c, lw=lw, label=f'S = {s} seeds')
        mr = RATIO[np.where(pw >= 0.80)[0][0]]
        ax.plot([mr], [0.80], 'o', color=c, ms=5, zorder=6, clip_on=False)
        ax.annotate(f'{mr:.2f}x', xy=(mr, 0.80), xytext=(mr, 0.705),
                    ha='center', fontsize=6.6)
    ax.axhline(0.80, color='0.45', lw=0.9, ls='--', zorder=1)
    ax.set_xlabel('True enrichment ratio (Arm B / Arm A)')
    ax.set_ylabel('Power')
    ax.set_xlim(0.98, 2.52); ax.set_ylim(0.0, 1.03)
    ax.legend(frameon=False, loc='lower right', fontsize=7)
    fig.tight_layout(); fig.savefig('power_curve.png', dpi=300)


if __name__ == '__main__':
    main()
