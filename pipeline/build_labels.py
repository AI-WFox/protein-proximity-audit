#!/usr/bin/env python3
"""
pipeline/build_labels.py — stage 1 of the analysis pipeline.

Gate: condition (d). Generates labels from the RAW DATA; it does not read the output of
any model.

The implementation rules here, every one of them citing a protocol section:
  - §P2.1 N1  : primary target ligand = 1S-TIQ
  - §P2.2     : the usability gate PER LIGAND
                usable_L = (g32_spec_L_err < log10(2)) & (hill_invert_prob_L <= 0.5)
                           & (total_counts > 5000)
  - §P2.3 N3  : family-A label (margin), verbatim from the pilot's s19_positive():
                m = min over the two remaining ligands ( log_g32_g0_ratio[L] - log_g32_g0_ratio[other] )
                positive = (m > MARGIN) & (m > 2*g32_spec_L_err) & (log_g500_L > 3.5)
                The primary MARGIN = log10(2); the sensitivity axis sweeps >=3 thresholds
                (this is the missing half of (d) — §P2.5 records the margin axis of family A
                as "not yet swept").
  - §P2.6 L0  : duplication at the PROTEIN level. This script ONLY marks the duplicate
                group (dup_group) and does NOT itself delete either side, because
                "removing it from the SOURCE side" depends on which split is being run —
                that is build_splits.py's job.
  - Stop codon: truncate at the first stop (keeping option (1) of the pilot's string; §P2.6
                only requires the middle option). This is a DECISION OF THE TEAM and must be
                declared in the manuscript (§P9).

Out: results/labels.parquet · results/label_sensitivity_v2.csv · results/label_stats_v2.json
"""
from __future__ import annotations
import argparse, json, hashlib, math, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DMS = ROOT / "data" / "Supplementary Data 1.DMS results.csv"
LEGACY_DMS = (ROOT / "ramr_feasibility_audit" / "data" / "extracted" /
              "Supplementary_Datasets_1and2" / "Supplementary Data 1.DMS results.csv")
DMS  = DEFAULT_DMS if DEFAULT_DMS.exists() else (LEGACY_DMS if LEGACY_DMS.exists() else DEFAULT_DMS)
OUT  = ROOT / "results"; OUT.mkdir(exist_ok=True)

LIGANDS   = ["1-DIQ", "1R-TIQ", "1S-TIQ"]
PRIMARY   = "1S-TIQ"                 # §P2.1 N1
LOG2      = math.log10(2)
MARGIN_GRID = [math.log10(1.5), LOG2, math.log10(3), math.log10(4)]   # §P2.3 MARGIN axis
ERR_GRID    = [LOG2, 0.6, 0.8]                    # §P2.3 ERROR axis (primary = log10(2))
FUNC_GRID   = [3.5, 3.0, None]                    # §P2.3 DYNAMIC-RANGE axis (None = not required)
FUNC_MIN  = 3.5                      # log_g500 > 3.5
ERR_MAX   = LOG2                     # §P2.2
INV_MAX   = 0.5
COUNT_MIN = 5000

# Gate thresholds: the two §P2.2 GATE thresholds below were
# inherited unchanged from the pilot script and had NEVER been swept. They are not harmless:
#   - COUNT_MIN sets the DENOMINATOR of the base rate directly (it decides which variants
#     enter the pool);
#   - INV_MAX removes 1.74-3.08% of the variants depending on the library.
# Sweep one axis at a time, holding the other axes at their primary value — the same method
# as the three label axes.
COUNT_GRID = [2500, 5000, 10000]                  # §P2.2 COUNTS GATE axis
INV_GRID   = [0.3, 0.5, 0.7]                      # §P2.2 HILL-INVERT GATE axis


# Note: there used to be an OWN_OUTPUTS set here that was
# excluded from the "is the tree clean" check. That layer MUST GO.
#
# The real bug (the 2026-11-08 run reported 2ad8173-DIRTY even though the commit had just
# been created) had a single cause: git_state() was being called AFTER the script had already
# written its own outputs. Calling it at the START of main() was enough to fix it. Excluding
# OWN_OUTPUTS is a second layer that is NOT needed, and it is harmful: it lets the script
# certify "clean tree" when the tree is REALLY dirty because of uncommitted outputs from a
# PREVIOUS run — exactly the thing provenance has to catch. Now the dirty check is the whole
# of `git status --porcelain`.


def git_state() -> tuple[str, list[str]]:
    """The current commit + the WHOLE list of dirty files, with nothing excluded.

    Called at the START of main(), before any write — the provenance of a run is
    "which commit the code was at when the run STARTED", not after it has finished writing.
    """
    try:
        head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                              capture_output=True, text=True, timeout=20).stdout.strip()[:7]
        porcelain = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"],
                                   capture_output=True, text=True, timeout=20).stdout
        dirty = []
        for line in porcelain.splitlines():
            path = line[3:].strip().replace("\\", "/")
            if path:
                dirty.append(path)
        return head + ("-DIRTY" if dirty else ""), dirty
    except Exception:
        return "UNKNOWN", []


def trim_at_stop(s: str) -> str:
    if not isinstance(s, str):
        return ""
    i = s.find("*")
    return s if i < 0 else s[:i]


def main() -> int:
    ap = argparse.ArgumentParser(description="Build RamR selectivity labels and sensitivity grid from Supplementary Data 1 CSV.")
    ap.add_argument("--dms-csv", type=Path, default=DMS, help="Path to 'Supplementary Data 1.DMS results.csv' from Zenodo.")
    args = ap.parse_args()
    dms_path = args.dms_csv
    commit, dirty_files = git_state()      # FIRST of all, before any write
    cols = ["variant", "library", "ramR_amino_seq", "total_counts"]
    for L in LIGANDS:
        cols += [f"log_g32_g0_ratio_{L}", f"g32_spec_{L}_err",
                 f"log_g500_{L}", f"hill_invert_prob_{L}"]
    df = pd.read_csv(dms_path, usecols=cols)
    n_raw = len(df)

    df["seq"] = df["ramR_amino_seq"].map(trim_at_stop)
    df["seq_len"] = df["seq"].str.len()

    # --- §P2.2 usability gate, per ligand
    for L in LIGANDS:
        df[f"usable_{L}"] = ((df[f"g32_spec_{L}_err"] < ERR_MAX)
                             & (df[f"hill_invert_prob_{L}"] <= INV_MAX)
                             & (df["total_counts"] > COUNT_MIN))

    # --- §P2.3 the margin of family A, for each ligand
    for L in LIGANDS:
        others = [o for o in LIGANDS if o != L]
        m = np.minimum(df[f"log_g32_g0_ratio_{L}"] - df[f"log_g32_g0_ratio_{others[0]}"],
                       df[f"log_g32_g0_ratio_{L}"] - df[f"log_g32_g0_ratio_{others[1]}"])
        df[f"margin_{L}"] = m
        df[f"posA_{L}"] = ((m > LOG2) & (m > 2 * df[f"g32_spec_{L}_err"])
                           & (df[f"log_g500_{L}"] > FUNC_MIN))

    # --- §P2.6 L0: mark the duplicate group at the protein level (do NOT delete)
    g = df.groupby("seq", sort=False)
    df["dup_group"] = g.ngroup()
    df["dup_size"] = g["seq"].transform("size")
    nlib = g["library"].transform("nunique")
    df["dup_cross_library"] = nlib > 1

    # --- the THREE-AXIS sensitivity table of family A (§P2.3 requires all three, all MANDATORY)
    #     Sweep ONE AXIS AT A TIME, holding the other two at their PRIMARY value.
    # DATA, NOT PROSE — do not translate the axis names below. They are written into
    # results/label_sensitivity_v2.csv and are compared literally further down (`axis ==
    # "bien"`, `sens.axis == 'bien'`). They mean: "bien" = margin, "sai_so" = error,
    # "dai_dong" = dynamic range, "cong_counts" = counts gate, "cong_hill_invert" =
    # hill-invert gate.
    rows = []
    for L in LIGANDS:
        err = df[f"g32_spec_{L}_err"]
        for axis, grid in (("bien", MARGIN_GRID), ("sai_so", ERR_GRID), ("dai_dong", FUNC_GRID),
                           ("cong_counts", COUNT_GRID), ("cong_hill_invert", INV_GRID)):
            for v in grid:
                mg, ec, fc = LOG2, ERR_MAX, FUNC_MIN
                cmin, imax = COUNT_MIN, INV_MAX
                if axis == "bien":
                    mg = v
                elif axis == "sai_so":
                    ec = v
                elif axis == "dai_dong":
                    fc = v
                elif axis == "cong_counts":
                    cmin = v
                else:
                    imax = v
                use = ((err < ec) & (df[f"hill_invert_prob_{L}"] <= imax)
                       & (df["total_counts"] > cmin))
                pos = (df[f"margin_{L}"] > mg) & (df[f"margin_{L}"] > 2 * err)
                if fc is not None:
                    pos = pos & (df[f"log_g500_{L}"] > fc)
                for lib in ["EP", "SS", "Shuffle"]:
                    sel = df["library"] == lib
                    n_lib = int(sel.sum())
                    n_use = int((sel & use).sum())
                    n_pos = int((sel & use & pos).sum())
                    # DATA, NOT PROSE — do not translate "khong_yeu_cau". It is a cell value
                    # written into results/label_sensitivity_v2.csv; it means "not required"
                    # (the None entry of FUNC_GRID).
                    rows.append(dict(ligand=L, axis=axis, value=v if v is not None else "khong_yeu_cau",
                                     is_primary=(axis == "bien" and abs(v - LOG2) < 1e-9)
                                                or (axis == "sai_so" and abs(v - ERR_MAX) < 1e-9)
                                                or (axis == "dai_dong" and v == FUNC_MIN)
                                                or (axis == "cong_counts" and v == COUNT_MIN)
                                                or (axis == "cong_hill_invert" and v == INV_MAX),
                                     margin_log10=round(mg, 6), err_cut=ec,
                                     func_min=fc if fc is not None else "khong_yeu_cau",
                                     count_min=cmin, inv_max=imax,
                                     library=lib, n_library=n_lib,
                                     n_usable=n_use, n_positive=n_pos,
                                     # K-2: the CORRECT denominator of Precision@K is the WHOLE
                                     # target library, because §P2.4 keeps variants that fail
                                     # the gate inside the ranking pool.
                                     base_rate_pool=(n_pos / n_lib) if n_lib else float("nan"),
                                     # The gated denominator — KEPT as the sensitivity analysis
                                     # that §P2.4 requires to be reported, NOT the primary number.
                                     base_rate_gated=(n_pos / n_use) if n_use else float("nan")))
    sens = pd.DataFrame(rows)
    sens.to_csv(OUT / "label_sensitivity_v2.csv", index=False)

    keep = (["variant", "library", "seq", "seq_len", "total_counts",
             "dup_group", "dup_size", "dup_cross_library"]
            + [f"usable_{L}" for L in LIGANDS] + [f"margin_{L}" for L in LIGANDS]
            + [f"posA_{L}" for L in LIGANDS]
            + [f"g32_spec_{L}_err" for L in LIGANDS] + [f"log_g500_{L}" for L in LIGANDS])
    lab = df[keep]
    try:
        lab.to_parquet(OUT / "labels.parquet", index=False)
        lab_path = "results/labels.parquet"
    except Exception:
        lab.to_pickle(OUT / "labels.pkl")
        lab_path = "results/labels.pkl"

    prim = sens[(sens.ligand == PRIMARY) & (sens.axis == 'bien') & (sens.is_primary)]
    stats = dict(
        _script="pipeline/build_labels.py", _generated_at=datetime.now(timezone.utc)
            .strftime("%Y-%m-%dT%H:%M:%SZ"),
        _commit=commit, _dirty_files_at_start=dirty_files, _source=str(dms_path.relative_to(ROOT)).replace("\\", "/") if dms_path.is_relative_to(ROOT) else str(dms_path).replace("\\", "/"),
        _source_sha256_zip="f4c96fa42b2de1b27331f02972f2c7c38fa866c1db91d72266a661adea5579b2",
        _labels=lab_path, n_rows_raw=int(n_raw),
        primary_ligand=PRIMARY, margin_primary_log10=LOG2, K=96, positive_floor=96,
        per_library={r.library: dict(n_library=int(r.n_library), n_usable=int(r.n_usable),
                                     n_positive=int(r.n_positive),
                                     # PRIMARY NUMBER (K-2): denominator = the whole target
                                     # library, because §P2.4 keeps variants that fail the gate
                                     # inside the ranking pool.
                                     base_rate_pool=float(r.base_rate_pool),
                                     # The sensitivity analysis that §P2.4 requires to be
                                     # reported. NOT the primary number.
                                     base_rate_gated=float(r.base_rate_gated))
                     for r in prim.itertuples()},
        n_dup_cross_library=int(df["dup_cross_library"].sum()),
        n_dup_groups_multi=int((df["dup_size"] > 1).groupby(df["dup_group"]).first().sum()),
    )
    (OUT / "label_stats_v2.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print(f"rows raw            : {n_raw:,}")
    print(f"commit              : {stats['_commit']}")
    if dirty_files:
        print(f"  dirty working tree at start ({len(dirty_files)} files):")
        for f in dirty_files[:8]:
            print(f"    - {f}")
    print(f"cross-library dups  : {stats['n_dup_cross_library']:,}")
    print(f"\n--- {PRIMARY}, margin = log10(2) ---")
    for lib, d in stats["per_library"].items():
        print(f"  {lib:8s} library {d['n_library']:7,}  usable {d['n_usable']:7,}"
              f"  positive {d['n_positive']:6,}"
              f"  | pool base rate {d['base_rate_pool']:.4%}"
              f"  (gated: {d['base_rate_gated']:.4%})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
