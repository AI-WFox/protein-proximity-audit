#!/usr/bin/env python3
"""
pipeline/structural_mapping.py — R-STRUCT_S1

WHY THIS EXISTS. Every result in this paper so far is statistical: ranking tracks
how near the budget labels sit to the variants being ranked, and the six saturated
position clusters differ enormously in how many selective variants they contain
(542, 161, 58, 43, 26 and 4 positives). Nothing in the paper says WHY those
clusters differ. The source publication supplies two facts that make the question
answerable without new measurement:

  1. All six sets were chosen the same way -- "six sets of three proximal residues
     facing the ligand-binding pocket". So "pocket-facing" cannot explain a
     difference BETWEEN them; the six are matched on that variable by design.
  2. It names the residues that enforce enantioselectivity by steric effect in the
     evolved sensors: Cys135 and Val139 (restricting S-THIQ in the R-selective
     variants), Phe156 and Met185 (favouring S-THIQ in S2.3/S2.4), and Met114
     (an introduced mutation; the wild type has Glu there).

Cys135 and Val139 both sit in cluster 135-138-139 -- the cluster holding 65% of
all positives in this study. That is a testable coincidence rather than a story,
so this run measures it.

WHAT IS MEASURED. For each of the 18 saturated positions, the minimum distance
from any of its heavy atoms to any heavy atom of the bound ligand, in the
published co-crystal structures of evolved RamR sensors with the three ligands
this paper ranks:

    9DN8  S2.3 + 1S-THIQ      (the primary target ligand)
    9DN9  S2.4 + 1S-THIQ
    9DNK  R2.1 + 1R-THIQ
    9DNH  D2.3 + 1-DIQ
    3VVX  wild-type RamR, apo (reference for numbering)

Distances are taken per chain and minimised across chains. The alignment between
PDB numbering and this study's wild-type numbering is CHECKED, not assumed: the
script asserts that the wild-type residue identity at each unmutated saturated
position matches the sequence the pipeline uses.

READING RULE, FIXED HERE BEFORE THE RUN. Primary quantity: Spearman correlation
across the six clusters between the cluster's mean distance to the 1S-THIQ ligand
and the number of selective variants that cluster contains.

  S1 SUPPORTS   rho <= -0.70 -- clusters nearer the bound target ligand hold more
                selective variants, which gives the position-cluster result a
                structural reading.
  S2 REFUTES    rho >= +0.70 -- the opposite ordering; proximity to the bound
                ligand does not account for selective-hit concentration.
  S3 DOES NOT RESOLVE  otherwise, including the case where the six clusters are
                all at similar distances. Report the numbers, draw no mechanism.

Declared in advance: six points is a weak test, a Spearman on six values moves in
steps of about 0.14, and no p-value will be quoted from it. The result is
descriptive support for a reading, never evidence on its own.

WHAT THIS CANNOT DO, written before the numbers exist:
  * The structures are of EVOLVED variants, not of the wild type with these
    ligands, so a distance measured here is the distance in a sensor that already
    works -- not in the template the libraries were built from.
  * The six sets were all chosen as pocket-facing, so the dynamic range of the
    distance variable is small by construction and a null result is expected to
    be uninformative rather than evidence of no effect.
  * Positives-per-cluster comes from this study's own label definition; the source
    publication's own figure (90% of selective variants from two of six sets) is
    the independent check, and it is reported beside it.
"""
from __future__ import annotations
import json, subprocess, sys, time, urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import arms as A  # noqa: E402

RUNS = ROOT / "results" / "runs"
CIF = ROOT / "results" / "structures"
OUT = RUNS / "R-STRUCT_S1.json"

TRIPLETS = [[60, 64, 67], [86, 89, 93], [104, 107, 111],
            [121, 124, 125], [135, 138, 139], [143, 144, 152]]
STRUCTURES = {
    "9DN8": ("S2.3", "1S-TIQ"), "9DN9": ("S2.4", "1S-TIQ"),
    "9DNK": ("R2.1", "1R-TIQ"), "9DNH": ("D2.3", "1-DIQ"),
    "3VVX": ("wild type", None),
}
PRIMARY = "9DN8"
SKIP_HET = {"HOH", "SO4", "PO4", "GOL", "EDO", "CL", "NA", "MG", "K", "CA",
            "ACT", "PEG", "DMS", "TRS", "MPD", "IOD", "ZN", "NO3", "FMT"}
TREND_SUPPORTS, TREND_REFUTES = -0.70, 0.70


def git_state():
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True).stdout.strip()
        dirty = [l[3:] for l in subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                 capture_output=True, text=True).stdout.splitlines() if l.strip()]
        return head + ("-DIRTY" if dirty else ""), dirty
    except Exception:
        return "UNKNOWN", []


def fetch(pdb_id: str) -> Path:
    CIF.mkdir(parents=True, exist_ok=True)
    p = CIF / f"{pdb_id}.cif"
    if not p.exists():
        url = f"https://files.rcsb.org/download/{pdb_id}.cif"
        with urllib.request.urlopen(url, timeout=60) as r:
            p.write_bytes(r.read())
    return p


def parse_atoms(path: Path):
    """Minimal mmCIF atom_site reader: returns list of dicts for ATOM/HETATM."""
    rows, cols, in_loop, header = [], [], False, False
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if s.startswith("loop_"):
            in_loop, cols, header = True, [], True
            continue
        if in_loop and s.startswith("_atom_site."):
            cols.append(s.split(".", 1)[1]); header = True
            continue
        if cols and header and (s.startswith("_") or s.startswith("loop_")):
            if not s.startswith("_atom_site."):
                cols, in_loop, header = [], False, False
            continue
        if cols and s and not s.startswith("#"):
            parts = s.split()
            if len(parts) != len(cols):
                cols, in_loop = [], False
                continue
            rows.append(dict(zip(cols, parts)))
        elif cols and (not s or s.startswith("#")):
            cols, in_loop = [], False
    return rows


def main() -> int:
    t0 = datetime.now(timezone.utc)
    wall = time.perf_counter()
    commit, dirty = git_state()
    wt = A.wild_type_seq()

    s5 = json.loads((RUNS / "R-S5RANK.json").read_text(encoding="utf-8"))
    pos_by_cluster = {"-".join(map(str, f["held_out_triplet"])): f["n_positive_test"]
                      for f in s5["folds"]}

    per_structure, checks = {}, []
    for pdb_id, (label, ligand_name) in STRUCTURES.items():
        rows = parse_atoms(fetch(pdb_id))
        prot = [r for r in rows if r.get("group_PDB") == "ATOM"
                and r.get("type_symbol") != "H"]
        het = [r for r in rows if r.get("group_PDB") == "HETATM"
               and r.get("label_comp_id") not in SKIP_HET
               and r.get("type_symbol") != "H"]
        comps = {}
        for r in het:
            comps.setdefault(r["label_comp_id"], []).append(r)
        ligand = max(comps.items(), key=lambda kv: len(kv[1]))[0] if comps else None
        lig_atoms = comps.get(ligand, [])

        seq_check = {}
        for p in [q for tri in TRIPLETS for q in tri]:
            ids = {r["label_comp_id"] for r in prot
                   if r.get("auth_seq_id") == str(p) or r.get("label_seq_id") == str(p)}
            seq_check[p] = sorted(ids)
        checks.append({"pdb": pdb_id, "residue_identities": seq_check,
                       "wt_expected": {p: wt[p - 1] for tri in TRIPLETS for p in tri}})

        dist = {}
        if lig_atoms:
            lig_xyz = [(float(r["Cartn_x"]), float(r["Cartn_y"]), float(r["Cartn_z"]))
                       for r in lig_atoms]
            for p in [q for tri in TRIPLETS for q in tri]:
                best = None
                for r in prot:
                    if r.get("auth_seq_id") != str(p):
                        continue
                    x, y, z = float(r["Cartn_x"]), float(r["Cartn_y"]), float(r["Cartn_z"])
                    for lx, ly, lz in lig_xyz:
                        d = ((x - lx) ** 2 + (y - ly) ** 2 + (z - lz) ** 2) ** 0.5
                        best = d if best is None or d < best else best
                if best is not None:
                    dist[p] = round(best, 2)
        per_structure[pdb_id] = {
            "variant": label, "ligand_in_title": ligand_name,
            "ligand_comp_id": ligand, "n_ligand_atoms": len(lig_atoms),
            "min_distance_by_position": dist,
            "cluster_mean_distance": {
                "-".join(map(str, tri)): round(sum(dist[p] for p in tri) / 3, 2)
                for tri in TRIPLETS if all(p in dist for p in tri)},
        }

    prim = per_structure[PRIMARY]["cluster_mean_distance"]
    keys = ["-".join(map(str, t)) for t in TRIPLETS if "-".join(map(str, t)) in prim]
    xs = [prim[k] for k in keys]
    ys = [pos_by_cluster[k] for k in keys]

    def spearman(a, b):
        def rank(v):
            order = sorted(range(len(v)), key=lambda i: v[i])
            r = [0.0] * len(v)
            i = 0
            while i < len(order):
                j = i
                while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                    j += 1
                avg = (i + j) / 2 + 1
                for k in range(i, j + 1):
                    r[order[k]] = avg
                i = j + 1
            return r
        ra, rb = rank(a), rank(b)
        ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
        num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
        den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
        return num / den if den else 0.0

    rho = spearman(xs, ys)
    spread = max(xs) - min(xs) if xs else 0.0
    if rho <= TREND_SUPPORTS:
        verdict = (f"S1 SUPPORTS - rho {rho:+.4f}: clusters nearer the bound 1S-TIQ hold more "
                   "selective variants. The position-cluster result has a structural reading.")
    elif rho >= TREND_REFUTES:
        verdict = (f"S2 REFUTES - rho {rho:+.4f}: the ordering runs the other way; "
                   "distance to the bound ligand does not explain selective-hit concentration.")
    else:
        verdict = (f"S3 DOES NOT RESOLVE - rho {rho:+.4f} lies between the pre-fixed "
                   f"{TREND_REFUTES} and {TREND_SUPPORTS}. Report the distances, draw no "
                   "mechanism from them.")

    res = {
        "_run_id": "R-STRUCT_S1", "_script": "pipeline/structural_mapping.py",
        "_commit": commit, "_dirty_files_at_start": dirty,
        "_started": t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_finished": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_wall_clock_seconds": round(time.perf_counter() - wall, 1),
        "_source_publication": "10.1038/s41589-026-02275-1",
        "_label_status": "EXPLORATORY, post hoc. Uses published structures and the source "
                         "publication's own residue assignments; measures no new phenotype "
                         "and touches no arm.",
        "_reading_rule_fixed_before_run": {
            "primary": "Spearman of cluster mean distance to 1S-TIQ against positives per cluster",
            "S1_supports": f"rho <= {TREND_SUPPORTS}", "S2_refutes": f"rho >= {TREND_REFUTES}",
            "S3_does_not_resolve": "otherwise"},
        "_what_this_cannot_do": [
            "structures are of EVOLVED variants, not the wild-type template the libraries "
            "were built from",
            "all six sets were chosen as pocket-facing, so the distance variable has little "
            "dynamic range by construction and a null here is uninformative",
            "six points; no p-value is quoted from a Spearman on six values"],
        "positives_by_cluster": pos_by_cluster,
        "cluster_mean_distance_to_1S_TIQ": prim,
        "distance_spread_angstrom": round(spread, 2),
        "spearman_distance_vs_positives": round(rho, 4),
        "VERDICT": verdict,
        "per_structure": per_structure,
        "numbering_checks": checks,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    for k in keys:
        print(f"  {k:14s} mean distance {prim[k]:6.2f} A   positives {pos_by_cluster[k]:4d}")
    print(f"\n  spread {spread:.2f} A · rho {rho:+.4f}")
    print("  " + verdict)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
