<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/banner-dark.png">
  <img alt="protein-proximity-audit: measure dynamic train-test sequence proximity, 96-well plate capacity, and paired model-ranking reversals on any DMS split" src="docs/banner-light.png" width="100%">
</picture>

<br>

# Dynamic Train–Test Sequence Proximity in Low-Budget Protein Fitness Prediction

**When a protein-engineering campaign screens 1–5 plates (`b = 20–500` variants) from a new library, target label acquisition creates single-substitution neighbors between training and test sequences, reversing which ML models appear to win.**

<p>
  <a href="https://github.com/AI-WFox/protein-proximity-audit/actions/workflows/ci.yml"><img alt="Tests" src="https://img.shields.io/github/actions/workflow/status/AI-WFox/protein-proximity-audit/ci.yml?branch=main&style=flat-square&label=tests&labelColor=1D2432"></a>
  <a href="https://www.python.org/"><img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-0783E2?style=flat-square&labelColor=1D2432"></a>
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/license-MIT-107553?style=flat-square&labelColor=1D2432"></a>
  <a href="#citation"><img alt="Target venue" src="https://img.shields.io/badge/submitted-ACS%20JCIM-5B2BE0?style=flat-square&labelColor=1D2432"></a>
</p>

<table>
<tr>
<td align="center" width="25%"><h3>0.5% → 16.9%</h3>single-step overlap<br><sub>RamR <code>b = 20 → 500</code> (>10 plates)</sub></td>
<td align="center" width="25%"><h3>3.52× → 0.60×</h3>target-only collapse<br><sub>controlled <code>d ≥ 2</code> (adapted DiD +1.38× to +2.15×)</sub></td>
<td align="center" width="25%"><h3>1.84M+ variants</h3>audited across DMS<br><sub>69 ProteinGym v1.3 (+ FLIP, AAV, RamR)</sub></td>
<td align="center" width="25%"><h3>MAE 0.039</h3>inflation tracking<br><sub><code>f_H1 · Δρ</code> pooled (<code>0.020</code> CV, <code>0.033</code> keep-CV)</sub></td>
</tr>
</table>

**[Quick start](#quick-start) · [Key findings](#key-findings) · [Workflow](#how-it-works) · [CLI options](#cli-options) · [Reproduce](#reproduce-experiments) · [Layout](#repository-layout) · [Citation](#citation)**

</div>

---

Static source-to-test sequence splits miss a second source of near-neighbor overlap: **dynamic proximity created by the target labels themselves** (`T_S ∪ T_b`). This repository provides the standalone `tools/proximity_audit.py` CLI, the full analysis pipeline, and checksum-verified run artifacts (`results/runs/SHA256SUMS.txt`) from our study across RamR biosensor libraries (`PDB 9DN8`), FLIP (GB1 and indel-complete AAV), and all 69 ProteinGym v1.3 multi-mutant assays.

## Quick start

Requires Python 3.11+ with `numpy`, `pandas`, and `scipy`. Run on the bundled 90-variant demo split with zero external downloads:

```bash
git clone https://github.com/AI-WFox/protein-proximity-audit.git
cd protein-proximity-audit
python tools/proximity_audit.py \
  --data examples/demo_splits.csv --split-col split \
  --train-val train --test-val test --seq-col sequence \
  --label-col target --pred-col model_ridge --pred-col model_tree \
  --plate-size 96 --bootstrap 200 --seed 0
```

Output on the bundled demo split:

```text
=== Proximity Audit (f_H1 (Hamming <= 1)) ===
Train n = 40 | Test n = 50
Distance bins: d=0: 0 (0.00%) | d=1: 25 (50.00%) | d=2: 0 (0.00%) | d=3: 0 (0.00%) | d>=4: 25 (50.00%)
Plate capacity (K=96): f_plate = 192.00%, kappa = 0.26 plates (25 near variants)
Operational threshold check (5.0%): EXCEEDS (50.00%)

| Model | Overall rho | Near rho (d<=1) | Far rho (d>=2) | Delta rho [95% CI] |
|---|---|---|---|---|
| `model_ridge` | 0.916 | 0.838 | 0.961 | -0.123 [-0.344, +0.011] |
| `model_tree` | 0.364 | 0.966 | -0.075 | +1.041 [+0.543, +1.467] |

Ranking winners: overall = `model_ridge`, near (d<=1) = `model_tree`, far (d>=2) = `model_ridge` [statistically_supported]
  Pair `model_ridge_minus_model_tree`: near -0.128 [-0.321, -0.032] | far +1.035 [+0.557, +1.427] -> statistically_supported
```

Run the unit tests (CPU-only, ~5 s):

```bash
python -m unittest discover -s tests -v
```

## Key findings

| Question | Measured result | Artifact |
|---|---|---|
| Does low-budget screening create single-step neighbors? | Median `f_H1(T_b, E)` rises from **0.53%** (`b = 20`) to **16.9%** (`b = 500`, mean `κ = 10.1` 96-well plates) on RamR Split S1, even when static source overlap is only 1.50%. | `results/runs/R-V05_MANDATORY.json`, `R-THRESHOLD_ANALYSIS.json` |
| Does proximity reverse model rankings? | Controlling `d_H <= 1` and same-triplet density at `b = 500` drops target-only enrichment from **3.52× → 0.60×** and flips the winner to transfer (adapted `DiD = +1.38×` to `+2.15×`; fixed `b = 0` positive-slope `+2.92×`; BH-FDR `q ≤ 0.0006`). | `results/runs/R-V05_MANDATORY.json` |
| Does the flip replicate across held-out clusters? | Symmetric `d_H >= 2` filtering on both `T_S` and `T_b` reproduces distal transfer across 5 LOTO and 3 disjoint L2TO RamR splits. | `results/runs/R-V05_MANDATORY.json` |
| Where do selective RamR hits sit structurally? | **84.3%** (703/834) of all selective hits fall in the two direct ligand-contact triplets `135·138·139` (triplet-mean `3.6 Å`; `2.7 Å` Glu135 salt bridge) and `86·89·93` (triplet-mean `3.7 Å`) in `PDB 9DN8`. | `results/runs/R-STRUCT_S1.json` |
| Does this generalize beyond RamR? | Single-step proximity persists across 12 modal FLIP splits, 7 indel-complete AAV splits (`f_E1`), and 69 ProteinGym v1.3 multi-mutant assays; `f_H1 · Δρ` tracks headline inflation closely on random-CV (`MAE = 0.020`, `ρ = 0.80`) and FLIP (`MAE = 0.059`, `ρ = 0.72`; pooled `n = 30` `MAE = 0.039`, `ρ = 0.64`), while depth-1→multi splits show weak/negative inflation (`MAE = 0.044`, `ρ = 0.18`). | `results/runs/R-FLIP_EVAL.json`, `R-AAV_EDIT.json`, `R-PGYM_AUDIT.json`, `R-V05_RECOMMENDED.json` |

## How it works

```mermaid
flowchart LR
    A["1. Audit proximity<br/>5-bin d_min (T_S, T_b, T_S ∪ T_b)<br/>plate capacity κ = N_near / K"] --> B["2a. Local exploitation<br/>d_H ≤ 1 allowed;<br/>report κ & near hits"]
    A --> C["2b. Multi-step extrapolation<br/>enforce d_H ≥ 2 or stratify<br/>fixed-depth near vs far"]
    B --> D["3. Separate gains<br/>always include b = 0<br/>source-only reference"]
    C --> D
    D --> E["4. Verify rankings<br/>paired bootstrap CIs on<br/>near vs far margins"]
```

## CLI options

`tools/proximity_audit.py` works on any tabular DMS dataset with sequence, split, label, and optional model-prediction columns.

<details>
<summary><b>All CLI workflows and flags</b></summary>

| Workflow | Command |
|---|---|
| **Indel-complete Levenshtein (`f_E1`)** | `python tools/proximity_audit.py --data split.csv --metric edit --plate-size 96` |
| **Dynamic budget simulation (`T_S`, `T_b`, `T_S ∪ T_b`)** | `python tools/proximity_audit.py --train src.csv --pool pool.csv --test test.csv --budget-eval 500 --budget-seeds 50 --plate-size 96` |
| **Training-side `d ≥ 2` filter (unchanged test set)** | `python tools/proximity_audit.py --data split.csv --make-clean-split clean.csv --clean-mode filter_train` |
| **Machine-readable JSON report** | Add `--json-out audit.json` to any invocation |

</details>

## Reproduce experiments

All primary numbers in the manuscript are stored in 32 frozen JSON/CSV run artifacts under `results/runs/` with SHA-256 checksums in [`results/runs/SHA256SUMS.txt`](results/runs/SHA256SUMS.txt). Legacy Vietnamese status strings preserved verbatim inside archived runs (such as `R-NULL.json`) and regenerated split registries are translated in [`results/NOTES_EN.md`](results/NOTES_EN.md), and original development-tree provenance headers are preserved verbatim inside the archived JSONs. This public release ships the analysis pipeline scripts and archived summary artifacts; raw RamR DMS (Zenodo), FLIP, ProteinGym v1.3, and PDB structures are fetched from their upstream archives.

<details>
<summary><b>CPU analysis pipeline and optional GPU expansion</b></summary>

Install dependencies (optional LoRA GPU runs also require `peft`):

```bash
pip install -r requirements.txt
```

Verify archived artifact checksums:

```bash
(cd results/runs && sha256sum -c SHA256SUMS.txt)
```

External benchmark setup for full from-scratch reruns:
1. Place the Zenodo RamR file `Supplementary Data 1.DMS results.csv` under `data/` and run `python pipeline/build_labels.py` followed by `python pipeline/build_splits.py`.
2. Run `python pipeline/benchmark_leakage.py` to download FLIP `gb1_splits.zip` and `aav_splits.zip` into `results/benchmarks/`.
3. Download the ProteinGym v1.3 multi-mutant substitution archive from `https://proteingym.org/` to `results/benchmarks/proteingym_v1.3_multiples.zip` (needed for `proteingym_audit.py` and the ProteinGym task of `run_colab_gpu_m2.py`).

Key pipeline entry points (supporting artifacts `R-V04_MANDATORY.json`, `R-A_S1_per_seed.csv`, `R-BCD_S1_per_seed.csv`, `R-CURVE_S1.json`, `R-LEAKG_S1.json`, `R-GB1PROX.json`, and `budget_draws_S1.json` are pre-bundled under `results/runs/`):

```bash
python pipeline/run_v04_mandatory_experiments.py  # optional: regenerates R-V04_MANDATORY.json
python pipeline/run_v05_mandatory.py              # matched b=500 & b=100 counterfactuals, symmetric LOTO/L2TO
python pipeline/run_v05_audits.py                 # fixed-depth, reversal CIs, GB1 size control, mixture calibration, 50-seed selectivity
python pipeline/analyze_thresholds.py             # threshold-invariant prevalence across RamR, FLIP, AAV, ProteinGym v1.3
python pipeline/structural_mapping.py             # PDB 9DN8 ligand-distance geometry
```

Optional GPU runs (Colab L4/A100) for `ESM-2 650M` (AAV edit, ProteinGym v1.3) and validation-early-stopped `ESM-2 150M` LoRA-ES:

```bash
python pipeline/run_colab_gpu_m2.py --prepare-bundle colab_m2_bundle.tar.gz --dms-csv "/path/to/Supplementary Data 1.DMS results.csv"
python pipeline/run_colab_gpu_m2.py --run-gpu --bundle colab_m2_bundle.tar.gz --task all --out-dir out_gpu
```

</details>

## Repository layout

| Path | Description |
|---|---|
| [`tools/proximity_audit.py`](tools/proximity_audit.py) | Standalone CLI for exact distance profiles (5-bin Hamming / 3-tier edit), `f_H1`/`f_E1`, plate capacity `κ`, distance-stratified `Δρ`, paired bootstrap reversal CIs, and `--clean-mode filter_train` |
| [`examples/demo_splits.csv`](examples/demo_splits.csv) | Bundled 90-variant DMS split for immediate CLI verification |
| [`tests/test_proximity_audit.py`](tests/test_proximity_audit.py) | End-to-end CLI tests (Hamming `f_H1`, Levenshtein `f_E1`, plate capacity, reversals, `filter_train`) |
| [`pipeline/`](pipeline/) | Core RamR, FLIP, AAV, ProteinGym v1.3, structural-mapping, counterfactual, and optional GPU analysis scripts |
| [`results/runs/`](results/runs/) | 32 archived JSON/CSV run artifacts and [`SHA256SUMS.txt`](results/runs/SHA256SUMS.txt) |
| [`results/NOTES_EN.md`](results/NOTES_EN.md) | English glossary for legacy Vietnamese status strings in archived runs |
| [`requirements.txt`](requirements.txt) | Python package dependencies |

## Data and license

The RamR DMS dataset is publicly archived by its original authors on Zenodo and is not redistributed here; FLIP and ProteinGym v1.3 benchmarks are downloaded from their upstream archives. All code, CLI tools, and run artifacts in this repository are released under the [MIT License](LICENSE).

## Citation

If you use `tools/proximity_audit.py` or the artifacts in this repository, please cite via [`CITATION.cff`](CITATION.cff) or:

```bibtex
@misc{pham2026proximity,
  author       = {Pham, Tam K. and Bui, Ngan Yen N. and Le, Tung},
  title        = {Dynamic Train--Test Sequence Proximity in Low-Budget Protein Fitness Prediction},
  year         = {2026},
  howpublished = {\url{https://github.com/AI-WFox/protein-proximity-audit}}
}
```
