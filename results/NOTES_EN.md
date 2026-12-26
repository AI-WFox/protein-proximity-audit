# Vietnamese strings in archived run artifacts (English glossary)

The 32 pre-bundled JSON/CSV artifacts under `results/runs/` are checksum-verified in `results/runs/SHA256SUMS.txt`. Five of those archived files retain legacy Vietnamese status or note literals produced by early pipeline scripts; editing them in place would invalidate the original SHA-256 digests. Every legacy Vietnamese string occurring in the pre-bundled artifacts is translated verbatim below, followed by strings produced only when regenerating optional intermediate artifacts from the upstream Zenodo DMS archive.

---

## 1. Pre-bundled tracked artifacts (`results/runs/`)

### `results/runs/R-BCD_S1_per_seed.csv`

- `(i) hieu chinh affine` — (i) affine recalibration: source model predictions rescaled by a 1D affine map fitted on the target budget.
- `(ii) huan luyen tiep max_iter=30` — (ii) continued training (`max_iter=30`): target-only HistGB(30) fallback selected by inner cross-validation.
- `khong giam sat (ngan sach 0): du doan tho, khong hieu chinh` — unsupervised (`b = 0`): raw source-only predictions without target recalibration.

### `results/runs/R-NULL.json`

- `khong ket luan duoc` — inconclusive (95% paired *t* interval covers zero).
- `one-hot TUONG DOI VOI WT, 21 ky tu, cot alignment-voi-WT; HistGB dung ma hoa thu tu phan loai 194 cot vi sklearn khong nhan ma tran thua — xem pipeline/arms.py quyet dinh cai dat (III)` — wild-type-relative 21-character one-hot encoding on WT-aligned columns; HistGB uses a 194-column ordinal categorical encoding because scikit-learn HistGB requires dense arrays (see `pipeline/arms.py`).
- `power_simulation_results.csv · cot type1_at_ratio1 · 20.000 lan lap` — `power_simulation_results.csv`, column `type1_at_ratio1`, 20,000 Monte Carlo iterations.

### `results/runs/R-LEAKG_S1.json`

- `§P11: ro khi >5% bien the test co Hamming <= 1 toi train` — operational proximity flag: triggered when >5% of test variants lie within Hamming distance `<= 1` of any training variant.

### `results/runs/R-MECHPLM_S1.json`

- `khong ket luan duoc` — inconclusive (95% paired *t* interval covers zero).
- `thua co y nghia` — significant decrease (95% paired *t* upper bound `< 0`).

### `results/runs/budget_draws_S1.json`

- `§P5 — cung mot bo draw dung lai cho moi arm` — identical paired budget draws reused across every model arm.

---

## 2. Optional regenerable intermediate artifacts

Running `pipeline/build_labels.py`, `pipeline/build_splits.py`, `pipeline/run_arm_a.py`, `pipeline/run_arms_bcd.py`, or `pipeline/run_s5.py` locally against the upstream Zenodo RamR DMS CSV writes intermediate JSON/CSV files that preserve legacy schema keys for hash compatibility:

- `bien` / `sai_so` / `dai_dong` / `cong_counts` / `cong_hill_invert` / `khong_yeu_cau` (`results/label_sensitivity_v2.csv`) — selectivity-margin, error-cut, dynamic-range, read-count gate, inverted-Hill gate, and "not required" axes of the label sensitivity grid.
- `thang` / `thua co y nghia` / `khong ket luan duoc` (`pipeline/arms.py`) — paired *t*-interval outcome codes: win (`lo > 0`), significant loss (`hi < 0`), inconclusive (interval covers 0).
- `KHONG AP DUNG` / `KHANG DINH` / `THAM DO` / `CHUA CHAY` / `KHONG CHAY DUOC` / `da chay` (`build_splits.py`, `run_arms_bcd.py`, `run_s5.py`) — not applicable, primary/confirmatory, exploratory, not run in offline script, not runnable (`< 96` test positives), and completed.
- `§P5 hach toan chi phi: ...` (`run_arm_a.py`) — cost accounting note: target-only Arm A uses only the target budget labels and 0 source labels.
- `§P6 muc 2 — compute NGUON ...` (`run_arms_bcd.py`) — source pre-training compute is reported separately rather than compute-matched against target-only adaptation.
