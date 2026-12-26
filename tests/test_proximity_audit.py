#!/usr/bin/env python3
"""
Unit and end-to-end CLI tests for tools/proximity_audit.py (CPU-only, <5s).

Run with:
    python -m unittest discover -s tests -v
or (if pytest is installed):
    pytest -v
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
CLI = ROOT / "tools" / "proximity_audit.py"
DEMO_CSV = ROOT / "examples" / "demo_splits.csv"


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(CLI), *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )


class TestProximityAuditCLI(unittest.TestCase):
    def test_demo_split_distance_bins_and_reversal(self) -> None:
        """End-to-end audit on examples/demo_splits.csv checks 5-bin d_min, kappa, and ranking reversal."""
        with tempfile.TemporaryDirectory() as td:
            out_json = pathlib.Path(td) / "report.json"
            proc = _run_cli(
                "--data", str(DEMO_CSV),
                "--split-col", "split",
                "--train-val", "train",
                "--test-val", "test",
                "--seq-col", "sequence",
                "--label-col", "target",
                "--pred-col", "model_ridge",
                "--pred-col", "model_tree",
                "--plate-size", "96",
                "--bootstrap", "200",
                "--seed", "0",
                "--json-out", str(out_json),
            )
            self.assertEqual(proc.returncode, 0)
            rep = json.loads(out_json.read_text(encoding="utf-8"))

            self.assertEqual(rep["n_train"], 40)
            self.assertEqual(rep["n_test"], 50)
            self.assertEqual(rep["metric"], "hamming")
            # Demo split contains exactly 25 d_H=1 near variants and 25 d_H>=3 far variants
            self.assertEqual(rep["n_exact_d0"], 0)
            self.assertEqual(rep["n_d1"], 25)
            self.assertAlmostEqual(rep["near_pct"], 50.0, places=2)
            self.assertAlmostEqual(rep["kappa"], 25.0 / 96.0, places=4)
            bins = rep["distance_bins"]
            self.assertEqual(bins["d0"] + bins["d1"] + bins["d2"] + bins["d3"] + bins["d_ge4"], 50)

            # Tree excels on near (d_H<=1) while Ridge excels on far (d_H>=2)
            rs = rep["ranking_summary"]
            self.assertEqual(rs["winner_near"], "model_tree")
            self.assertEqual(rs["winner_far"], "model_ridge")
            self.assertTrue(rs["near_vs_far_winner_flip"])
            self.assertEqual(rs["reversal_classification"], "statistically_supported")

    def test_edit_distance_indels(self) -> None:
        """Levenshtein f_E1 detects 1-insertion and 1-deletion neighbors alongside 1-substitutions."""
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            df = pd.DataFrame([
                {"sequence": "ACDEFGHIKL", "split": "train", "target": 1.0},
                {"sequence": "ACDEFGHIKL", "split": "test", "target": 1.0},   # d=0 exact
                {"sequence": "ACDEFGHIKA", "split": "test", "target": 0.9},   # d=1 sub
                {"sequence": "ACDEFGHIK",  "split": "test", "target": 0.8},   # d=1 del
                {"sequence": "ACDEFGHIKLM","split": "test", "target": 0.7},   # d=1 ins
                {"sequence": "ZZZZZGHIKL", "split": "test", "target": 0.1},   # d>=2 far
            ])
            csv_p = tdp / "indel.csv"
            out_json = tdp / "indel_report.json"
            df.to_csv(csv_p, index=False)

            _run_cli(
                "--data", str(csv_p),
                "--split-col", "split",
                "--train-val", "train",
                "--test-val", "test",
                "--metric", "edit",
                "--json-out", str(out_json),
            )
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(rep["metric"], "edit")
            self.assertEqual(rep["n_exact_d0"], 1)
            self.assertEqual(rep["n_d1"], 3)
            self.assertEqual(rep["n_far"], 1)
            self.assertAlmostEqual(rep["near_pct"], 80.0, places=2)

    def test_filter_train_preserves_test_set_at_zero_proximity(self) -> None:
        """--clean-mode filter_train removes d<=1 training neighbors while keeping test unchanged."""
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            clean_csv = tdp / "clean.csv"
            out_json = tdp / "clean_report.json"
            _run_cli(
                "--data", str(DEMO_CSV),
                "--split-col", "split",
                "--train-val", "train",
                "--test-val", "test",
                "--make-clean-split", str(clean_csv),
                "--clean-mode", "filter_train",
                "--json-out", str(out_json),
            )
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            cs = rep["clean_split"]
            self.assertEqual(cs["n_test_unchanged"], 50)
            self.assertAlmostEqual(cs["verified_near_pct_after"], 0.0, places=4)
            self.assertGreater(cs["n_train_dropped_near"], 0)
            self.assertTrue(clean_csv.exists())

    def test_three_model_nonwinner_flip_does_not_contradict_top1(self) -> None:
        """With 3 models where model A wins everywhere, a B-vs-C flip must not mark top-1 as supported."""
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            df = pd.read_csv(DEMO_CSV)
            df["model_best"] = df["target"]
            csv_p = tdp / "three_models.csv"
            out_json = tdp / "three_report.json"
            df.to_csv(csv_p, index=False)

            _run_cli(
                "--data", str(csv_p),
                "--pred-col", "model_best",
                "--pred-col", "model_ridge",
                "--pred-col", "model_tree",
                "--bootstrap", "100",
                "--seed", "0",
                "--json-out", str(out_json),
            )
            rs = json.loads(out_json.read_text(encoding="utf-8"))["ranking_summary"]
            self.assertEqual(rs["winner_overall"], "model_best")
            self.assertEqual(rs["winner_near"], "model_best")
            self.assertEqual(rs["winner_far"], "model_best")
            self.assertFalse(rs["any_reversal"])
            self.assertEqual(rs["reversal_classification"], "no_reversal")
            self.assertTrue(rs["any_pairwise_supported_reversal"])

    def test_budget_eval_without_pool_monotonic_and_nan_safe(self) -> None:
        """--budget-eval without --pool keeps kappa(T_S) <= kappa(T_S U T_b); NaN labels are masked."""
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            df = pd.read_csv(DEMO_CSV)
            df["target"] = df["target"].astype(float)
            first_test_idx = df.index[df["split"] == "test"][0]
            df.loc[first_test_idx, "target"] = float("nan")
            csv_p = tdp / "nan_demo.csv"
            out_json = tdp / "budget_report.json"
            df.to_csv(csv_p, index=False)

            _run_cli(
                "--data", str(csv_p),
                "--pred-col", "model_ridge",
                "--budget-eval", "20",
                "--budget-seeds", "10",
                "--plate-size", "10",
                "--bootstrap", "50",
                "--seed", "0",
                "--json-out", str(out_json),
            )
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertIsNotNone(rep["models"]["model_ridge"]["rho_overall"])
            self.assertEqual(rep["models"]["model_ridge"]["n_dropped_nonfinite"], 1)
            dyn = rep["dynamic_budget"]
            self.assertLessEqual(dyn["source_T_S"]["kappa"], dyn["union_T_S_U_T_b"]["mean_kappa"] + 1e-9)

    def test_pool_indel_auto_metric_and_single_component_cluster_split_reject(self) -> None:
        """--metric auto inspects --pool lengths, and single-component cluster_split exits cleanly."""
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            tr = pd.DataFrame([{"sequence": "AAAA", "target": 0.0}])
            te = pd.DataFrame([{"sequence": "TTTT", "target": 1.0}, {"sequence": "TTTG", "target": 1.0}])
            pool = pd.DataFrame([{"sequence": "TTT", "target": 1.0}])
            tr_p, te_p, po_p = tdp / "tr.csv", tdp / "te.csv", tdp / "po.csv"
            tr.to_csv(tr_p, index=False); te.to_csv(te_p, index=False); pool.to_csv(po_p, index=False)
            out_json = tdp / "pool_indel.json"

            _run_cli(
                "--train", str(tr_p), "--test", str(te_p), "--pool", str(po_p),
                "--metric", "auto", "--budget-eval", "1", "--budget-seeds", "3",
                "--json-out", str(out_json),
            )
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(rep["metric"], "edit")
            self.assertGreater(rep["dynamic_budget"]["target_T_b"]["mean_near_pct"], 0.0)

            proc = subprocess.run(
                [sys.executable, str(CLI), "--data", str(te_p),
                 "--make-clean-split", str(tdp / "cs.csv"), "--clean-mode", "cluster_split"],
                cwd=str(ROOT), capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(proc.returncode, 0)


if __name__ == "__main__":
    unittest.main()
