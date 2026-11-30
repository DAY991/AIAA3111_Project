"""Tiny regression checks for early-entry wiring, never project score evidence.

From the repository root:
    python -m unittest discover -s GeoLife/project/early -p test_run_early.py -v
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

SCRIPT = Path(__file__).with_name("run_early.py")
SPEC = importlib.util.spec_from_file_location("early_entry", SCRIPT)
early = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(early)


def toy_points():
    rows = []
    for user in ["001", "002", "003"]:
        for code, label in enumerate(early.config.CLASSES):
            for trip in range(3 if label == "walk" else 2):
                for point in range(24):
                    rows.append({"user_id": user, "traj_id": f"{label}_{trip}",
                                 "datetime": pd.Timestamp("2020-01-01") + pd.Timedelta(days=code * 4 + trip, seconds=5 * point),
                                 "x": point * (code + 1) * 5.0, "y": np.sin(point / 3) * (trip + 1), "label": label})
    return pd.DataFrame(rows)


class EarlyEntryTest(unittest.TestCase):
    def setUp(self):
        early.WORK.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=early.WORK)
        self.root = Path(self.temporary.name)
        self.points = self.root / "toy.csv"
        toy_points().to_csv(self.points, index=False)
        self.original_hash = early.digest(self.points)

    def tearDown(self):
        self.assertEqual(early.digest(self.points), self.original_hash)
        self.temporary.cleanup()

    def run_entry(self, command, *options, output_name=None):
        output = self.root / (output_name or command)
        with contextlib.redirect_stdout(io.StringIO()):
            returned = early.main([command, "--points", str(self.points), "--output-dir", str(output), *options])
        self.assertEqual(returned, output)
        record = json.loads((output / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(record["status"], "completed")
        self.assertFalse(record["is_final_a_b_result"])
        self.assertFalse(record["historical_snapshot_used_for_predictions"])
        self.assertTrue(all(path.suffix in [".csv", ".json", ".png"] for path in output.iterdir()))
        return output

    def test_output_protection(self):
        with self.assertRaisesRegex(ValueError, "final experiment folders are protected"):
            early.checked_output(early.ROOT / "现实关联" / "outputs")
        with self.assertRaisesRegex(FileExistsError, "never overwrite"):
            early.checked_output(self.root)

    def test_eda_pilot_and_window_sweep(self):
        output = self.run_entry("eda")
        summary = json.loads((output / "eda_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["n_users"], 3)
        self.assertEqual(summary["n_usable_windows"], 33)
        output = self.run_entry("pilot", "--window-sec", "60")
        self.assertFalse(json.loads((output / "pilot.json").read_text())["passes_retention_gate"])
        output = self.run_entry("window-sweep")
        sweep = pd.read_csv(output / "window_sweep.csv").set_index("window_sec")
        self.assertEqual(sweep.index.tolist(), [60, 90, 120, 150])
        self.assertEqual(sweep.loc[60, "retention_after_10s"], 0)
        self.assertEqual(sweep.loc[120, "retention_after_10s"], 1)

    def test_real_rf_xgboost_baselines(self):
        if importlib.util.find_spec("xgboost") is None:
            self.skipTest("Optional xgboost is absent")
        output = self.run_entry("baseline", "--n-estimators", "2")
        table = pd.read_csv(output / "baseline_results.csv")
        self.assertEqual(set(table["model"]), {"rf", "xgb"})
        self.assertTrue(table["n_folds"].eq(3).all())
        self.assertTrue(table["macro_f1"].between(0, 1).all())
        confusion = pd.read_csv(output / "confusion_counts.csv")
        self.assertEqual(len(confusion), 50)
        self.assertTrue(confusion.groupby("model")["count"].sum().eq(33).all())
        classes = pd.read_csv(output / "class_metrics.csv")
        self.assertTrue(classes[["precision", "recall", "f1"]].ge(0).all().all())

    def test_all_six_imbalance_settings_are_actually_evaluated(self):
        if any(importlib.util.find_spec(name) is None for name in ["xgboost", "imblearn"]):
            self.skipTest("Optional xgboost/imbalanced-learn is absent")
        output = self.run_entry("imbalance", "--n-estimators", "2")
        table = pd.read_csv(output / "imbalance_results.csv")
        self.assertEqual(list(table[["model", "balancing"]].itertuples(index=False, name=None)), early.IMBALANCE_SETTINGS)
        self.assertEqual(len(table), 6)
        self.assertTrue(table["macro_f1"].between(0, 1).all())

    def test_real_sequence_models_and_single_factor_rf(self):
        if importlib.util.find_spec("torch") is not None:
            output = self.run_entry("sequence", "--epochs", "1", "--batch-size", "16", "--threads", "1", "--device", "cpu")
            table = pd.read_csv(output / "sequence_results.csv")
            self.assertEqual(set(table["model"]), {"cnn", "gru"})
            self.assertTrue(table["macro_f1"].between(0, 1).all())
        output = self.run_entry("robustness", "--models", "rf", "--n-estimators", "2", "--threads", "1")
        table = pd.read_csv(output / "single_factor_robustness.csv")
        self.assertEqual(len(table), 8)
        stress = table["downsample_sec"].isin([30, 60])
        self.assertTrue(table.loc[stress, "macro_f1"].isna().all())
        self.assertTrue(table.loc[stress, "status"].eq("no_usable_windows").all())
        self.assertTrue(table.loc[~stress, "macro_f1"].between(0, 1).all())

    def test_oof_figures_and_explicit_exploratory_fit(self):
        if importlib.util.find_spec("matplotlib") is None:
            self.skipTest("Optional matplotlib is absent")
        baseline = self.run_entry("baseline", "--models", "rf", "--n-estimators", "2", "--threads", "1")
        output = self.run_entry("figures", "--results-dir", str(baseline), "--models", "rf")
        record = json.loads((output / "figures.json").read_text())
        self.assertFalse(record["exploratory_fit_explicitly_requested"])
        self.assertTrue((output / "confusion_rf_class_weight_clean.png").is_file())
        self.assertFalse((output / "tsne_representation.png").exists())
        models = ["rf", "gru"] if importlib.util.find_spec("torch") is not None else ["rf"]
        output = self.run_entry("figures", "--results-dir", str(baseline), "--fit-exploratory", "--models", *models,
                                "--n-estimators", "2", "--epochs", "1", "--batch-size", "16", "--threads", "1",
                                "--device", "cpu", "--tsne-samples", "20", output_name="figures-exploratory")
        record = json.loads((output / "figures.json").read_text())
        self.assertEqual(record["exploratory_fit"]["scope"], "in_sample_exploratory_not_louo")
        self.assertEqual(record["exploratory_fit"]["n_tsne_windows_per_condition"], 20)
        self.assertTrue((output / "tsne_representation.png").is_file())
        importance = pd.read_csv(output / "exploratory_gini_importance.csv")
        self.assertEqual(len(importance), 17)
        self.assertAlmostEqual(importance["gini_importance"].sum(), 1)

    def test_official_raw_input(self):
        raw = self.root / "Data"
        trajectory = raw / "001" / "Trajectory"
        trajectory.mkdir(parents=True)
        (raw / "001" / "labels.txt").write_text(
            "Start Time\tEnd Time\tTransportation Mode\n2008-01-01 00:00:00\t2008-01-01 00:02:00\ttaxi\n", encoding="utf-8")
        content = ["header"] * 6 + [f"39.9,116.3,0,100,0,2008-01-01,00:{5*i//60:02d}:{5*i%60:02d}" for i in range(24)]
        (trajectory / "20080101000000.plt").write_text("\n".join(content) + "\n", encoding="utf-8")
        output = self.root / "raw-eda"
        with contextlib.redirect_stdout(io.StringIO()):
            early.main(["eda", "--raw-root", str(raw), "--output-dir", str(output)])
        classes = pd.read_csv(output / "point_class_distribution.csv").set_index("label")
        self.assertEqual(classes.loc["car", "n_points"], 24)

    def test_historical_exports_have_provenance_and_unchanged_figures(self):
        history = SCRIPT.parent / "historical"
        manifest = json.loads((history / "historical_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["source_reports_count"], 9)
        self.assertEqual(manifest["source_figure_count"], 8)
        self.assertIn("in-sample", manifest["tsne_scope"])
        for report in manifest["reports"]:
            for entry in report["converted_outputs"]:
                path = history / entry["path"]
                self.assertEqual(early.digest(path), entry["sha256"])
                table = pd.read_csv(path, keep_default_na=False)
                self.assertEqual(len(table), entry["n_rows"])
                self.assertTrue(table["historical_snapshot"].astype(str).str.lower().eq("true").all())
        for entry in manifest["figures"]:
            self.assertEqual(early.digest(history / entry["file"]), entry["sha256"])
        self.assertFalse(any(path.suffix.lower() in [".md", ".pdf", ".docx"] for path in SCRIPT.parent.rglob("*")))


if __name__ == "__main__":
    unittest.main()
