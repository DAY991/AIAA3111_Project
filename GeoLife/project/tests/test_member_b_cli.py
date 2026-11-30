"""Small B CLI/source-selection tests; no trajectories, models or PI execution."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "member_b"))
import run_member_b_drift as drift
import run_member_b_permutation as perm


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def a_fixture(root, run):
    results = root / "chosen_a"
    users = [f"{i:03d}" for i in range(54)]
    results.mkdir(parents=True)
    cfg = {"data": {"reference_manifest": "现实关联/artifacts/reference_manifest.csv"}}
    run_path = root / "project/artifacts/member_a" / f"run_{run[:16]}" / "run_manifest.json"
    write_json(run_path, {"run_sha256": run, "preparation_fingerprint": "fixture"})
    inputs = {}
    for key, filename in [("manifest", cfg["data"]["reference_manifest"]),
                          ("windows", "project/artifacts/member_a/windows.npz"),
                          ("support", "project/artifacts/member_a/support.npz")]:
        path = root / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture-only-not-loaded")
        inputs[key] = {"path": filename, "sha256": checksum(path)}
    for name in ["deployment_protocol.py", "degradation.py", "features.py"]:
        path = root / "project/research" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# fixture code identity only\n", encoding="utf-8")
    pd.DataFrame({"test_user": users, "run_sha256": run}).to_csv(results / "member_a_fold_inventory.csv", index=False)
    pd.DataFrame([{"condition": name, "run_sha256": run, "scope": "full_louo", "cohort": "common",
                   "noise_seed": 0, "n_scored": 71941, "rf_macro_f1": 0.5} for name in drift.NAMES]).to_csv(results / "grid_results.csv", index=False)
    write_json(results / "evaluation_summary.json", {"run_sha256": run, "scope": "full_louo",
               "all_conditions_complete": True, "smoke_overrides": False, "completed_users": users,
               "all_users": users, "n_reference": 90120})
    write_json(results / "member_a_handoff.json", {"run_sha256": run, "scope": "full_louo",
               "all_conditions_complete": True, "preparation_fingerprint": "fixture", "inputs": inputs,
               "config": {"parsed_sha256": drift.config_digest(cfg)},
               "member_b_interface": {"model_inventory": {"sha256": checksum(results / "member_a_fold_inventory.csv")}},
               "source_artifacts": {"run_manifest": {"sha256": checksum(run_path)},
                                    "grid_results": {"sha256": checksum(results / "grid_results.csv")}}})
    return results, cfg


class MemberBCliTests(unittest.TestCase):
    def test_help_needs_no_data_and_cli_has_safe_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            for script in ["run_member_b_drift.py", "run_member_b_permutation.py"]:
                result = subprocess.run([sys.executable, str(ROOT / "member_b" / script), "--help"],
                                        cwd=tmp, capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("--a-results", result.stdout)
                self.assertIn("--output-dir", result.stdout)
            args = drift.parse_args(["--a-results", str(Path(tmp) / "a"), "--output-dir", str(Path(tmp) / "b")])
            self.assertEqual(args.a_results, Path(tmp) / "a")
            self.assertEqual(args.output_dir, Path(tmp) / "b")
            self.assertEqual(drift.parse_args([]).output_dir, ROOT / "work/reproduced_b")
            self.assertFalse((Path(tmp) / "a").exists())
            self.assertFalse((Path(tmp) / "b").exists())

    def test_selected_a_directory_drives_run_and_rejects_mixed_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = "b" * 64
            results, cfg = a_fixture(root, run)
            # A different archive exists at the historical default. It must not
            # supply the run ID for explicitly selected results.
            write_json(root / "现实关联/outputs/evaluation_summary.json", {"run_sha256": "a" * 64})
            with patch.object(drift, "ROOT", root), patch.object(drift, "load_config", return_value=cfg):
                context = drift.load_a_context(results)
                self.assertEqual(context["run"], run)
                self.assertEqual(context["run_dir"].name, "run_" + run[:16])
                handoff = json.loads((results / "member_a_handoff.json").read_text(encoding="utf-8"))
                handoff["run_sha256"] = "a" * 64
                write_json(results / "member_a_handoff.json", handoff)
                with self.assertRaisesRegex(ValueError, "same complete"):
                    drift.load_a_context(results)

    def test_cache_isolated_by_run_model_input_and_requires_embedded_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            context = {"run": "b" * 64, "input_hashes": {"inventory": "one-model-inventory"}}
            first = perm.analysis_identity(context)
            other = copy.deepcopy(context)
            other["input_hashes"]["inventory"] = "another-model-inventory"
            with patch.object(perm, "ROOT", Path(tmp)):
                self.assertNotEqual(perm.cache_directory(context, first), perm.cache_directory(other, perm.analysis_identity(other)))
                other["run"] = "c" * 64
                self.assertNotEqual(perm.cache_directory(context, first), perm.cache_directory(other, perm.analysis_identity(other)))
            target = Path(tmp) / "fold_010.npz"
            ids, labels = np.array([1, 2]), np.array(["walk", "car"])
            baseline = np.zeros((4, 2), dtype=np.uint8)
            pred = np.zeros((4, 6, 10, 2), dtype=np.uint8)
            identity = {"analysis": first, "fold": {"rf_sha256": "new-model"}}
            np.savez_compressed(target, ids=ids, labels=labels, baseline=baseline, predictions=pred)
            self.assertFalse(perm.valid_cache(target, identity, ids, labels, baseline))
            np.savez_compressed(target, ids=ids, labels=labels, baseline=baseline, predictions=pred,
                                cache_identity=np.array(json.dumps(identity)))
            self.assertTrue(perm.valid_cache(target, identity, ids, labels, baseline))
            changed = copy.deepcopy(identity)
            changed["fold"]["rf_sha256"] = "different-model"
            self.assertFalse(perm.valid_cache(target, changed, ids, labels, baseline))


if __name__ == "__main__":
    unittest.main()
