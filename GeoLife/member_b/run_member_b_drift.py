"""Compute paired RF feature drift from a selected complete A result directory."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_A_RESULTS = ROOT / "现实关联" / "outputs"
DEFAULT_OUTPUT = ROOT / "work" / "reproduced_b"
sys.path.insert(0, str(ROOT / "tools"))
from member_b_bootstrap import bootstrap_research

bootstrap_research(ROOT)
import numpy as np
import pandas as pd
from research import features
from research.deployment_grid import Windows
from research.deployment_protocol import config_digest, degrade_window, iter_conditions, load_config, window_quality

GROUPS = {
    "speed": ["mean_speed", "std_speed", "max_speed", "median_speed", "q25_speed", "q75_speed"],
    "acceleration": ["mean_acc", "std_acc", "max_acc"],
    "heading_change": ["mean_heading", "sum_heading", "std_heading"],
    "distance": ["path_length"],
    "sampling_time": ["duration", "n_points", "mean_gap"],
    "stop_ratio": ["stop_ratio"],
}
NAMES = ("ds0_n0", "ds10_n0", "ds0_n20", "ds10_n20")


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def identity_digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a-results", type=Path, default=DEFAULT_A_RESULTS,
                        help="Complete A results with evaluation_summary, handoff, inventory and grid CSV")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT,
                        help="New B CSV/JSON outputs; defaults to ignored work/reproduced_b")
    args = parser.parse_args(argv)
    args.a_results, args.output_dir = args.a_results.expanduser().resolve(), args.output_dir.expanduser().resolve()
    return args


def load_a_context(a_results: Path) -> dict:
    """Bind one A run and its inventory to the exact packed inputs used by Windows.

    Only packed/reference/support inputs are required, not raw points or GRU
    arrays. Config compatibility uses its parsed hash, tolerating Git newlines.
    """
    a_results = a_results.resolve()
    paths = {name: a_results / filename for name, filename in {
        "summary": "evaluation_summary.json", "handoff": "member_a_handoff.json",
        "inventory": "member_a_fold_inventory.csv", "grid": "grid_results.csv"}.items()}
    summary, handoff = read_json(paths["summary"]), read_json(paths["handoff"])
    run = summary.get("run_sha256", "")
    if not re.fullmatch(r"[0-9a-f]{64}", str(run)):
        raise ValueError("A evaluation summary has an invalid run identity")
    if (summary.get("scope") != "full_louo" or summary.get("all_conditions_complete") is not True
            or summary.get("smoke_overrides") is not False or handoff.get("run_sha256") != run
            or handoff.get("scope") != "full_louo" or handoff.get("all_conditions_complete") is not True):
        raise ValueError("A results/handoff must describe the same complete non-smoke full LOUO run")
    cfg = load_config(ROOT / "现实关联" / "degradation_config.yaml")
    if handoff["config"]["parsed_sha256"] != config_digest(cfg):
        raise ValueError("Selected A run differs from the frozen degradation configuration")
    inventory_hash = digest(paths["inventory"])
    if inventory_hash != handoff["member_b_interface"]["model_inventory"]["sha256"]:
        raise ValueError("Selected A inventory does not match its handoff hash")
    inventory = pd.read_csv(paths["inventory"], dtype={"test_user": str}).set_index("test_user")
    users = sorted(inventory.index.tolist())
    if (not inventory.index.is_unique or len(users) != 54 or not inventory["run_sha256"].eq(run).all()
            or sorted(summary["completed_users"]) != users or sorted(summary["all_users"]) != users
            or summary["n_reference"] != 90120):
        raise ValueError("Selected A inventory/fold identities differ from the 54-fold reference")
    run_dir = ROOT / "project" / "artifacts" / "member_a" / f"run_{run[:16]}"
    run_path = run_dir / "run_manifest.json"
    if digest(run_path) != handoff["source_artifacts"]["run_manifest"]["sha256"]:
        raise ValueError("Selected A run manifest hash differs from the handoff")
    run_manifest = read_json(run_path)
    if run_manifest["run_sha256"] != run or run_manifest["preparation_fingerprint"] != handoff["preparation_fingerprint"]:
        raise ValueError("Selected A run manifest identity differs from the handoff")
    input_hashes = {name: digest(path) for name, path in paths.items()}
    input_hashes["run_manifest"] = digest(run_path)
    input_paths = {
        "manifest": resolve_path(cfg["data"]["reference_manifest"]),
        "windows": ROOT / "project" / "artifacts" / "member_a" / "windows.npz",
        "support": ROOT / "project" / "artifacts" / "member_a" / "support.npz",
    }
    for name, path in input_paths.items():
        reference = handoff["inputs"][name]
        actual_hash = digest(path)
        if resolve_path(reference["path"]) != path.resolve() or actual_hash != reference["sha256"]:
            raise ValueError(f"Packed A input path/hash mismatch: {name}")
        input_hashes[name] = actual_hash
    if input_hashes["grid"] != handoff["source_artifacts"]["grid_results"]["sha256"]:
        raise ValueError("Selected A grid does not match its handoff hash")
    grid = pd.read_csv(paths["grid"])
    if not grid["run_sha256"].eq(run).all() or not grid["scope"].eq("full_louo").all():
        raise ValueError("Selected A grid contains another run or partial results")
    primary = grid.loc[grid["cohort"].eq("common") & grid["noise_seed"].eq(0)
                       & grid["condition"].isin(NAMES)].set_index("condition")
    if (len(primary) != 4 or not primary.index.is_unique or set(primary.index) != set(NAMES)
            or not primary["n_scored"].eq(71941).all()):
        raise ValueError("Selected A grid lacks the four complete common-support baselines")
    for name in ["deployment_protocol.py", "degradation.py", "features.py"]:
        input_hashes[name] = digest(ROOT / "project" / "research" / name)
    return {"run": run, "config": cfg, "run_dir": run_dir, "inventory": inventory,
            "a_results": a_results, "input_hashes": input_hashes,
            "baseline_scores": primary["rf_macro_f1"].to_dict()}


def validate_data(data, context):
    indices = np.flatnonzero(data.support["common"])
    if (len(data.meta) != 90120 or data.meta["user_id"].nunique() != 54 or len(indices) != 71941
            or data.meta.iloc[indices]["user_id"].nunique() != 48
            or sorted(data.meta["user_id"].unique()) != sorted(context["inventory"].index)):
        raise ValueError("Expected 54 reference users / 48 common users / 71,941 common windows")
    if len(features.CORE_A_FEATURES) != 17 or sorted(sum(GROUPS.values(), [])) != sorted(features.CORE_A_FEATURES):
        raise ValueError("Frozen groups do not match CORE_A_FEATURES")
    return indices


def main(argv=None) -> None:
    args = parse_args(argv)
    context = load_a_context(args.a_results)
    cfg = context["config"]
    data = Windows(cfg)
    indices = validate_data(data, context)
    columns = features.CORE_A_FEATURES
    conditions = {c.name: c for c in iter_conditions(cfg) if c.name in NAMES}
    values = {name: np.empty((len(indices), len(columns)), dtype=np.float64) for name in NAMES}
    for position, index in enumerate(indices):
        window_id = int(data.meta.iloc[index]["window_id"])
        clean = data.frame(int(index))
        for name in NAMES:
            window = degrade_window(clean, conditions[name], noise_seed=0, window_id=window_id)
            if not window_quality(window, cfg)["usable"]:
                raise ValueError(f"Common window became unusable: {window_id}, {name}")
            row = features.window_statistical_features(window)
            values[name][position] = [row[col] for col in columns]
        if (position + 1) % 10000 == 0:
            print(f"Processed {position + 1}/{len(indices)} common windows", flush=True)
    for name in NAMES:
        values[name] = np.nan_to_num(values[name], nan=0.0, posinf=0.0, neginf=0.0)

    feature_to_group = {column: group for group, members in GROUPS.items() for column in members}
    summary = []
    for name in NAMES:
        difference = values[name] - values["ds0_n0"]
        for j, column in enumerate(columns):
            delta = difference[:, j]
            absolute = np.abs(delta)
            summary.append({"condition": name, "feature_group": feature_to_group[column], "feature": column,
                            "n_windows": len(indices), "median_clean": np.median(values["ds0_n0"][:, j]),
                            "median_degraded": np.median(values[name][:, j]), "median_paired_difference": np.median(delta),
                            "median_absolute_paired_difference": np.median(absolute),
                            "q25_absolute_paired_difference": np.quantile(absolute, .25),
                            "q75_absolute_paired_difference": np.quantile(absolute, .75)})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).to_csv(args.output_dir / "feature_drift_by_feature.csv", index=False)
    group_rows = []
    for (condition, group), block in pd.DataFrame(summary).groupby(["condition", "feature_group"], sort=False):
        group_rows.append({"condition": condition, "feature_group": group, "n_windows": len(indices),
                           "feature_median_absolute_changes": "; ".join(f"{r.feature}={r.median_absolute_paired_difference}" for r in block.itertuples()),
                           "aggregation_note": "Original feature units retained; no cross-unit sum"})
    pd.DataFrame(group_rows).to_csv(args.output_dir / "feature_drift_by_group.csv", index=False)
    meta = data.meta.iloc[indices].reset_index(drop=True)
    breakdown = []
    for name in NAMES[1:]:
        absdiff = np.abs(values[name] - values["ds0_n0"])
        for dimension in ("label", "user_id"):
            for value, loc in meta.groupby(dimension, sort=True).indices.items():
                for j, column in enumerate(columns):
                    breakdown.append({"condition": name, "dimension": dimension, "value": value, "feature": column,
                                      "n_windows": len(loc), "median_absolute_paired_difference": np.median(absdiff[loc, j])})
    pd.DataFrame(breakdown).to_csv(args.output_dir / "feature_drift_by_class_user.csv", index=False)
    record = {"status": "feature_drift_complete_permutation_pending_rf_models", "run_hash": context["run"],
              "a_results": str(args.a_results), "cohort": "common", "noise_seed": 0,
              "n_windows": len(indices), "n_users": 48,
              "participating_users": sorted(meta["user_id"].astype(str).unique().tolist()),
              "feature_groups_version": "v1.0.0", "feature_groups": GROUPS, "feature_order": columns,
              "conditions": list(NAMES), "input_sha256": context["input_hashes"],
              "nonfinite_rule": "replace NaN and +/-Infinity with 0.0 as in A's _extract",
              "permutation_repeats_planned": 10, "permutation_seed_planned": 20261112, "permutation_executed": False}
    (args.output_dir / "member_b_analysis_manifest.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote feature drift CSV/JSON for A run {context['run']}", flush=True)


if __name__ == "__main__":
    main()
