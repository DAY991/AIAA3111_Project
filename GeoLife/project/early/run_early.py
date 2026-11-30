"""Portable early GeoLife exploration; all fresh outputs stay under work/early.

From the repository root:
    python GeoLife/project/early/run_early.py eda --points /path/to/points.csv
    python GeoLife/project/early/run_early.py imbalance --raw-root /path/to/Data

Historical snapshots beside this script are never used as model predictions.
Commands write CSV/JSON/PNG only and do not replace the final A/B artifacts.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "work" / "early"
sys.path.insert(0, str(ROOT / "tools"))
from member_b_bootstrap import bootstrap_research

bootstrap_research(ROOT)
import numpy as np
import pandas as pd
from research import config, degradation, features, loader, model, segmentation

IMBALANCE_SETTINGS = [("rf", "none"), ("rf", "class_weight"), ("rf", "smote"),
                      ("xgb", "none"), ("xgb", "sample_weight"), ("xgb", "smote")]
SINGLE_FACTOR_CONDITIONS = [("clean", 0, 0), ("downsample_10s", 10, 0),
                            ("downsample_30s", 30, 0), ("downsample_60s", 60, 0),
                            ("noise_5m", 0, 5), ("noise_10m", 0, 10),
                            ("noise_20m", 0, 20), ("noise_50m", 0, 50)]


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _safe_json(value):
    if isinstance(value, dict):
        return {str(k): _safe_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_json(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(_safe_json(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def checked_output(value=None, command="run"):
    base = WORK.resolve()
    path = Path(value).expanduser().resolve() if value else base / command / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8])
    try:
        path.relative_to(base)
    except ValueError as error:
        raise ValueError("Early outputs must stay below GeoLife/work/early; final experiment folders are protected") from error
    if path.exists() and any(path.iterdir()):
        raise FileExistsError("Choose an empty output directory; early reruns never overwrite existing results")
    return path


def _require_optional(name, install_name=None):
    if importlib.util.find_spec(name) is None:
        raise ImportError(f"Missing optional dependency {name}; install {install_name or name} in the active Python environment")


def load_points(args):
    if args.points:
        source = args.points.resolve()
        points = pd.read_csv(source, dtype={"user_id": str, "traj_id": str}, parse_dates=["datetime"])
        provenance = {"kind": "points_csv", "file_name": source.name, "sha256": digest(source)}
    else:
        source = args.raw_root.resolve()
        points = loader.load_raw_geolife(source)
        provenance = {"kind": "official_raw_geolife", "directory_name": source.name,
                      "loader_sha256": digest(Path(loader.__file__))}
    required = {"user_id", "traj_id", "datetime", "x", "y", "label"}
    if not required <= set(points):
        raise ValueError(f"Point table is missing columns: {sorted(required - set(points))}")
    if args.users:
        chosen = [str(user).zfill(3) for user in args.users]
        points = points.loc[points["user_id"].isin(chosen)].reset_index(drop=True)
    if points.empty or not points["label"].isin(config.CLASSES).any():
        raise ValueError("No supported labelled points remain after input/user selection")
    if points["datetime"].isna().any() or not np.isfinite(points[["x", "y"]].to_numpy()).all():
        raise ValueError("Input contains missing timestamps or nonfinite coordinates")
    return points, provenance


def reference(points, window_sec):
    windows, frames = segmentation.segment_windows(points, window_sec=window_sec)
    valid = windows["usable"].to_numpy(dtype=bool)
    usable = windows.loc[valid].reset_index().copy()
    kept = [frame for frame, good in zip(frames, valid) if good]
    if not kept:
        raise ValueError("No usable windows; check window length, labels, point count and gaps")
    return windows, usable, kept


def statistical(frames):
    return features.build_core_a_matrix(frames).replace([np.inf, -np.inf], np.nan).fillna(0.0)


def survivor_masks(frames):
    masks = {0: np.ones(len(frames), dtype=bool)}
    for step in [10, 30, 60]:
        masks[step] = np.array([segmentation.usability(degradation.downsample_window(frame, step))[0]
                                for frame in frames], dtype=bool)
    return masks


def retention_rows(frames):
    masks = survivor_masks(frames)
    return pd.DataFrame([{"condition": name, "downsample_sec": ds, "noise_sigma_m": sigma,
                          "n_reference": len(frames), "n_usable": int(masks[ds].sum()),
                          "retention": float(masks[ds].mean()),
                          "status": "usable" if masks[ds].any() else "no_usable_windows"}
                         for name, ds, sigma in SINGLE_FACTOR_CONDITIONS])


def do_eda(points, args, output):
    all_windows, meta, frames = reference(points, args.window_sec)
    ordered = points.sort_values(["user_id", "traj_id", "datetime"])
    gaps = ordered.groupby(["user_id", "traj_id"])["datetime"].diff().dt.total_seconds().dropna()
    rows = [{"label": label, "n_points": int(points["label"].eq(label).sum())} for label in config.CLASSES]
    rows.append({"label": "excluded_or_unlabelled", "n_points": int(points["label"].isna().sum())})
    pd.DataFrame(rows).to_csv(output / "point_class_distribution.csv", index=False)
    retention_rows(frames).to_csv(output / "single_factor_retention.csv", index=False)
    summary = {"n_points": len(points), "n_users": points["user_id"].nunique(),
               "n_trajectories": points.groupby(["user_id", "traj_id"]).ngroups,
               "window_sec": args.window_sec, "n_windows": len(all_windows), "n_usable_windows": len(meta),
               "window_usable_fraction": len(meta) / len(all_windows),
               "gap_sec_mean": gaps.mean(), "gap_sec_median": gaps.median(), "gap_sec_p90": gaps.quantile(.9)}
    write_json(output / "eda_summary.json", summary)
    return summary


def do_pilot(points, args, output):
    users = sorted(points["user_id"].unique())[:args.pilot_users]
    _, meta, frames = reference(points.loc[points["user_id"].isin(users)], args.window_sec)
    good = survivor_masks(frames)[10]
    summary = {"user_ids": users, "n_users": len(users), "window_sec": args.window_sec,
               "n_reference": len(meta), "n_usable_after_10s": int(good.sum()), "retention": float(good.mean()),
               "threshold": .70, "passes_retention_gate": bool(good.mean() >= .70),
               "nominal_noise_sigma_m": 20,
               "eligibility_note": "Coordinate-only noise does not change timestamps; this checks the retention gate, not classifier performance."}
    write_json(output / "pilot.json", summary)
    return summary


def do_sweep(points, args, output):
    rows = []
    for span in [60, 90, 120, 150]:
        windows, frames = segmentation.segment_windows(points, window_sec=span)
        kept = [frame for frame, good in zip(frames, windows["usable"].to_numpy()) if good]
        n_good = sum(segmentation.usability(degradation.downsample_window(frame, 10))[0] for frame in kept)
        fraction = n_good / len(kept) if kept else np.nan
        rows.append({"window_sec": span, "n_windows": len(windows), "n_clean_usable": len(kept),
                     "clean_usable_fraction": len(kept) / len(windows) if len(windows) else np.nan,
                     "n_usable_after_10s": n_good, "retention_after_10s": fraction,
                     "passes_retention_gate": bool(fraction >= .70)})
    pd.DataFrame(rows).to_csv(output / "window_sweep.csv", index=False)
    return {"n_candidates": len(rows), "n_passing_candidates": sum(row["passes_retention_gate"] for row in rows)}


def metric_row(result, name, balancing, n, n_users, seconds):
    row = {"model": name, "balancing": balancing, "n_scored": n, "n_folds": n_users,
           "accuracy": result["accuracy"], "macro_f1": result["macro_f1"], "elapsed_seconds": seconds,
           "result_kind": "early_exploration_rerun", "status": "evaluated"}
    row.update({f"f1_{label}": result["per_class_f1"][label] for label in config.CLASSES})
    return row


def aggregate_diagnostics(y, prediction, name, balancing, condition="clean"):
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
    labels = list(range(len(config.CLASSES)))
    matrix = confusion_matrix(y, prediction, labels=labels)
    precision, recall, f1, support = precision_recall_fscore_support(y, prediction, labels=labels, zero_division=0)
    identity = {"model": name, "balancing": balancing, "condition": condition,
                "scope": "pooled_louo", "n_scored": len(y), "result_kind": "early_exploration_rerun"}
    counts = [{**identity, "true_label": truth, "predicted_label": pred, "count": int(matrix[i, j])}
              for i, truth in enumerate(config.CLASSES) for j, pred in enumerate(config.CLASSES)]
    classes = [{**identity, "label": label, "precision": precision[i], "recall": recall[i],
                "f1": f1[i], "support": int(support[i])} for i, label in enumerate(config.CLASSES)]
    return counts, classes


def classical_predictions(matrix, y, users, name, balancing, args):
    from sklearn.ensemble import RandomForestClassifier
    encoded = model._encode(y)
    prediction = np.empty(len(y), dtype=int)
    for user in sorted(users.unique()):
        test = users.eq(user).to_numpy()
        x_train, y_train = matrix.loc[~test], encoded[~test]
        if balancing == "smote":
            x_train, y_train = model._smote(x_train, y_train, args.seed)
        if name == "rf":
            estimator = RandomForestClassifier(n_estimators=args.n_estimators, random_state=args.seed,
                                               class_weight="balanced" if balancing == "class_weight" else None,
                                               n_jobs=args.threads)
            estimator.fit(x_train, y_train)
        else:
            from xgboost import XGBClassifier
            estimator = XGBClassifier(n_estimators=args.n_estimators, random_state=args.seed,
                                     n_jobs=args.threads, eval_metric="mlogloss", tree_method="hist")
            weight = model._sample_weight(y_train) if balancing == "sample_weight" else None
            estimator.fit(x_train, y_train, sample_weight=weight)
        prediction[test] = estimator.predict(matrix.loc[test]).astype(int)
    return encoded, prediction


def do_classical(points, args, output, imbalance=False):
    settings = IMBALANCE_SETTINGS if imbalance else [(name, "class_weight" if name == "rf" else "none") for name in args.models]
    if any(name == "xgb" for name, _ in settings):
        _require_optional("xgboost")
    if any(balance == "smote" for _, balance in settings):
        _require_optional("imblearn", "imbalanced-learn")
    _, meta, frames = reference(points, args.window_sec)
    y, users = meta["label"].astype(str), meta["user_id"].astype(str)
    if users.nunique() < 2:
        raise ValueError("LOUO needs at least two usable users")
    if any(name == "xgb" for name, _ in settings):
        for user in sorted(users.unique()):
            if set(y.loc[users != user]) != set(config.CLASSES):
                raise ValueError("XGBoost needs all five classes in every training fold; use more users or choose an RF-only baseline")
    matrix = statistical(frames)
    rows, confusion, classes = [], [], []
    for name, balancing in settings:
        start = time.perf_counter()
        print(f"LOUO {name}/{balancing}: {len(meta)} windows, {users.nunique()} users", flush=True)
        encoded, prediction = classical_predictions(matrix, y, users, name, balancing, args)
        result = model._metrics(encoded, prediction)
        rows.append(metric_row(result, name, balancing, len(meta), users.nunique(), time.perf_counter() - start))
        cm, detail = aggregate_diagnostics(encoded, prediction, name, balancing)
        confusion.extend(cm)
        classes.extend(detail)
    pd.DataFrame(rows).to_csv(output / ("imbalance_results.csv" if imbalance else "baseline_results.csv"), index=False)
    pd.DataFrame(confusion).to_csv(output / "confusion_counts.csv", index=False)
    pd.DataFrame(classes).to_csv(output / "class_metrics.csv", index=False)
    return {"n_evaluations": len(rows), "settings": settings, "n_reference": len(meta), "n_users": users.nunique()}


def train_sequence(name, clean, y, train, args):
    import torch
    from research.model_seq import CNNet, GRUNet, _class_weight, _train_one_fold
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device if args.device != "auto" else "cpu")
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)  # Before construction, unlike the old ad-hoc runner.
    net = (CNNet if name == "cnn" else GRUNet)(n_class=len(config.CLASSES)).to(device)
    xb, mask = clean
    net = _train_one_fold(net, torch.tensor(xb[train], device=device), torch.tensor(mask[train], device=device),
                          torch.tensor(y[train], dtype=torch.int64, device=device), _class_weight(y[train], len(config.CLASSES)),
                          epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed, device=device)
    return net, device


def predict_sequence(net, xb, mask, device, batch_size):
    import torch
    predictions = []
    net.eval()
    with torch.no_grad():
        for start in range(0, len(xb), batch_size):
            end = start + batch_size
            prediction = net(torch.tensor(xb[start:end], device=device), torch.tensor(mask[start:end], device=device)).argmax(1)
            predictions.append(prediction.cpu().numpy())
    return np.concatenate(predictions) if predictions else np.empty(0, dtype=int)


def do_sequence(points, args, output):
    _require_optional("torch")
    _, meta, frames = reference(points, args.window_sec)
    users, y = meta["user_id"].astype(str).to_numpy(), model._encode(meta["label"])
    if len(np.unique(users)) < 2:
        raise ValueError("LOUO needs at least two usable users")
    clean = features.build_core_b_sequences(frames, seq_len=args.seq_len)
    rows, confusion, classes = [], [], []
    for name in args.models:
        start = time.perf_counter()
        prediction = np.empty(len(meta), dtype=int)
        for user in sorted(np.unique(users)):
            test = users == user
            net, device = train_sequence(name, clean, y, ~test, args)
            prediction[test] = predict_sequence(net, clean[0][test], clean[1][test], device, args.batch_size)
        rows.append(metric_row(model._metrics(y, prediction), name, "class_weight", len(meta),
                               len(np.unique(users)), time.perf_counter() - start))
        cm, detail = aggregate_diagnostics(y, prediction, name, "class_weight")
        confusion.extend(cm)
        classes.extend(detail)
    pd.DataFrame(rows).to_csv(output / "sequence_results.csv", index=False)
    pd.DataFrame(confusion).to_csv(output / "confusion_counts.csv", index=False)
    pd.DataFrame(classes).to_csv(output / "class_metrics.csv", index=False)
    return {"n_evaluations": len(rows), "n_reference": len(meta), "n_users": len(np.unique(users))}


def do_robustness(points, args, output):
    if "gru" in args.models:
        _require_optional("torch")
    from sklearn.ensemble import RandomForestClassifier
    _, meta, frames = reference(points, args.window_sec)
    users, y = meta["user_id"].astype(str).to_numpy(), model._encode(meta["label"])
    unique = sorted(np.unique(users))
    if len(unique) < 2:
        raise ValueError("LOUO needs at least two usable users")
    masks = survivor_masks(frames)
    xa = statistical(frames).to_numpy(dtype=np.float32) if "rf" in args.models else None
    seq = features.build_core_b_sequences(frames, seq_len=args.seq_len) if "gru" in args.models else None
    predictions = {(name, condition): np.full(len(meta), -1, dtype=int)
                   for name in args.models for condition, _, _ in SINGLE_FACTOR_CONDITIONS}
    for user in unique:
        test = users == user
        rf = RandomForestClassifier(n_estimators=args.n_estimators, random_state=args.seed,
                                     class_weight="balanced", n_jobs=args.threads).fit(xa[~test], y[~test]) if xa is not None else None
        gru, device = train_sequence("gru", seq, y, ~test, args) if seq is not None else (None, None)
        for condition, ds, sigma in SINGLE_FACTOR_CONDITIONS:
            selected = np.flatnonzero(test & masks[ds])
            if not len(selected):
                continue
            # Preserve the old seed+global-reference-index noise realization while
            # processing only one user's condition at a time to bound memory.
            degraded = []
            for index in selected:
                frame = degradation.downsample_window(frames[index], ds) if ds else frames[index].copy()
                if sigma:
                    frame = degradation.add_noise_window(frame, sigma, seed=args.seed + int(index))
                degraded.append(frame)
            if rf is not None:
                predictions[("rf", condition)][selected] = rf.predict(statistical(degraded).to_numpy(dtype=np.float32))
            if gru is not None:
                xb, mask = features.build_core_b_sequences(degraded, seq_len=args.seq_len)
                predictions[("gru", condition)][selected] = predict_sequence(gru, xb, mask, device, args.batch_size)
        print(f"Single-factor clean-trained fold complete: held-out user {user}", flush=True)
    rows, confusion, classes = [], [], []
    for condition, ds, sigma in SINGLE_FACTOR_CONDITIONS:
        good = masks[ds]
        for name in args.models:
            if good.any():
                pred = predictions[(name, condition)][good]
                if (pred < 0).any():
                    raise ValueError("Missing held-out predictions")
                metrics = model._metrics(y[good], pred)
                cm, detail = aggregate_diagnostics(y[good], pred, name, "class_weight", condition)
                confusion.extend(cm)
                classes.extend(detail)
            else:
                metrics = {"accuracy": np.nan, "macro_f1": np.nan,
                           "per_class_f1": {label: np.nan for label in config.CLASSES}}
            row = metric_row(metrics, name, "class_weight", int(good.sum()), len(unique), np.nan)
            row.update(condition=condition, downsample_sec=ds, noise_sigma_m=sigma, n_reference=len(meta),
                       retention=float(good.mean()), status="evaluated" if good.any() else "no_usable_windows",
                       scoring_support="condition_specific_survivors", training_data="clean_only")
            rows.append(row)
    pd.DataFrame(rows).to_csv(output / "single_factor_robustness.csv", index=False)
    pd.DataFrame(confusion).to_csv(output / "confusion_counts.csv", index=False)
    pd.DataFrame(classes).to_csv(output / "class_metrics.csv", index=False)
    return {"n_evaluations": len(rows), "n_reference": len(meta), "n_users": len(unique),
            "comparability_note": "Conditions may retain different windows; cross-condition differences are not pure degradation effects."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ["eda", "pilot", "window-sweep", "baseline", "imbalance", "sequence", "robustness", "figures"]:
        child = commands.add_parser(command)
        source = child.add_mutually_exclusive_group(required=True)
        source.add_argument("--points", type=Path)
        source.add_argument("--raw-root", type=Path)
        child.add_argument("--users", nargs="+", help="Optional input-user subset; recorded as a subset rerun")
        child.add_argument("--output-dir", type=Path, help="Must be an empty directory below GeoLife/work/early")
        child.add_argument("--window-sec", type=int, default=config.WINDOW_SEC)
        child.add_argument("--seed", type=int, default=0)
        child.add_argument("--threads", type=int, default=8)
        child.add_argument("--n-estimators", type=int, default=300)
        child.add_argument("--epochs", type=int, default=15)
        child.add_argument("--batch-size", type=int, default=512)
        child.add_argument("--seq-len", type=int, default=128)
        child.add_argument("--lr", type=float, default=.001)
        child.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
        if command == "baseline":
            child.add_argument("--models", nargs="+", choices=["rf", "xgb"], default=["rf", "xgb"])
        elif command == "sequence":
            child.add_argument("--models", nargs="+", choices=["cnn", "gru"], default=["cnn", "gru"])
        elif command == "robustness":
            child.add_argument("--models", nargs="+", choices=["rf", "gru"], default=["rf", "gru"])
        elif command == "figures":
            child.add_argument("--results-dir", type=Path, help="An early run directory whose aggregate CSVs supply OOF plots")
            child.add_argument("--fit-exploratory", action="store_true", help="Explicitly fit all clean windows for exploratory Gini/t-SNE; not held-out evidence")
            child.add_argument("--models", nargs="+", choices=["rf", "gru"], default=["rf", "gru"], help="Models fitted only with --fit-exploratory")
            child.add_argument("--tsne-samples", type=int, default=2000)
        if command == "pilot":
            child.add_argument("--pilot-users", type=int, default=3)
    args = parser.parse_args(argv)
    if min(args.window_sec, args.threads, args.n_estimators, args.epochs, args.batch_size, args.seq_len) < 1 or args.seed < 0:
        parser.error("Lengths/counts must be positive and seed must be nonnegative")
    output = checked_output(args.output_dir, args.command)
    points, source = load_points(args)
    output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    record = {"schema_version": 1, "kind": "early_exploration_rerun", "is_final_a_b_result": False,
              "historical_snapshot_used_for_predictions": False, "command": args.command, "source": source,
              "n_input_points": len(points), "input_users": sorted(points["user_id"].unique()),
              "input_user_subset_requested": args.users is not None, "window_sec": args.window_sec,
              "parameters": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
                             if key not in ["points", "raw_root", "output_dir"]},
              "python_executable": sys.executable,
              "environment": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__},
              "started_at_utc": datetime.now(timezone.utc).isoformat(), "status": "running"}
    for package in ["scikit-learn", "xgboost", "imbalanced-learn", "torch"]:
        try:
            record["environment"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            record["environment"][package] = None
    write_json(output / "run.json", record)
    try:
        if args.command == "eda": result = do_eda(points, args, output)
        elif args.command == "pilot": result = do_pilot(points, args, output)
        elif args.command == "window-sweep": result = do_sweep(points, args, output)
        elif args.command in ["baseline", "imbalance"]: result = do_classical(points, args, output, args.command == "imbalance")
        elif args.command == "sequence": result = do_sequence(points, args, output)
        elif args.command == "figures":
            spec = importlib.util.spec_from_file_location("early_figures", Path(__file__).with_name("early_figures.py"))
            plotting = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(plotting)
            result = plotting.generate(points, args, output, reference, statistical, train_sequence)
        else: result = do_robustness(points, args, output)
        record.update(status="completed", summary=result)
    except Exception as error:
        record.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        raise
    finally:
        record.update(finished_at_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.perf_counter() - start)
        record["outputs"] = [path.name for path in sorted(output.iterdir()) if path.is_file()]
        write_json(output / "run.json", record)
    print(json.dumps({"status": "completed", "kind": record["kind"], "output_dir": str(output)}, ensure_ascii=True), flush=True)
    return output


if __name__ == "__main__":
    main()
