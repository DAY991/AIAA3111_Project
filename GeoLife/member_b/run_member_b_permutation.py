"""Run within-user grouped RF permutation using a selected complete A run."""
from __future__ import annotations

import gc
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_member_b_drift import (ROOT, GROUPS, NAMES, Windows, features, degrade_window,
                                iter_conditions, window_quality, parse_args,
                                load_a_context, validate_data, digest, identity_digest, read_json, resolve_path)
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import f1_score

SEED = 20261112
REPEATS = 10
CLASSES = ["walk", "bike", "bus", "car", "subway"]


def permutation(n, user, group, repeat):
    import hashlib
    token = f"{SEED}|{user}|{group}|{repeat}".encode()
    entropy = int.from_bytes(hashlib.sha256(token).digest()[:8], "big")
    return np.random.default_rng(entropy).permutation(n)


def analysis_identity(context):
    return {"cache_version": 1, "run_hash": context["run"], "input_sha256": context["input_hashes"],
            "groups": GROUPS, "conditions": list(NAMES), "feature_order": features.CORE_A_FEATURES,
            "noise_seed": 0, "permutation_seed": SEED, "permutation_repeats": REPEATS,
            "implementation_sha256": {p.name: digest(p) for p in [Path(__file__), Path(__file__).with_name("run_member_b_drift.py")]},
            "environment": {"numpy": np.__version__, "pandas": pd.__version__,
                            "sklearn": sklearn.__version__, "joblib": joblib.__version__}}


def cache_directory(context, identity):
    return ROOT / "work" / "member_b_permutation" / f"run_{context['run'][:16]}" / identity_digest(identity)


def verified_fold_inputs(user, data, context):
    selected = np.flatnonzero(data.meta["user_id"].eq(user).to_numpy() & data.support["common"])
    ids = data.meta.iloc[selected]["window_id"].to_numpy(dtype=int)
    labels = data.meta.iloc[selected]["label"].to_numpy(dtype=str)
    row = context["inventory"].loc[user]
    model_path, metadata_path = resolve_path(row["rf_path"]), resolve_path(row["models_metadata_path"])
    if digest(metadata_path) != row["models_metadata_sha256"]:
        raise ValueError(f"Model metadata hash mismatch: {user}")
    metadata = read_json(metadata_path)
    expected_users = sorted(u for u in context["inventory"].index if u != user)
    identity = metadata["identity"]
    if (identity["test_user"] != user or sorted(identity["training_users"]) != expected_users
            or identity["run_identity"] != context["run"] or row["run_sha256"] != context["run"]):
        raise ValueError(f"Fold user/run identity mismatch: {user}")
    if digest(model_path) != row["rf_sha256"] or metadata["rf_sha256"] != row["rf_sha256"]:
        raise ValueError(f"RF hash mismatch: {user}")
    baseline = []
    baseline_hashes = {}
    for name in NAMES:
        saved_path = context["run_dir"] / "folds" / user / f"{name}_seed0.csv.gz"
        receipt = read_json(saved_path.with_name(saved_path.name + ".json"))
        checksum = digest(saved_path)
        if (receipt["run_sha256"] != context["run"] or receipt["rf_sha256"] != row["rf_sha256"]
                or receipt["gru_sha256"] != metadata["gru_sha256"] or receipt["prediction_sha256"] != checksum):
            raise ValueError(f"Baseline prediction receipt/hash mismatch: {user}/{name}")
        saved = pd.read_csv(saved_path, dtype={"user_id": str})
        saved = saved.loc[saved["common"].eq(True)]
        if saved["window_id"].duplicated().any() or set(saved["window_id"].to_numpy(dtype=int)) != set(ids):
            raise ValueError(f"Baseline window identity mismatch: {user}/{name}")
        saved = saved.set_index("window_id").loc[ids]
        if (not saved["user_id"].eq(user).all() or not np.array_equal(saved["label"], labels)
                or not saved["survive"].eq(True).all() or not saved["condition"].eq(name).all()
                or not saved["noise_seed"].eq(0).all()):
            raise ValueError(f"Baseline label/user/condition mismatch: {user}/{name}")
        pred = saved["pred_rf"].to_numpy(dtype=np.int64)
        if not ((pred >= 0) & (pred < len(CLASSES))).all():
            raise ValueError(f"Invalid RF baseline labels: {user}/{name}")
        baseline.append(pred.astype(np.uint8))
        baseline_hashes[name] = checksum
    proof = {"test_user": user, "rf_sha256": row["rf_sha256"],
             "metadata_sha256": row["models_metadata_sha256"], "baseline_sha256": baseline_hashes,
             "window_ids_sha256": identity_digest(ids.tolist())}
    return selected, ids, labels, np.stack(baseline), model_path, proof


def valid_cache(target, identity, ids, labels, expected_baseline):
    if not target.is_file():
        return False
    try:
        with np.load(target, allow_pickle=False) as package:
            if "cache_identity" not in package.files or json.loads(str(package["cache_identity"].item())) != identity:
                return False
            prediction = package["predictions"]
            return (np.array_equal(package["ids"], ids) and np.array_equal(package["labels"], labels)
                    and np.array_equal(package["baseline"], expected_baseline)
                    and prediction.shape == (len(NAMES), len(GROUPS), REPEATS, len(ids))
                    and prediction.dtype == np.uint8 and (prediction < len(CLASSES)).all())
    except (OSError, ValueError, KeyError, TypeError):
        return False


def fold(user, data, config, conditions, context, work, analysis):
    selected, ids, labels, expected_baseline, model_path, proof = verified_fold_inputs(user, data, context)
    target = work / f"fold_{user}.npz"
    cache_identity = {"analysis": analysis, "fold": proof}
    if valid_cache(target, cache_identity, ids, labels, expected_baseline):
        print("reuse verified", user, flush=True)
        return
    model = joblib.load(model_path)
    model.n_jobs = 1
    columns = features.CORE_A_FEATURES
    predictions = np.empty((len(NAMES), len(GROUPS), REPEATS, len(selected)), dtype=np.uint8)
    baseline = np.empty((len(NAMES), len(selected)), dtype=np.uint8)
    for ci, name in enumerate(NAMES):
        frames = []
        for index, wid in zip(selected, ids):
            window = degrade_window(data.frame(int(index)), conditions[name], noise_seed=0, window_id=int(wid))
            if not window_quality(window, config)["usable"]:
                raise ValueError("Unusable common window")
            frames.append(window)
        matrix = features.build_core_a_matrix(frames).replace([np.inf, -np.inf], np.nan).fillna(0.0)[columns].to_numpy(dtype=np.float32)
        pred = model.predict(matrix).astype(np.uint8)
        if not np.array_equal(pred, expected_baseline[ci]):
            raise ValueError(f"Baseline prediction mismatch {user}/{name}")
        baseline[ci] = pred
        for gi, (group, members) in enumerate(GROUPS.items()):
            columns_index = [columns.index(column) for column in members]
            for repeat in range(REPEATS):
                order = permutation(len(selected), user, group, repeat)
                changed = matrix.copy()
                changed[:, columns_index] = matrix[order][:, columns_index]
                predictions[ci, gi, repeat] = model.predict(changed).astype(np.uint8)
        print("fold", user, name, len(selected), flush=True)
        del frames, matrix
    temporary = target.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, ids=ids, labels=labels, baseline=baseline, predictions=predictions,
                        cache_identity=np.array(json.dumps(cache_identity, sort_keys=True)))
    temporary.replace(target)
    del model
    gc.collect()


def aggregate(users, context, work, results):
    values = {"ids": [], "labels": [], "baseline": [], "predictions": []}
    for user in users:
        with np.load(work / f"fold_{user}.npz", allow_pickle=False) as package:
            for name in values:
                values[name].append(package[name])
    ids, y = np.concatenate(values["ids"]), np.concatenate(values["labels"])
    base = np.concatenate(values["baseline"], axis=1)
    perm = np.concatenate(values["predictions"], axis=3)
    if len(y) != 71941 or len(np.unique(ids)) != 71941:
        raise ValueError(f"Expected 71,941 unique common windows; got {len(y)}")
    labels = np.array(CLASSES)
    detail, summary = [], []
    for ci, name in enumerate(NAMES):
        original = f1_score(y, labels[base[ci]], labels=CLASSES, average="macro", zero_division=0)
        if not np.isclose(original, context["baseline_scores"][name], rtol=0, atol=1e-12):
            raise ValueError(f"Pooled RF baseline differs from selected A results: {name}")
        for gi, group in enumerate(GROUPS):
            scores = []
            for repeat in range(REPEATS):
                changed = f1_score(y, labels[perm[ci, gi, repeat]], labels=CLASSES, average="macro", zero_division=0)
                importance = original - changed
                scores.append(importance)
                detail.append(dict(run_hash=context["run"], cohort="common", scope="full_louo", condition=name,
                                   noise_seed=0, feature_group=group, repeat=repeat, permutation_seed=SEED,
                                   n_windows=len(y), n_users=len(users), original_macro_f1=original,
                                   permuted_macro_f1=changed, importance=importance))
            summary.append(dict(run_hash=context["run"], cohort="common", scope="full_louo", condition=name,
                                noise_seed=0, feature_group=group, n_repeats=REPEATS, mean_importance=np.mean(scores),
                                sd_importance=np.std(scores, ddof=1), n_windows=len(y), n_users=len(users), original_macro_f1=original))
    results.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(detail).to_csv(results / "group_permutation_importance.csv", index=False)
    pd.DataFrame(summary).to_csv(results / "group_permutation_summary.csv", index=False)
    record = dict(status="complete", run_hash=context["run"], a_results=str(context["a_results"]),
                  cohort="common", noise_seed=0, permutation_repeats=REPEATS, permutation_seed=SEED,
                  participating_users=users, feature_groups_version="v1.0.0", feature_groups=GROUPS,
                  n_windows=len(y), n_users=len(users), rf_n_jobs=1, input_sha256=context["input_hashes"],
                  permutation_rule="same within-user row permutation for all columns in a group, reused across four conditions",
                  fold_rf_sha256={u: context["inventory"].loc[u, "rf_sha256"] for u in users},
                  cache_identity_sha256=identity_digest(analysis_identity(context)))
    (results / "member_b_permutation_manifest.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print("aggregate complete", len(detail), len(summary), flush=True)


def main(argv=None):
    args = parse_args(argv)
    context = load_a_context(args.a_results)
    config = context["config"]
    data = Windows(config)
    indices = validate_data(data, context)
    conditions = {c.name: c for c in iter_conditions(config) if c.name in NAMES}
    users = sorted(data.meta.iloc[indices]["user_id"].unique())
    analysis = analysis_identity(context)
    work = cache_directory(context, analysis)
    work.mkdir(parents=True, exist_ok=True)
    for user in users:
        fold(user, data, config, conditions, context, work, analysis)
    aggregate(users, context, work, args.output_dir)


if __name__ == "__main__":
    main()
