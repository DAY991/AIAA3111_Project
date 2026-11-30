"""Plot measured early reruns; exploratory fits require an explicit CLI flag."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def generate(points, args, output, reference, statistical, train_sequence):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    from research import config, degradation, features, model

    paths, input_tables = [], []
    def save(fig, name):
        fig.savefig(output / name, dpi=150, bbox_inches="tight")
        plt.close(fig)
        paths.append(name)

    _, meta, frames = reference(points, args.window_sec)
    counts = meta["label"].value_counts().reindex(config.CLASSES, fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(config.CLASSES, counts.to_numpy(), color="#377eb8")
    ax.set(title="Clean usable-window distribution (early rerun)", ylabel="Windows")
    save(fig, "class_distribution.png")

    if args.results_dir:
        source = args.results_dir.resolve()
        run_path = source / "run.json"
        if not run_path.is_file():
            raise ValueError("--results-dir must contain a measured early run.json")
        record = json.loads(run_path.read_text(encoding="utf-8"))
        if record.get("kind") != "early_exploration_rerun" or record.get("status") != "completed":
            raise ValueError("Only completed early-rerun aggregates may supply fresh result plots")
        cm_path = source / "confusion_counts.csv"
        if cm_path.exists():
            table = pd.read_csv(cm_path)
            if not table["scope"].eq("pooled_louo").all():
                raise ValueError("Confusion plots require pooled LOUO counts")
            input_tables.append(str(cm_path))
            for identity, rows in table.groupby(["model", "balancing", "condition"], sort=False):
                name, balancing, condition = identity
                matrix = rows.pivot(index="true_label", columns="predicted_label", values="count").reindex(
                    index=config.CLASSES, columns=config.CLASSES).to_numpy(dtype=int)
                if matrix.sum() != int(rows["n_scored"].iloc[0]):
                    raise ValueError("Confusion count total differs from n_scored")
                fig, ax = plt.subplots(figsize=(6, 5))
                ConfusionMatrixDisplay(matrix, display_labels=config.CLASSES).plot(ax=ax, colorbar=False, cmap="Blues")
                ax.set_title(f"Pooled LOUO: {name}/{balancing}, {condition}")
                save(fig, f"confusion_{name}_{balancing}_{condition}.png")
        classes_path = source / "class_metrics.csv"
        if classes_path.exists():
            table = pd.read_csv(classes_path)
            input_tables.append(str(classes_path))
            for condition, rows in table.groupby("condition", sort=False):
                fig, ax = plt.subplots(figsize=(8, 4))
                for (name, balancing), group in rows.groupby(["model", "balancing"], sort=False):
                    ax.plot(config.CLASSES, group.set_index("label").loc[config.CLASSES, "f1"], marker="o", label=f"{name}/{balancing}")
                ax.set(title=f"Pooled LOUO per-class F1: {condition}", ylabel="F1", ylim=(0, 1))
                ax.legend(fontsize=8)
                save(fig, f"per_class_f1_{condition}.png")
        robust_path = source / "single_factor_robustness.csv"
        if robust_path.exists():
            table = pd.read_csv(robust_path)
            input_tables.append(str(robust_path))
            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            for name, rows in table.groupby("model", sort=False):
                for ax, field, selected in [(axes[0], "downsample_sec", rows["noise_sigma_m"].eq(0)),
                                            (axes[1], "noise_sigma_m", rows["downsample_sec"].eq(0))]:
                    part = rows.loc[selected].sort_values(field)
                    ax.plot(part[field], part["macro_f1"], marker="o", label=name)
            for ax, label in zip(axes, ["Sampling bucket (s; 0 = native)", "Added per-axis sigma (m)"]):
                ax.set(xlabel=label, ylabel="Macro-F1", ylim=(0, 1))
                ax.legend()
            fig.suptitle("Single-factor LOUO (condition-specific surviving windows; NA stays missing)")
            save(fig, "robustness_curve.png")
            matrix = table.pivot(index="model", columns="condition", values="macro_f1")
            fig, ax = plt.subplots(figsize=(11, 3))
            im = ax.imshow(np.ma.masked_invalid(matrix.to_numpy()), vmin=0, vmax=1, cmap="viridis", aspect="auto")
            ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=35, ha="right")
            ax.set_yticks(range(len(matrix.index)), matrix.index)
            ax.set_title("Single-factor LOUO Macro-F1; blank = unavailable")
            fig.colorbar(im, ax=ax)
            save(fig, "robustness_heatmap.png")

    exploratory = None
    if args.fit_exploratory:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.manifold import TSNE
        from sklearn.preprocessing import StandardScaler
        if args.tsne_samples < 2 or len(meta) < 2:
            raise ValueError("Exploratory t-SNE needs at least two windows and --tsne-samples >= 2")
        matrix = statistical(frames).to_numpy(dtype=np.float32)
        encoded = model._encode(meta["label"])
        if "rf" in args.models:
            rf = RandomForestClassifier(n_estimators=args.n_estimators, random_state=args.seed,
                                         class_weight="balanced", n_jobs=args.threads).fit(matrix, encoded)
            importance = pd.DataFrame({"feature": features.CORE_A_FEATURES, "gini_importance": rf.feature_importances_,
                                       "scope": "in_sample_exploratory_fit_not_louo"})
            importance.to_csv(output / "exploratory_gini_importance.csv", index=False)
            order = importance.sort_values("gini_importance")
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.barh(order["feature"], order["gini_importance"])
            ax.set(title="RF Gini importance: in-sample exploratory fit (not LOUO)", xlabel="Impurity importance")
            save(fig, "feature_importance.png")
        rng = np.random.default_rng(args.seed)
        selected = np.sort(rng.choice(len(meta), size=min(args.tsne_samples, len(meta)), replace=False))
        noisy = [degradation.add_noise_window(frames[index], 20, seed=args.seed + int(index)) for index in selected]
        spaces = [("Statistics", matrix[selected], statistical(noisy).to_numpy(dtype=np.float32), matrix)]
        if "gru" in args.models:
            clean = features.build_core_b_sequences(frames, seq_len=args.seq_len)
            net, device = train_sequence("gru", clean, encoded, np.ones(len(meta), dtype=bool), args)
            import torch
            def representation(xb, mask):
                result = []
                net.eval()
                with torch.no_grad():
                    for start in range(0, len(xb), args.batch_size):
                        x = torch.tensor(xb[start:start + args.batch_size], device=device)
                        m = torch.tensor(mask[start:start + args.batch_size], device=device)
                        hidden, _ = net.gru(x)
                        result.append(net.pool(hidden, m).cpu().numpy())
                return np.concatenate(result)
            clean_repr = representation(clean[0][selected], clean[1][selected])
            noisy_x, noisy_mask = features.build_core_b_sequences(noisy, seq_len=args.seq_len)
            noisy_repr = representation(noisy_x, noisy_mask)
            spaces.append(("GRU pooled representation", clean_repr, noisy_repr, clean_repr))
        fig, axes = plt.subplots(len(spaces), 2, figsize=(10, 4 * len(spaces)), squeeze=False)
        for row, (label, clean_values, noisy_values, scaler_reference) in enumerate(spaces):
            scaler = StandardScaler().fit(scaler_reference)
            combined = scaler.transform(np.concatenate([clean_values, noisy_values]))
            embedding = TSNE(n_components=2, perplexity=min(30, max(1, (len(combined) - 1) / 3)),
                             random_state=args.seed, init="pca", learning_rate="auto", max_iter=500,
                             n_jobs=args.threads).fit_transform(combined)
            for col, (name, section) in enumerate([("clean", slice(0, len(selected))), ("noise 20m", slice(len(selected), None))]):
                for index, mode in enumerate(config.CLASSES):
                    keep = encoded[selected] == index
                    axes[row, col].scatter(embedding[section][keep, 0], embedding[section][keep, 1], s=7, alpha=.6, label=mode)
                axes[row, col].set_title(f"{label}: {name}")
                axes[row, col].set_xticks([])
                axes[row, col].set_yticks([])
            axes[row, 1].legend(fontsize=8)
        fig.suptitle("In-sample exploratory t-SNE; shared clean/noisy map per representation; not held-out evidence")
        save(fig, "tsne_representation.png")
        exploratory = {"scope": "in_sample_exploratory_not_louo", "models_fitted": args.models,
                       "n_clean_training_windows": len(meta), "n_tsne_windows_per_condition": len(selected),
                       "paired_noise_sigma_m": 20, "embedding_seed": args.seed,
                       "embedding_note": "Each representation uses one joint clean/noisy t-SNE; distances between different representations are not comparable."}
    result = {"n_figures": len(paths), "figures": paths, "input_aggregate_tables": input_tables,
              "exploratory_fit_explicitly_requested": args.fit_exploratory, "exploratory_fit": exploratory}
    (output / "figures.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
