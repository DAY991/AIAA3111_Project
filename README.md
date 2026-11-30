# Robust Transportation Mode Classification under Sparse and Noisy GPS Observations

AIAA3111 Data Mining, Group 16. This repository contains the completed GeoLife work described in the proposal and report: early exploration, model comparisons, the final paired RF/GRU experiment, feature interpretation and visualization. This is the repository's single documentation file. Reports, proposals, progress notes and handoff instructions are kept outside GitHub.

## 1. Introduction and research scope

We classify GPS trajectory windows as **walk, bike, bus, car or subway**, merging taxi into car. The study examines generalization to unseen users and sensitivity to temporal thinning and added coordinate noise.

The completed proposal-stage work includes EDA, a pilot, a window-duration sweep, RF/XGBoost, CNN/GRU, imbalance strategies and separate sampling/noise experiments. These are retained under `GeoLife/project/early/`. The report's final analysis uses a separately frozen RF/GRU protocol. Historical scores and figures retain their original experimental scope; they must not be substituted into the final grid.

The proposal also discussed inner grouped tuning and noise-aware training. Those are not completed experiments here. The final protocol fixes hyperparameters and trains on clean data. Proposal commitments and future-work paragraphs are not presented as experimental results.

## 2. Problem formulation and methodology

The final protocol builds non-overlapping **120-second windows** within known same-label runs. A usable window has at least 10 points and no internal gap exceeding 30 seconds. Earlier 60/90/120/150-second exploration motivated the 120-second choice. This is offline window classification using known-label segmentation, not an online transition detector.

RF uses 17 statistical features covering duration, point count, path length, speed, acceleration, heading change, stop ratio and mean time gap. It has 300 trees and balanced class weights. The five-channel sequence representation contains incremental distance, speed, acceleration, heading change and time gap, padded/truncated to 128 points. The final bidirectional GRU has hidden size 64, masked mean/max pooling, inverse-frequency weighted cross-entropy, Adam (learning rate 0.001), batch size 512 and 15 fixed epochs. Masking occurs in pooling; the recurrent pass still processes padding. Training seed is 0.

The 12 main conditions cross native irregular sampling, 5-second and 10-second thinning with per-axis added Gaussian noise of 0, 5, 10 and 20 metres. Thinning retains the first observation in each time bucket; zero noise means no **added** noise. Noise is paired by seed, persistent window ID and original point position. Models train on clean windows and share degraded test windows. A 30-second condition measures coverage failure only. The primary noise seed is 0; `ds10_n10` also uses seeds 1 and 2.

There are **54 leave-one-user-out folds**, with each test user excluded from training. The primary scores pool the same **71,941 common-support windows from 48 users** across all 12 conditions. Training still uses other users' clean reference windows. The reference has **90,120 usable windows from 54 users**. Coverage is reported separately. Metrics include fixed-five-class Macro-F1, accuracy and per-class F1; early exploration also retains confusion-matrix figures.

Feature interpretation compares `ds0_n0`, `ds10_n0`, `ds0_n20` and `ds10_n20`: paired drift and within-user joint permutation of six RF feature groups, with 10 repeats. Each test user uses its matching held-out RF, checked against model hashes and original baseline predictions.

## 3. Code and result structure

```text
README.md                                    Overall guide, dependencies and commands
GeoLife/
  project/research/                          Shared data/features/models and frozen protocol
  project/early/                             Portable proposal-stage exploration
    historical/                             Archived numeric tables and exploratory PNGs
  project/scripts/                           Data preparation, final evaluation, figures, summary
  project/tests/                             Small protocol and entry-point checks
  tools/run_member_a.py                      Final RF/GRU launcher
  tools/verify_member_a.py                   Independent completed-run verification
  tools/member_b_bootstrap.py                CPU import helper
  现实关联/degradation_config.yaml            Final protocol settings
  现实关联/outputs/                           Published final aggregate results
  member_b/                                 Feature-drift/permutation code and results
  provenance/member_b_master_manifest.json   Scientific file hashes and original provenance
  requirements.txt                          CPU feature-analysis dependencies
  requirements-member-a.txt                 Final training/plotting dependencies
  requirements-early.txt                    Additional XGBoost/SMOTE dependencies
visualization/                               Report/poster figure code and PNGs
```

CSV/JSON files contain experimental results, configuration or machine-readable verification/input inventories. Raw trajectories, individual windows/predictions, model weights, environments and large handoff ZIPs are excluded. Document formats are ignored, with only the root `README.md` permitted.

## 4. Environment and data preparation

Python 3.12 is recommended. From the repository root:

```powershell
py -3.12 -m venv .venv
$projectPython = (Resolve-Path '.\.venv\Scripts\python.exe').Path
& $projectPython -m pip install --upgrade pip
& $projectPython -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
# Compatible NVIDIA machines may instead select the cu128 wheel index.
& $projectPython -m pip install -r GeoLife/requirements-early.txt
```

For only final RF/GRU work use `GeoLife/requirements-member-a.txt`; for CPU feature analysis from existing artifacts use `GeoLife/requirements.txt`; for figure-only work use `visualization/requirements.txt`. The early dependency file specifies a rerun environment, not a reconstructed historical environment lock.

Obtain **GeoLife GPS Trajectories 1.3** from the [Microsoft Research dataset/user-guide page](https://www.microsoft.com/en-us/research/publication/geolife-gps-trajectory-dataset-user-guide/) under its terms. Find `Data/<user>/Trajectory/*.plt` and the labelled users' `labels.txt`. The dataset and model archives are not downloaded from this repository. No sample run replaces the full-data evaluation.

Run analysis commands below from `GeoLife/`:

```powershell
cd GeoLife
& $projectPython project/scripts/prepare_geolife.py --raw-root 'D:\datasets\Geolife Trajectories 1.3\Data'
```

This creates `project/data/processed/points.csv` and a JSON preparation record, refusing replacement without `--overwrite`. The loader aligns timestamps, normalizes labels and projects coordinates. Unsupported-label rows remain in the intermediate table so that later segmentation cannot join separated runs. Archived preparation loaded 5,434,096 points from 64 aligned users before window-quality filtering reduced the usable set to 54 users.

## 5. Preliminary exploration from the proposal

The early entry point accepts either `--points` or official `--raw-root` data. New outputs are isolated under `work/early/`, away from final data and published tables. Consult subcommand help for explicit user selection and model/training options.

```powershell
& $projectPython project/early/run_early.py --help
& $projectPython project/early/run_early.py eda --points project/data/processed/points.csv
& $projectPython project/early/run_early.py pilot --points project/data/processed/points.csv --window-sec 60 --users 052 064 084
& $projectPython project/early/run_early.py window-sweep --points project/data/processed/points.csv --users 052 064 084
& $projectPython project/early/run_early.py baseline --points project/data/processed/points.csv
& $projectPython project/early/run_early.py imbalance --points project/data/processed/points.csv
& $projectPython project/early/run_early.py sequence --points project/data/processed/points.csv
& $projectPython project/early/run_early.py robustness --points project/data/processed/points.csv
```

The historical example used users **052/064/084**. Running on all data has a different scope. Imbalance comparisons rerun all six RF/XGBoost strategies rather than mixing historical constants with new fits. Sequence and robustness stages can require substantial CPU/GPU time.

Fresh model runs also export pooled LOUO confusion counts and per-class precision/recall/F1 as aggregate CSVs. To plot an existing early run, supply its output directory:

```powershell
& $projectPython project/early/run_early.py figures --points project/data/processed/points.csv --results-dir work/early/baseline/<run-directory>
```

Replace `<run-directory>` with the completed run's actual directory. Default plotting reads results without retraining. Optional `--fit-exploratory --models rf --tsne-samples 2000` enables an additional full-sample RF fit for Gini importance and joint clean/noisy t-SNE; including `gru` also fits a GRU. These exploratory fits are explicitly labelled in-sample and are separate from LOUO scores.

`project/early/historical/` retains structured values from nine existing exploration outputs and eight existing scientific figures. Records identify historical source/status. Some old checkpoints were not preserved, so these are archived observations, not newly reproduced predictions. For example, the old balanced-RF Macro-F1 of 0.6294 and final common-support RF score of 0.6344 are different evaluations. Exploratory t-SNE was fitted using the original in-sample representation; it is not held-out classification evidence.

## 6. Final paired experiment and feature interpretation

Prepare persistent windows/coverage, then train and evaluate all held-out users:

```powershell
& $projectPython tools/run_member_a.py --mode prepare --output-dir work/reproduced_a
# Optional first fold; training still uses the other users' full clean data:
# & $projectPython tools/run_member_a.py --mode evaluate --users 010 --threads 8 --output-dir work/reproduced_a
& $projectPython tools/run_member_a.py --mode evaluate --threads 8 --output-dir work/reproduced_a --finalize-figures
& $projectPython project/scripts/make_deployment_figures.py --input-dir work/reproduced_a
& $projectPython tools/verify_member_a.py --input-dir work/reproduced_a
& $projectPython project/scripts/summarize_member_a.py --input-dir work/reproduced_a
```

Add `--cpu` to select CPU or `--require-cuda` to require CUDA. Compatible completed work is resumed. Preparation has a fixed local cache; preserve needed artifacts before deliberately forcing incompatible cache replacement. Models and predictions live beneath ignored `project/artifacts/member_a/`. Changed environment/source bytes may produce a new run identity. A checkout does not regenerate the published experiment.

Verification hashes models without loading them, checks user separation and prediction receipts, and independently recalculates metrics. It expects the complete frozen dataset/protocol. Plotting precedes verification because the interaction table is checked. Summary export creates primary/per-class tables, the runtime summary and the model/input inventory used by feature analysis.

After a completed, verified A run:

```powershell
& $projectPython member_b/run_member_b_drift.py --a-results work/reproduced_a --output-dir work/reproduced_b
& $projectPython member_b/run_member_b_permutation.py --a-results work/reproduced_a --output-dir work/reproduced_b
```

B needs the matching local reference arrays, RF models, inventory and baseline predictions. Aggregated CSVs cannot reconstruct them. The published B results belong to A run `04d2f3dee1b64ac6e6d359b0aae75128a001a8cd25ac2f4df9afce4a389a1d50`; recomputing those exact results requires its original compatible artifacts. Newly trained models retain their new run identity. B isolates caches by input/model identity and writes new outputs separately.

## 7. Published results and visualizations

Final tables are in `GeoLife/现实关联/outputs/`; B's measured tables are in `GeoLife/member_b/outputs/`.

| Result | Published value |
|---|---|
| Clean common-support Macro-F1, RF / GRU | 0.6344 / 0.6605 |
| Maximum observed GRU advantage | 14.28 percentage points at `ds5_n10` |
| 10-second coverage | 71,941 / 90,120 = 79.83% |
| 30-second coverage | 0%; F1 undefined |
| `ds10_n10` RF / GRU over three noise seeds | 0.4024 ± 0.0015 / 0.4283 ± 0.0012 |
| Clean speed-group permutation importance | 0.3572 F1 points |

Primary files include `grid_primary_common.csv`, `grid_primary_condition.csv`, `grid_results.csv`, `grid_key_seed_summary.csv`, `per_class_robustness.csv`, `interaction_contrasts.csv` and retention tables. B retains 68 feature-drift rows, 24 group-drift rows, 240 permutation-repeat rows and 24 permutation summaries. Inventories and verification/provenance records relate these results to the archived inputs.

Generate report/poster figures from the repository root:

```powershell
cd ..
& $projectPython visualization/generate_remaining_visualizations.py
& $projectPython visualization/generate_additional_visualizations.py
```

The commands read published aggregates and refresh `visualization/outputs/`. The pipeline distinguishes 54 folds from 48 scoring users, and the interaction panels share a symmetric colour scale. Earlier scientific PNGs are kept separately with the early results.

## 8. Validation, conclusions and limitations

Run the small checks from `GeoLife/`:

```powershell
& $projectPython -m unittest discover -s project/tests -v
& $projectPython -m unittest discover -s project/early -p 'test_*.py' -v
```

These checks exercise parsing, pairing, splits, persistence/resume and entry points on small inputs. They do not reproduce the 54-fold scores. No full retraining was performed simply to organize this repository.

GRU has the higher common-support Macro-F1 point estimate in all 12 main cells, while severe degradation still yields low absolute scores and uneven per-class behaviour. Synthetic noise, common-support selection and the F1 floor limit interpretation. Drift/permutation show dependencies of fixed models, not causation. Seed standard deviations describe noise realizations, not training stability, confidence intervals or significance. The conditions are controlled stress settings, not calibrated smartphone power-saving or urban-canyon measurements.

Relevant sources include the [GeoLife user guide](https://www.microsoft.com/en-us/research/publication/geolife-gps-trajectory-dataset-user-guide/), [Burkhard et al.](https://doi.org/10.1016/j.trc.2020.01.021), [Weng et al.](https://doi.org/10.1016/j.measurement.2023.113766) and [Wang et al.](https://doi.org/10.3969/j.issn.0258-2724.20220136). Their sensors, units and evaluation settings differ; their thresholds are not transferred to this GPS grid.

AI assistance was used in development, checking and repository organization. Group members remain responsible for checking claims, sources and the disclosure required in the separately submitted course report.
