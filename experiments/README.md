# `experiments/` — script index

This directory contains the scripts used to produce the paper's
experimental results (Tables 4, 5, 10, 11, 12, 13/14 and the confusion
matrices). Scripts are numbered in the order they were actually run
during data preparation and model development; the table below maps
each one to the corresponding stage/table referenced elsewhere in this
repository (e.g. in the top-level README and in `figures/make_figs.py`).

| Script | Stage | Produces |
|---|---|---|
| *(not yet published)* | Stage 1 (N-BaIoT) | Decision Tree, 5 features, stratified 5-fold CV. → Table 4. Results are already published under `results/camera_*.csv` and `results/leave_one_device_out_*.csv`; the training script that produced them will be added here. |
| `01_check_ciciot_dataset.py` | Stage 2 (CICIoT2023) | Sanity check: file count, columns, label preview. |
| `02_check_labels_ciciot.py` | Stage 2 (CICIoT2023) | Full label distribution across all CICIoT2023 CSV parts. |
| `03_train_ciciot_binary_models.py` | Stage 2 (CICIoT2023), Experiment A | Binary benign/malicious classifiers using the full CICIoT2023 feature set. |
| `04_expB_train_ciciot_without_number.py` | Stage 2 (CICIoT2023), Experiment B | Same as Experiment A but with the `Number` feature removed, to test whether performance depends on it. |
| `05_expC_file_split_without_number.py` | Stage 2 (CICIoT2023), Experiment C | File-level (rather than row-level) train/test split, without `Number`, to check for cross-file leakage. → Table 5 |
| `06_train_live_raw_binary_models.py` | Stage 3 (live), inbound | Trains/evaluates models on the raw (non-deduplicated) live inbound dataset. |
| `07_train_live_dedup_binary_models.py` | Stage 3 (live), inbound | Same as `06` but on a deduplicated version of the live inbound dataset. |
| `10_train_outbound_v4_raw_and_dedup_models.py` | Stage 3 (live), outbound | Trains/evaluates both raw and deduplicated outbound live models in one run. |
| `ablation.py` | Cross-stage | Rules-only vs. RF-only vs. combined-pipeline comparison on `data/live/`. → Table 12 |
| `feature_importance.py` | Cross-stage | Random Forest feature importance for the live inbound/outbound models, cross-referenced against rule-engine coverage. → Table 10/11 |

## Notes

- Scripts `01`–`07` and `10` were the original exploratory/training
  scripts and read from intermediate working directories (e.g.
  `data/CICIoT2023/`, `data/live_v3/raw/`, `data/live_v3/outbound_v4/`)
  rather than the canonical combined files now published at
  `data/live/inbound.csv` and `data/live/outbound.csv`. They are kept
  as-is for provenance and reproducibility of the originally reported
  numbers.
- `src/models/train_rf.py` is the canonical, simplified training entry
  point for the *live* gateway models going forward, and reads directly
  from `data/live/inbound.csv` / `data/live/outbound.csv`. New work
  should prefer it over re-running `06`/`07`/`10` directly.
- `ablation.py` and `feature_importance.py` depend on the models trained
  by `src/models/train_rf.py` (`models/random_forest_inbound_live.joblib`
  and `models/random_forest_outbound_live.joblib`). Run that first if
  those model files are not already present.
