# Model files

This folder holds five model files: four produce the submitted predictions and one is the fallback model. `train.py` writes the four model objects as `.joblib` files; joblib keeps numpy arrays outside the pickle stream, so load these with `joblib.load`. Each `.pkl` file holds the same object in the standard pickle format (protocol 4) for `pickle.load`; `python -m src.export_pickle` writes them from the `.joblib` files and checks that they reproduce the submitted files. Load either kind from the package folder, so that the `src` package is importable, and only from a trusted source. `src/inference.py` (`load_models`, `predict_task1`, `predict_task2a`) loads them and returns predictions; `python -m src.inference --check` rebuilds the submitted files from them, and the last cell of `Xception_FinalNotebook.ipynb` demonstrates the same.

| File | Content | Input to output | Trained on | Size |
|---|---|---|---|---|
| `task1_B.joblib`, `task1_B.pkl` | Simulator-LightGBM pipeline (B, `src/task1_b.py`): the fitted route simulator, two LightGBM service time models and two LightGBM lateness classifiers | Planned orders and route legs to service minutes, P(late) | 91,894 delivered legs, 2024-01-01 to 2026-02-14 | 9.6 MB |
| `task1_A.joblib`, `task1_A.pkl` | Boosted-ensemble pipeline (A, `src/task1_a.py`): a first stage LightGBM service model, simulator noise tables, and LightGBM, XGBoost and CatBoost models for service time and for lateness | Same as above | Same as above | 23.8 MB |
| `task1_blend.json` | Blend weights of the final Task 1 prediction: P(late) = 0.4 x A + 0.6 x B; service = 0.3 x A + 0.7 x B; probabilities clipped to 0.0005 to 0.9995 | The two pipelines' predictions to submitted prediction | Fixed values, not fitted | 59 bytes |
| `task1_B_no_road_conditions.joblib`, `.pkl` | Fallback: the simulator-LightGBM pipeline trained without `road_conditions.csv`, for days on which the disruption index is unknown | Same as `task1_B.joblib`, without the disruption index | Same as above | 9.6 MB |
| `task2a_demand.joblib`, `task2a_demand.pkl` | Task 2A demand model (`src/task2a_demand.py`): order schedule tables and four log-linear regressions of volume per order (the Fresh chilled one weighted by recency, half-life one year); holds no raw data | Depot, brand, ISO year and week to total and chilled m³ | Orders from 2024-01-01 to 2026-03-28 (97,345 in the schedule; the 24 inferred orders enter no regression) | 13 KB |

All models are fitted from the supplied data by `train.py`; no pre-trained model is used.

## Other files in this folder

| Files | Content |
|---|---|
| `validation_task1.csv`, `validation_task1_rows.csv` | Task 1 time fold validation: metrics per fold and model, and the per-order validation predictions (`python validate.py --task 1`) |
| `validation_task1_before_pay12.csv`, `validation_task1_rows_before_pay12.csv` | The same validation without the `pay12` feature (the two days after a payday) |
| `validation_task1_plain_gbm.csv` | Comparison: LightGBM without the route simulator on the same folds, with paired differences from the final blend and 95% intervals (written by `notebooks/Xception_Experiments.ipynb`, section 5.1; read by the final notebook, section 8.5) |
| `validation_task2a.csv`, `validation_task2a_by_origin.csv`, `validation_task2a_summary.csv` | Task 2A rolling origin backtest: forecasts per row, WAPE per origin, and the summary (`python validate.py --task 2a`) |
| `validation_task2a_extra_baselines.csv` | Comparison: the 1,500 backtest rows with three further forecasting methods (written by the experiments notebook, section 5.2; read by the final notebook, section 9.1) |
| `validation_task1_outlier_capping.csv` | Comparison: LightGBM service time model trained on labels as recorded and on labels capped at the 99th percentile per brand, scored on the same validation folds (written by the experiments notebook, section 5.3; read by the final notebook, section 3.5) |
| `validation_robustness.csv`, `validation_task1_extra_window.csv`, `validation_task1_extra_window_rows.csv` | Robustness checks of the validation claims, and the validation of the final design on a window used for no model decision (written by `python -m src.robustness_checks`; read by the experiments notebook, section 9) |
| `validation_final_checks.csv` | Re-run of the eight changes examined and not adopted, with the reference rows (written by `python -m src.final_checks`; read by the experiments notebook, section 6) |
| `task2b_trips.csv`, `task2b_timeline.csv`, `task2b_solution_info.json` | Task 2B plan: one row per trip, the indicative stop-by-stop timeline, and the solver status of each stage (`train.py`) |
| `task2b_bounds.json`, `task2b_analysis_log.txt` | Task 2B bounds cited in the policy (`python -m src.task2b_analysis`) |
| `train_log.txt`, `validate_task1_log.txt`, `validate_task2a_log.txt` | Logs of the training and validation runs behind the saved files |
| `retrain_comparison_log.txt` | Comparison of retraining on two machines, the run sequence behind the saved files, and the sha256 values of the five files in `submissions/` |
