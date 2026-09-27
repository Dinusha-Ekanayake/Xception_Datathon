# Tech-Triathlon 2026 Datathon package (Waypoint)

This package solves all three Datathon tasks end-to-end from the raw CSVs:
- **Task 1**: per-order service minutes and P(late).
- **Task 2A**: 10-week depot × brand total and chilled demand.
- **Task 2B**: peak-day fleet allocation.

The raw data is **not** included (it is confidential). Point `DATA_DIR` at the folder that contains `General Data/`, `Training Data/`, `Test Data/` and `Submission Templates/`.

## Quick start

```bash
pip install -r requirements.txt                       # Python 3.11
export DATA_DIR=/path/to/data                          # default: /home/user/Temp/data
python train.py                                        # all tasks -> models/ and submissions/
python validate.py --task 2a                           # 2A rolling-origin backtest (~1 min)
python validate.py --task 1                            # Task 1 time-fold validation, A/B/blend/fallback (~6 min)
python -m src.check_allocation submissions/submission_task2b.csv   # independent 7-rule checker
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 TeamName_FinalNotebook.ipynb
python make_zip.py "<Team>"                            # -> ../<Team>_Datathon.zip (renames the notebook)
```

`models/` and `submissions/` are git-ignored (the repo is public and the data is confidential). `make_zip.py` packages them from disk, so always build the zip from the working tree.

Optional environment variables: `MODELS_DIR`, `SUB_DIR`, `N_THREADS`.

## Outputs

| File | Content |
|---|---|
| `submissions/submission_task1.csv` | `delivery_id, pred_service_min, pred_late_prob` (template order) |
| `submissions/submission_task2a.csv` | `row_id, pred_total_volume_m3, pred_chilled_volume_m3` |
| `submissions/submission_task2b.csv` | `scenario, order_ref, outlet_id, decision, vehicle_id, trip_id` |
| `submissions/fallback_task1_no_road_conditions.csv` | Task 1 predictions from the model that does not use `road_conditions` |
| `submissions/task1_components.csv` | A-side and B-side Task 1 predictions before blending |
| `models/*.joblib` | Fitted models: Task 1 A, B and fallback; Task 2A |
| `models/task1_blend.json` | Blend weights |
| `models/task2b_*` | 2B solve record and trip table |
| `models/validation_*.csv` | Validation outputs |

## Layout

**Scripts at the root**

| File | Role |
|---|---|
| `train.py` | End-to-end training and submissions |
| `validate.py` | Time-fold and rolling-origin validation |
| `check_allocation.py` | Copy of the 2B checker, runnable from the root |
| `TeamName_FinalNotebook.ipynb` | Label evidence, training, evaluation, 2B analysis, and a final cell that loads the saved models and runs inference |

**`src/` modules**

| Module | Role |
|---|---|
| `config.py` | Paths (`DATA_DIR`) and blend weights |
| `data.py` | Loading, time parsing, **label construction** and integrity audit |
| `features_b.py` | Mechanism-based features (Agent B) |
| `features_a.py` | Route-structure features (Agent A) |
| `simulator.py` | Agent B Monte-Carlo route simulator |
| `task1_b.py` | Simulator + LightGBM hybrids (B side) |
| `task1_a.py` | Stage-1 model + simulator + LGBM/XGB/CatBoost ensembles (A side) |
| `task2a.py` | A-fest totals + B Tweedie GLM chilled share |
| `task2b.py` | Lexicographic CP-SAT with timeline repair |
| `check_allocation.py` | Independent 7-rule checker |
| `inference.py` | Predict from the saved models |

**`docs/`**

| File | Content |
|---|---|
| `data_preprocessing.md` | Data preparation, labels, cleaning and features, with the reasons |
| `architecture.md` | Mermaid pipeline and deployment diagrams |
| `task2b_policy.md` | 2B written prioritisation policy (about one page) |
| `road_conditions_note.md` | Use of `road_conditions` and the measured cost of the fallback |
| `ai_tool_disclosure.md` | AI tool disclosure. **The team must complete its section.** |

## Headline validation

| Task | Metric | Baseline | Final |
|---|---|---|---|
| 1: lateness | log-loss, same season 2025 / last 6 weeks | 0.52 / 0.41 (base rate) | **0.1516 / 0.1290** (AUC 0.979 / 0.977) |
| 1: service | MAE in minutes | 6.47 / 7.09 (allowance) | **3.56 / 3.73** |
| 2A | WAPE over 17 origins × 10 weeks, total / chilled | 7.9% (recent 8 weeks) / – | **4.15% / 4.39%** |
| 2B | Orders served | at most 79 possible | **77 served / 8 deferred**, 130.96 m³ chilled, 27 trips on 14 vehicles; all 7 rules pass; no order deferred two days running |

## Runtime (4 CPUs)

| Step | Time |
|---|---|
| `train.py` | 9.4 min measured (Task 1 about 4 min, 2B about 5.5 min, 2A seconds) |
| `validate.py --task 1` | 5.9 min measured |
| Notebook | 10.9 min measured, with full live training (Task 1 A + B refit, 2A, 2B solve); submissions reproduce byte-identical |

## Reproducibility

- All random seeds are fixed.
- The 2B CP-SAT solver uses one worker with a deterministic time budget, so repeated runs give the identical plan.
- `train.py` reproduces the agreed Task 1 and Task 2A submissions bit-for-bit (max abs diff 0.0000).
- Task 2B gives the same served/deferred decisions and objective values as the agreed plan (77 / 8, 130.96 m³ chilled, 27 trips). Its vehicle labels come from the deterministic solve, which uses 14 vehicles instead of 18.
- The notebook's final cell re-runs inference from the saved models and matches the submissions exactly.
