# Team Xception: Tech-Triathlon 2026 Datathon package (Waypoint)

This package solves the three Datathon tasks from the raw CSVs:
- **Task 1:** service minutes and P(late) for each planned order.
- **Task 2A:** total and chilled demand per depot × brand for 10 future weeks.
- **Task 2B:** the peak-day fleet allocation and its written policy.

The raw data is confidential and is **not** included.

## What is in this package and where

| Booklet deliverable | File |
|---|---|
| Final notebook (label construction, preprocessing, training, evaluation; last cell loads the saved models and runs inference for Task 1 and Task 2A) | `Xception_FinalNotebook.ipynb` |
| Prediction files | `submissions/submission_task1.csv`, `submissions/submission_task2a.csv` |
| Peak-day allocation and written policy | `submissions/submission_task2b.csv`, `docs/task2b_policy.md` (supporting calculations: `docs/task2b_appendix.md`) |
| Model files | `models/task1_A.joblib`, `models/task1_B.joblib`, `models/task1_blend.json`, `models/task2a_demand.joblib`, `models/task1_B_no_road_conditions.joblib` |
| Data preprocessing document | `docs/data_preprocessing.md` |
| Architecture diagrams (models, preprocessing, deployment) | `docs/architecture.md`, `docs/architecture_1.png`, `docs/architecture_2.png` |
| AI tool disclosure | `docs/ai_tool_disclosure.md` |
| Experiment notebook | `notebooks/Xception_Experiments.ipynb` |

**`submissions/`.** The three submission files are `submission_task1.csv`, `submission_task2a.csv` and `submission_task2b.csv`. `fallback_task1_no_road_conditions.csv` (Task 1 without road conditions) and `task1_components.csv` (the two pipelines before blending) are supporting files, not submissions.

**`models/`.** The five model files are `task1_A.joblib`, `task1_B.joblib`, `task1_B_no_road_conditions.joblib`, `task1_blend.json` and `task2a_demand.joblib`. The `.joblib` files are pickle-format files loaded with `joblib.load`; the `src` package must be importable (run from this folder), as `src/inference.py` does. The rest of `models/` is validation output (`validation_*.csv`), the 2B solve record and timeline (`task2b_*`), and run logs (`*_log.txt`).

## What is distinctive, and why it matters to a dispatcher

- **Lateness from a route simulator.** Delays carry along a route, so P(late) comes from Monte-Carlo runs of each planned route (start delay, traffic, road disruption, waiting for the window, service time), combined with boosted trees.
- **A fallback for unknown road conditions.** The road-disruption index is only known on the day; a second model without it is shipped, with its measured cost (`docs/road_conditions_note.md`).
- **Never-run orders recovered.** The booklet counts undispatched orders as demand, but the test inputs omit them; 24 are recovered from gaps in the order ids.
- **Demand = schedule × volume per order.** Outlets order on fixed weekdays, so the forecast multiplies a calendar-driven order schedule by a regression for volume per order; it beat the earlier model at all 25 backtest origins.
- **Allocation with proven limits.** The peak-day plan applies the priorities strictly in order; no plan can serve more than 79 orders, the plan serves 77 so that no outlet misses two days running, and releasing two workshop reefers would let every chilled order be served.

## Quick start

Python 3.12 was used. Put the organisers' data folder (the one that contains `General Data`, `Training Data`, `Test Data` and `Submission Templates`) in one of these places:
1. anywhere, with the environment variable `DATA_DIR` pointing to it;
2. a folder named `data` inside this package;
3. a folder named `data` next to this package.

Set up the environment once.

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:PYTHONUTF8 = "1"
$env:DATA_DIR = "D:\path\to\data"      # skip if the data folder is in place 2 or 3
```

Linux or macOS:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export DATA_DIR=/path/to/data            # skip if the data folder is in place 2 or 3
```

Then run, on either system (each line is independent; `train.py` alone rebuilds the models and the three submission files):

```
python train.py                                   # all tasks: writes models/ and submissions/
python validate.py --task 1                       # Task 1 time-fold validation
python validate.py --task 2a                      # Task 2A rolling-origin backtest, final model and benchmark
python -m src.task2b_checker submissions/submission_task2b.csv     # our 7-rule checker for the 2B plan
python -m src.task2b_analysis                     # 2B bounds quoted in the policy -> models/task2b_bounds.json
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 Xception_FinalNotebook.ipynb
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/Xception_Experiments.ipynb
python make_zip.py Xception                       # writes ../Xception_Datathon.zip
```

The final notebook retrains Task 1 and Task 2A itself, so running it after `train.py` trains a second time; that is intended as a demonstration and writes the same files.

`train.py --tasks 2a 2b` runs a subset. `MODELS_DIR` and `SUB_DIR` can redirect the output folders. `src/task2b_checker.py` is the team's own checker. The 2B plan was verified with it, with independently re-implemented checks of the seven rules, and with the organisers' `check_allocation.py`, which reports `FEASIBILITY: PASSED - every rule satisfied.` The organisers' script finds its data in a `data` folder next to itself, so run it from the organisers' dataset folder: `python check_allocation.py <path to this package>/submissions/submission_task2b.csv`.

## Outputs

| File | Content |
|---|---|
| `submissions/submission_task1.csv` | `delivery_id, pred_service_min, pred_late_prob`, template order |
| `submissions/submission_task2a.csv` | `row_id, pred_total_volume_m3, pred_chilled_volume_m3` |
| `submissions/submission_task2b.csv` | `scenario, order_ref, outlet_id, decision, vehicle_id, trip_id` |
| `submissions/fallback_task1_no_road_conditions.csv` | Task 1 predictions of the model that does not use `road_conditions` (not a submission file) |
| `submissions/task1_components.csv` | Pipeline A and pipeline B Task 1 predictions before blending |
| `models/*.joblib`, `models/task1_blend.json` | Fitted models and blend weights |
| `models/task2b_trips.csv`, `task2b_timeline.csv`, `task2b_solution_info.json`, `task2b_bounds.json` | 2B trip table, indicative timeline, solve record, bounds |
| `models/validation_*.csv` | Validation outputs behind every figure below |
| `models/*_log.txt` | Logs of the run that produced the shipped files |

## Layout

| File | Role |
|---|---|
| `train.py` | End-to-end training and submissions |
| `validate.py` | Task 1 time-fold validation; Task 2A rolling-origin backtest |
| `make_zip.py` | Builds the submission zip; refuses to package raw data |
| `src/config.py` | Data folder resolution, output folders, blend weights |
| `src/data.py` | Loading, clock parsing, **label construction**, integrity audit, payday window |
| `src/features_a.py`, `src/features_b.py` | Task 1 feature frames (route structure; mechanism terms) |
| `src/simulator.py`, `src/task1_b.py` | Pipeline B: Monte-Carlo route simulator + LightGBM |
| `src/task1_a.py` | Pipeline A: stage-1 model, simulator, LightGBM / XGBoost / CatBoost ensembles |
| `src/task2a_demand.py` | **Final Task 2A model:** order schedule × expected volume per order; recovery of never-run orders |
| `src/task2a_benchmark.py` | The earlier Task 2A model, kept only as the benchmark in `validate.py` |
| `src/task2b.py` | Lexicographic CP-SAT allocation, trip numbering, indicative timeline |
| `src/task2b_checker.py` | The team's 7-rule checker |
| `src/task2b_analysis.py` | Bounds and what-if solves quoted in the 2B policy |
| `src/inference.py` | Predict from the saved model files |
| `docs/road_conditions_note.md` | Use of `road_conditions` and the measured cost of the fallback |

## Headline validation

All figures come from the shipped files in `models/`. The Task 1 validation files were written one pass before the final regeneration; no Task 1 code changed in between (`models/retrain_comparison_log.txt`), and the final regeneration reproduced the Task 1 submission byte for byte. The four-decimal Task 1 figures are point estimates on two folds of about six weeks each: resampling routes gives 95% intervals of about 0.139 to 0.165 and 0.116 to 0.141 for the log-loss, and 3.44 to 3.68 and 3.59 to 3.85 for the MAE (experiments notebook, section 2.4).

**Task 1** (two time folds, each trained only on earlier data; `validation_task1.csv`)

| Metric | Same season 2025 (4,986 orders) | Last 6 weeks before test (5,461 orders) |
|---|---|---|
| Lateness log-loss: base rate → final blend | 0.5229 → **0.1512** | 0.4076 → **0.1283** |
| Lateness AUC, final blend | 0.9789 | 0.9775 |
| Service MAE in minutes: allowance → final blend | 6.47 → **3.55** | 7.09 → **3.72** |

**Blend weights.** The weights (late 0.4·A + 0.6·B, service 0.3·A + 0.7·B) were fixed by hand and looked at on these same two folds, so the blend's score is not an out-of-sample test of the weights. They are within 0.0001 log-loss and 0.007 minutes MAE of the best weight in each fold (experiments notebook, section 2.1).

**The payday after-effect feature `pay12`** was added late. The same validation without it (`validation_task1_before_pay12.csv`) gave log-loss 0.1517 and 0.1290 and MAE 3.5646 and 3.7282; with it 0.1512, 0.1283, 3.5549 and 3.7167. How much weight these carry (experiments notebook, sections 2.3 and 2.4):
- The overall differences are small next to the sampling uncertainty of the folds. Resampling days, the 95% interval of each of the four overall changes includes zero.
- The evidence for the feature is the pattern it targets. On the first and second day after a payday the service bias fell from about 1.65 to about 0.5 minutes (1.67 → 0.57 and 1.63 → 0.50). The MAE gain on those days is 0.10 minutes in the 2025 fold, where its interval excludes zero (5 such days), and 0.06 minutes in the 2026 fold, where it does not (4 days). On other days the error is unchanged on average.
- In the training data the after-payday effect is clear for Fresh (+0.077 in log service, standard error 0.005) and Style (+0.086, 0.013) and not established for Tech (+0.025, 0.019). The 55 Style validation rows on those days were slightly worse with the feature (MAE 9.43 → 10.22).

**Task 2A** (25 forecast origins in 2025, 10 weeks each, 1,500 scored rows; `validation_task2a_summary.csv`)

| WAPE | Final model | Benchmark (earlier model) |
|---|---|---|
| Total volume, pooled over all rows | **3.06%** | 3.76% |
| Fresh chilled volume, pooled | **2.17%** | 4.23% |
| Origin 2025-03-31 (the test weeks one year earlier), total / chilled | 3.16% / 1.95% | 4.33% / 5.52% |

The final model is better at all 25 origins on both measures. Naive references on the pooled total: recent 8 weeks 7.62%, same week last year 9.19%.

**Task 2B** (`submission_task2b.csv`, `models/task2b_*`)

- 77 of 85 orders served, 8 deferred; 130.96 of 181.6 m³ chilled served; 27 trips on 17 vehicles; all 7 rules pass in our checker and in the organisers' `check_allocation.py`.
- No plan can serve more than 79 orders; 2 chilled orders are given up so that no order deferred yesterday is deferred again.
- On a clock that counts the drive back to the depot, 74 of 77 stops arrive inside their window; the 3 others are on reefers' second trips, the fewest of any reefer plan that serves the same orders (`docs/task2b_policy.md`, section 4).

## Reproducibility

- **Saved models reproduce the shipped CSVs exactly.** `src/inference.py`, loading only the files in `models/`, returns the shipped Task 1 and Task 2A predictions with a maximum absolute difference of 0.0. The notebook's final cell shows this.
- **Retraining on the same machine reproduced them exactly.** `train.py` and the notebook's training cells, run one after the other on the build machine, wrote identical submission files.
- **Retraining on another machine or library build reproduces Task 1 only approximately.** The boosted-tree libraries are multi-threaded and not bit-reproducible across platforms. Measured against an earlier build of the same Task 1 pipeline trained on a different (Linux) machine, before the `pay12` feature was added: up to 1.12 minutes in service time (mean absolute difference 0.04) and up to 0.019 in late probability (mean 0.001) over the 5,014 test orders. Expect differences of that size (`models/retrain_comparison_log.txt`).
- **Task 2A** is ordinary least squares and a deterministic schedule; a refit reproduced the shipped file exactly.
- **Task 2B** uses one solver worker and a deterministic work limit. Repeated solves on the build machine gave the identical file. On other hardware the vehicle and trip labels can differ while the served and deferred orders stay the same, because the last two goals (fewest trips, fewest vehicles) stop at the work limit: an earlier version of this model, solved on two machines, gave identical decisions and different labels.
- Library versions are pinned in `requirements.txt`.

## Runtime

Measured on the build machine (Windows 11, the models use 4 threads) over two or three passes; the ranges show the spread, which was wide because the machine was not always idle. Treat them as approximate; other hardware will differ.

| Step | Minutes |
|---|---|
| `train.py` | 21 to 43 |
| `validate.py --task 1` | 29 to 39 |
| `validate.py --task 2a` | 2 to 4 |
| Final notebook (retrains Task 1 and 2A, solves 2B again, runs the backtest) | 24 to 31 |
| `python -m src.task2b_analysis` | 5 to 7 |
| Experiments notebook | 1 to 2 |
