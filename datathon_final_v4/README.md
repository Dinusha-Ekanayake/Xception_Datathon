# Team Xception: Tech-Triathlon 2026 Datathon (Waypoint Group)

This package predicts service time and lateness for every planned delivery (Task 1), forecasts weekly demand per depot and brand for 10 weeks (Task 2A), and allocates the Peliyagoda fleet on a peak day under a written policy (Task 2B).
Every model is trained from the supplied CSV files by the code in this folder.
The raw data is confidential and is not included.

## Deliverables

| Deliverable (Challenge Booklet) | File |
|---|---|
| Final notebook | `Xception_FinalNotebook.ipynb` (last cell loads the saved models and runs inference for Task 1 and Task 2A) |
| Supporting notebooks | `notebooks/Xception_EDA.ipynb` (exploratory analysis: table previews, integrity checks, feature dictionary, error breakdowns, and further checks of start delays, travel times, the demand schedule and Tech demand), `notebooks/Xception_Experiments.ipynb` (model experiments: label definitions, blend and fallback, inference of never-run orders, comparison models, hypothesis tests, robustness checks) |
| Prediction files | `submissions/submission_task1.csv`, `submissions/submission_task2a.csv` |
| Peak day allocation and policy | `submissions/submission_task2b.csv`, `docs/task2b_policy.md` (one page), `docs/task2b_trip_sheet.md`, `docs/task2b_appendix.md` |
| Model files | `models/` (five model files as written by `train.py`, and standard pickle `.pkl` copies of the four model objects; contents described in `models/README.md`) |
| Data preprocessing document | `docs/data_preprocessing.md` |
| Architecture diagrams | `docs/architecture.md` with `architecture_1.png` (models and preprocessing), `architecture_2.png` (deployment), `architecture_3.png` (route simulator) |
| AI tool disclosure | `docs/ai_tool_disclosure.md` |
| Demo video | Unlisted YouTube link, submitted with the form |

The policy, the trip sheet, the preprocessing document, the architecture page and the AI tool disclosure are also provided as PDF next to the `.md` files. `docs/road_conditions_note.md` describes the use of `road_conditions.csv` and the fallback model. `submissions/fallback_task1_no_road_conditions.csv` and `submissions/task1_components.csv` are supporting files, not submissions.

**Checking the predictions without retraining.** `python -m src.inference --check` loads the saved models, predicts every test row and confirms that `submission_task1.csv`, `submission_task2a.csv` and the fallback file are identical to the files in `submissions/` (5 seconds on an 8-thread Linux laptop; add `--format pkl` to use the `.pkl` copies). Set `DATA_DIR` first (see How to run).

## Approach

- **Late risk stops before departure.** A delay at one stop carries to the next, so P(late) is obtained by simulating each planned route 1,000 times (start delay, traffic, road disruption, waiting for the window, service time) and combining the result with gradient boosted trees. The dispatcher receives a late probability and a service time per stop.
- **A fallback when road conditions are unknown.** The disruption index is known only on the day. A second model without it is provided, with its measured cost.
- **Demand as order schedule x volume per order.** Outlets order on fixed weekdays, so the forecast multiplies a calendar-driven schedule by a regression for volume per order; the chilled regression gives recent orders more weight (half-life one year), because chilled order size drifts. Never-run orders count as demand; 24 that are absent from the test inputs are inferred from gaps in the order numbers.
- **Allocation with proven bounds.** No plan can serve more than 79 of the 85 orders. The plan serves 77 so that no outlet is deferred on two consecutive runs, and states the cost of that choice. Among the plans that are equally good on every goal, it takes the one with the fewest late arrivals.
- **One constraint across the tasks.** In the order history, 1,911 of the 1,956 orders not dispatched on their order date are Peliyagoda chilled orders. The same resource, refrigerated vehicles at Peliyagoda, limits the peak day; releasing two workshop reefers serves every chilled order.

## Results

All figures are in `models/validation_*.csv`. Task 1 uses two time folds, each trained only on earlier data. The same season fold (2025-02-17 to 2025-03-29) resembles the test period and is reported first; the last six weeks before the test period (2026-01-01 to 2026-02-14) have a lower late rate (13.3% against 21.5%).

| Task 1, final blend | Same season 2025 (4,986 orders) | Last 6 weeks (5,461 orders) |
|---|---|---|
| Lateness log loss (base rate to blend) | 0.523 to **0.151** | 0.408 to **0.128** |
| Lateness AUC | 0.979 | 0.978 |
| Service time MAE, minutes (planning allowance to blend) | 6.47 to **3.55** | 7.09 to **3.72** |

Route resampling 95% intervals: log loss 0.138 to 0.165 and 0.117 to 0.139; MAE 3.44 to 3.69 and 3.58 to 3.87 (final notebook, section 8.8). A LightGBM model without the route simulator scores log loss 0.161 and 0.137 and MAE 3.60 and 3.79 on the same folds (section 8.5).

The two folds also guided model choices, so the figures above are development validation scores. A third window that guided no decision (2025-08-18 to 2025-09-27, 5,016 orders, late rate 11.7%) was scored afterwards with the design unchanged: log loss 0.117 (base rate 0.386), AUC 0.979, service MAE 3.28 minutes (planning allowance 6.02). By brand over the two folds the service MAE is 3.3 minutes for Fresh, 9.9 for Style and 12.5 for Tech (`notebooks/Xception_Experiments.ipynb`, section 9).

| Task 2A, 25 forecast origins in 2025, 10 weeks each | Final model | Benchmark model | Other methods |
|---|---|---|---|
| Total volume WAPE, pooled | **3.05%** | 3.76% | LightGBM on calendar features 6.99%; damped exponential smoothing 7.10%; mean of the last 8 weeks 7.62%; same week of the previous year scaled by operating days 8.56% |
| Fresh chilled volume WAPE, pooled | **2.12%** | 4.23% | - |

**Task 2B.** 77 of 85 orders served, 8 deferred; 130.96 of 181.63 m³ chilled served; 27 trips on 17 vehicles; all 7 feasibility rules are satisfied in the team's rule checker (`src/task2b_checker.py`) and in the organisers' `check_allocation.py`, which reports `FEASIBILITY: PASSED - every rule satisfied.` (run it from the organisers' dataset folder: `python check_allocation.py <path to this package>/submissions/submission_task2b.csv`). Of the 20 reefer plans that tie on every allocation goal, the plan with the fewest late arrivals on the indicative timeline is chosen: 3 stops, all on reefers' second trips (`docs/task2b_policy.md`, section 4).

**Limitations.**
- *Tech demand.* WAPE is 28.0% for Tech, which carries about 3% of the volume; it is the lowest of the methods tested (next: the benchmark model, 28.7%). Most of it cannot be forecast: a forecast that knew the number of Tech orders of every week in advance, multiplied by the depot's average order size, would still have a WAPE of 17.1% on the same backtest rows (EDA notebook, section 11).
- *Road conditions.* Without the disruption index the lateness log loss of the simulator-LightGBM pipeline (B) rises from 0.152 to 0.238 (same season) and from 0.129 to 0.166 (last six weeks).
- *Model choice.* The submitted Task 1 prediction is the blend of the two pipelines: it has the best value of every metric of `models/validation_task1.csv` in both folds (log loss, Brier score, AUC, MAE, RMSE), and the scoring metric is not disclosed. Its margin over the simulator-LightGBM pipeline (B) alone is small and shows no detectable difference on lateness: log loss 0.151 against 0.152 (the interval of the difference includes zero, and the gap is as large as the variation between simulation seeds) and service MAE 0.015 to 0.030 minutes lower (final notebook, section 8.5). The route simulator alone already reaches AUC 0.978 and 0.976. The blend weights were set on the same two folds. For deployment, pipeline B alone is the simpler choice: it trained in 0.8 minutes against 13.2 minutes for the boosted-ensemble pipeline (A) on the build machine. The comparison is tabulated in `docs/architecture.md`, section 1.
- *Tuning.* Hyperparameters and blend weights were set by hand on the two validation folds, without an automated search. The results do not hinge on them: five alternative settings of pipeline B (15 or 63 leaves, learning rate 0.05, at least 100 rows per leaf, 1,000 simulator paths) change the lateness log loss by at most 0.0007 and the service MAE by at most 0.010 minutes, less than the variation between simulation seeds (`models/validation_final_checks.csv`, `models/validation_robustness.csv`).
- *Uncertainty outputs.* The simulated 90th-percentile arrival time covers 90% of actual arrivals on the validation legs. The 80% demand band covers 76% of later backtest weeks (Style 70%), so it is slightly too narrow.
- *Simulation noise.* Between 300 and 1,000 simulator paths and three seeds the fold log loss varies by up to 0.001, as much as the gap between the blend and pipeline B.
- *New outlets, vehicles and districts.* An outlet or vehicle that does not occur in the training routes is scored with the identity of a similar known one, with a warning (16 of the 60 vehicles, all ambient trucks, never ran a training route); a district without traffic and travel data stops the scoring until the models are retrained (`src/inference.py`; `docs/architecture.md`, section 2). The test files contain neither.

## How to run

Python 3.12. Place the organisers' data folder (containing `General Data`, `Training Data`, `Test Data`, `Submission Templates`) in `data/` inside or next to this package, or set `DATA_DIR`.

```powershell
# Windows (PowerShell)
python -m venv .venv; .venv\Scripts\Activate.ps1; pip install -r requirements.txt
$env:PYTHONUTF8 = "1"; $env:DATA_DIR = "D:\path\to\data"
```

```bash
# Linux or macOS
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
export DATA_DIR=/path/to/data
```

```
python -m src.inference --check          # no retraining: rebuild the submitted files from the saved models and compare
python train.py                          # trains all models; writes models/ and submissions/
python validate.py --task 1              # Task 1 time fold validation
python validate.py --task 2a             # Task 2A rolling origin backtest
python -m src.task2b_checker submissions/submission_task2b.csv
python -m src.task2b_analysis            # Task 2B bounds -> models/task2b_bounds.json
python -m src.final_checks               # changes examined and not adopted -> models/validation_final_checks.csv
python -m src.robustness_checks          # robustness of the validation claims -> models/validation_robustness.csv
python -m src.export_pickle              # .pkl copies of the model files, checked like --check above
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 Xception_FinalNotebook.ipynb
```

Measured on the build machine (Windows 11 laptop, 4 threads, with other programs running): `train.py` 39 minutes, `validate.py --task 1` 96, `validate.py --task 2a` 2.5, `src.task2b_analysis` 6.5, `src.final_checks` 22, `src.robustness_checks` 35. The final notebook retrains the Task 1 and Task 2A models and solves Task 2B again; it ran in 112 minutes in the build sequence and in 28 minutes when run alone. The experiments notebook runs in about 5 minutes and the EDA notebook in under one. On an 8-thread Linux laptop, `train.py`, the two validation runs and `src.task2b_analysis` took 9, 8, 1.5 and 1 minutes and the final notebook 9 minutes; run time depends strongly on the hardware.

## Notes

- **Team name.** "Xception" is the team name; no pre-trained model is used.
- **Model file format.** `train.py` writes the models with joblib, which keeps numpy arrays outside the pickle stream: load the `.joblib` files with `joblib.load`. The `.pkl` files hold the same objects in the standard pickle format (`pickle.load`); `python -m src.export_pickle` writes them from the `.joblib` files and checks that they reproduce the submitted files. Load either kind from this folder so that the `src` package is importable (`src/inference.py`), and only from a trusted source.
- **Reproducibility.** Every `.joblib` model, submission, validation file, log and notebook output comes from one build on one Windows machine, run in this order: `train.py`, `validate.py --task 1`, `validate.py --task 2a`, `src.task2b_analysis`, `src.final_checks`, then the experiments, EDA and final notebooks; `src.robustness_checks`, the `.pkl` copies and a further execution of the three notebooks followed on the same machine (`models/retrain_comparison_log.txt`). The saved models reproduce the submitted Task 1 and Task 2A files exactly (`python -m src.inference --check`). The final notebook retrains all models and solves Task 2B again; all five files in `submissions/` were byte-identical before and after it, and the Task 1 file is byte-identical to the one produced by an earlier build on the same machine.
- **Differences between operating systems.** The package runs on Windows, Linux and macOS, and the saved models give the same predictions on each. Retraining on another machine is close but not bit-for-bit:
  - *Task 1.* The boosted tree libraries are multi-threaded, so a retrained model differs slightly. Between this Windows build and a build of the same code on Linux, the predictions for the 5,014 test orders differ by at most 0.81 minutes in service time (mean 0.036) and 0.012 in late probability (mean 0.0006); the validation log loss is equal to four decimals and the service MAE differs by 0.001 minutes.
  - *Task 2A.* The forecasts are numerically identical on both systems.
  - *Task 2B.* The served and deferred orders, the trips and the refrigerated-vehicle assignment are the same on both systems. Which ambient vehicle of a given size carries a trip is not unique, so the vehicle labels of ambient trips can differ, as can the numbering of two trips of one vehicle to the same district; every such plan is equally good on all stated goals and passes the feasibility checks.
  - *Line endings.* The CSV files are written with the line endings of the build machine (CRLF here). The repository stores the files in `submissions/` byte for byte, so their sha256 values are the same after checkout on any system.
- **Library versions** are pinned in `requirements.txt`.
