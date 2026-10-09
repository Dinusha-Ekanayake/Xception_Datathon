# v5, Task 2A: choosing the demand forecasting model

This folder is a model selection study for Task 2A (weekly demand per depot and brand, 10 weeks ahead). It is kept apart from the submitted package: nothing in `datathon_final_v4/` is changed or read when it runs, and the submitted `submission_task2a.csv` is not affected.

## What it does

Starting from the raw order files, the notebook fixes the evaluation design before any model is fitted, compares ten candidates and the average of the two best, tests the differences, examines the residuals of the leader, weighs accuracy against cost, and then scores the chosen model on weeks that played no part in any choice.

## Result

| Candidate | Family | Selection origins, total WAPE | Test origins, total WAPE | Untouched block, total WAPE |
|---|---|---|---|---|
| Order schedule x volume per order (constants from training data) | Bottom-up | 3.03% | 3.18% | 2.99% |
| Average of the two best | Combination | 3.32% | 3.21% | 3.15% |
| Benchmark schedule model | Bottom-up | 3.93% | 3.48% | 3.45% |
| Regression with AR(1) errors | Time series | 5.43% | 4.52% | 3.58% |
| Weekly calendar regression | Statistical regression | 5.51% | 4.48% | 3.49% |
| Damped exponential smoothing | Time series | 7.12% | 7.76% | 6.81% |
| Theta method | Time series | 7.18% | 7.82% | 6.80% |
| Mean of the last 8 weeks | Baseline | 7.82% | 7.98% | 8.04% |
| Same week of the previous year | Baseline | 8.26% | 8.55% | 6.82% |
| LightGBM on weekly calendar features | Machine learning | 8.66% | 4.94% | 3.93% |

- **Chosen model:** order schedule x volume per order, the model family of the submitted forecast. Chilled WAPE: 2.07% (selection), 1.97% (test), 2.65% (untouched block).
- **Tests:** on total volume every other candidate is significantly worse on the selection origins (Diebold-Mariano test with the Harvey-Leybourne-Newbold correction, Holm-adjusted p between 0.0005 and 0.022).
- **Overfitting:** the chosen model has 2.7% error on its last 10 training weeks and 3.0% on the next 10 weeks. LightGBM has 2.3% and 9.6%.
- **Effect on the submission:** none. With its three constants computed from training data only, the model scores 3.03%, 3.18% and 2.99% on the three sets, against 3.04%, 3.09% and 2.99% with the constants as submitted. The refit reproduces the package's published 3.05% and 2.12% over 25 origins.

## Evaluation design

| Set | Forecast origins | Use |
|---|---|---|
| Selection | 15 origins, 6 January to 21 July 2025 | every tuning step and the choice of model |
| Test | 6 origins, 29 September to 8 December 2025 | scored once, after the choice |
| Untouched block | 16 February 2026, 6 weeks | the Task 1 test period, which no rolling window of the package reaches |

Controls against leakage: every fit uses only orders dated before its origin (asserted in the code); inputs are fields of `calendar.csv` or quantities computed from the training orders; the constants of the bottom-up model are computed from the training orders of each origin; tuning uses the selection origins only; no forecast saved by an earlier version is read.

## Files

| File | Contents |
|---|---|
| `Xception_Task2A_ModelSelection.ipynb` | The study, executed: 11 sections, each with a chart, a reading and the reason for the next step |
| `task2a_candidates.py` | Data loading and cleaning, the candidate models, the leakage guards, scores and tests |
| `task2a_demand.py`, `task2a_benchmark.py` | Unchanged copies of the two Task 2A modules of `datathon_final_v4/src/`, so the folder runs on its own |
| `results/` | Forecast rows of every candidate for the selection origins, the test origins and the untouched block |
| `data_clean/` | Cleaned order history and weekly table, written by the notebook. Not in the repository: it is derived from the confidential competition data |

## Running it

```
cd v5_task2a
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 Xception_Task2A_ModelSelection.ipynb
```

The raw data is expected in `../data` (or set `DATA_DIR`). The packages are those of `datathon_final_v4/requirements.txt`. The run takes about 7 minutes on the build laptop.

## Limits

- Tech is forecast at about 30% error by every candidate; it is 3% of the volume.
- The chosen model under-forecasts by 0.45% of volume on the selection origins; this is reported and not corrected.
- The test origins were part of the 25 origins used when the submitted model was developed. They are unseen for every tuning step and for the choice made in this study. The untouched block is clean but covers one origin and six weeks.
- Neighbouring forecast origins overlap, so 15 origins are fewer than 15 independent tests; the tests allow for this at the price of power.
- The scoring metric of the competition is not published; the study uses WAPE.
