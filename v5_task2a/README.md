# Task 2A: choosing the demand forecasting model

Team Xception, Tech-Triathlon 2026 Datathon. This folder holds our model selection study for Task 2A (weekly order volume per depot and brand, 10 weeks ahead, total and chilled). It is self-contained: it starts from the raw order files and fits every model itself.

The notebook is the final run of a study we worked on in several rounds. In earlier rounds we had already seen scores on all three sets of weeks, and two candidates and the tuning of the LightGBM models were added after that. The later weeks therefore confirm the choice; they are not a blind test.

## What the notebook does

`Xception_Task2A_ModelSelection.ipynb` follows one line of reasoning, step by step. Each code cell is preceded by why we run it and followed by what we saw and what we decided next.

1. The problem and the booklet's counting rules.
2. Data checks and the six weekly series.
3. What moves demand: closed days, festivals, payday, fixed ordering days.
4. The evaluation design: which weeks are used for choosing and which for checking.
5. Eleven candidates and the rules that keep the comparison fair.
6. Results, and where the candidates differ.
7. Statistical tests of the differences.
8. Residual analysis.
9. Cost against accuracy, and an overfitting check.
10. The choice, confirmed on later weeks.
11. Conclusion and limits.

## Result

Total volume WAPE (lower is better):

| Candidate | Family | Selection origins | Test origins | Later block |
|---|---|---|---|---|
| Bottom-up order regression | Bottom-up | 3.03% | 3.18% | 2.99% |
| Average of the two best | Combination | 3.10% | 3.22% | 2.92% |
| Daily calendar regression per depot and brand | Statistical regression | 3.28% | 3.36% | 2.92% |
| Simple schedule model | Bottom-up | 3.93% | 3.48% | 3.45% |
| Bottom-up order LightGBM | Machine learning | 4.78% | 5.08% | 4.00% |
| Regression with ARMA errors | Time series | 5.42% | 4.58% | 3.56% |
| Weekly calendar regression | Statistical regression | 5.51% | 4.48% | 3.49% |
| LightGBM on weekly calendar features | Machine learning | 5.98% | 5.59% | 4.54% |
| Damped exponential smoothing | Time series | 7.12% | 7.76% | 6.81% |
| Theta method | Time series | 7.18% | 7.82% | 6.80% |
| Mean of the last 8 weeks | Baseline | 7.82% | 7.98% | 8.04% |
| Same week of the previous year | Baseline | 8.26% | 8.55% | 6.82% |

- **Chosen model:** the bottom-up order regression. Every expected order of the horizon gets an expected size from a linear regression on the daily calendar; the orders are then summed per depot, brand and week. Chilled WAPE: 2.07% (selection), 1.97% (test), 2.65% (later block).
- **Tests:** on the selection origins every single model is significantly worse on total volume (Diebold-Mariano test with the Harvey-Leybourne-Newbold correction, Holm-adjusted p between 0.001 and 0.017). The average of the two best is not significantly worse.
- **What we learned:** a daily calendar model is two points ahead of the weekly ones (5.5% to 3.3%), through the daily unit and the festival-specific ramps together, which we did not separate; the outlet level adds a quarter of a point; gradient boosted trees given the same information, as we set them up, are worse than the linear regression.
- **A real alternative:** the daily calendar regression, with a fifth of the fitted values, is within 0.3 points on every set and slightly ahead on the later block.
- **Overfitting:** the chosen model has 2.7% error on its last 10 training weeks and 3.0% on the next 10 weeks.

## Evaluation design

| Set | Forecast origins | Use |
|---|---|---|
| Selection | 15 origins, 6 January to 21 July 2025 | every tuning step and the choice of model |
| Test | 6 origins, 29 September to 8 December 2025 | not used for tuning or for the choice; used to confirm it |
| Later block | 16 February 2026, 6 weeks | the most recent weeks with known orders; not used for tuning or for the choice |

**Controls against leakage.** Every fit uses only orders dated before its origin (asserted in the code). Inputs are fields of `calendar.csv` or quantities computed from the training orders. No constant of our model is set by eye. Tuning uses the selection origins only.

**Rules for a fair comparison.** Same origins, same cleaned data and same forecast rows for all candidates. Every weekly candidate works on volume per operating day. Each candidate with a free setting is tuned on the selection origins from a small grid that was not extended after seeing its results. Two candidates exist to isolate what matters: the daily regression (the same calendar features without outlet information) and the order-level LightGBM (the same information with a more flexible learner).

## Files

| File | Contents |
|---|---|
| `Xception_Task2A_ModelSelection.ipynb` | The study, executed |
| `task2a_candidates.py` | Data loading and cleaning, the candidates, the leakage guards, scores and tests |
| `task2a_demand.py` | The bottom-up order regression |
| `task2a_benchmark.py` | The simple schedule model |
| `results/` | Forecast rows of every candidate for the selection origins, the test origins and the later block (`untouched_forecasts.csv`) |
| `data_clean/` | Cleaned order history and weekly table, written by the notebook. Not in the repository: it is derived from the confidential competition data |

## Running it

```
cd v5_task2a
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 Xception_Task2A_ModelSelection.ipynb
```

The raw data is expected in `../data` (or set `DATA_DIR`). Packages: pandas, numpy, scipy, statsmodels, lightgbm, matplotlib, nbconvert. The run takes about 10 minutes on the build laptop.

## Limits

- The margin between the two leading models is small (within 0.3 points on every set), and about half of it comes from Tech.
- The selection rows cover 38 calendar weeks of 2025, one festival season.
- None of the later weeks is a blind test: we had drafted the bottom-up model before this study while looking at 2025, and we saw scores on the test origins and the later block in earlier rounds. No setting and no choice in the notebook uses those weeks.
- Tech is forecast at 30% error or more by every candidate; it is 3% of the volume.
- The chosen model under-forecasts by 0.45% of volume on the selection origins; this is reported and not corrected.
- The scoring metric of the competition is not published; the study uses WAPE.
