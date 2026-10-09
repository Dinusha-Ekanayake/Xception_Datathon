# Defending the Architecture: Task 1 (Monte Carlo + ML)

These are the points to make to the judges, each backed by evidence from our own runs. All numbers come from `out/run_log.txt`.

## 1. The model follows how the data was produced
- **Delays carry forward along a route.** In 100% of legs, the next leg's actual departure equals the previous stop's leave time. A stop runs late *because* earlier stops ran late, so lateness is a property of the route sequence. A per-row model cannot see this directly. A simulator that rolls the route forward stop by stop captures it by construction.
- **Service time depends on lateness.** A Fresh delivery that arrives late takes about 21–23 min to handle, against about 15–16 min on time. In the simulator, the service model reads the *simulated* late-by and wait for each draw. A late draw therefore gets a longer service time, which makes the next stop later still. This compounding is the behaviour a dispatcher sees on the road.
- **Travel time follows the reference tables.** `planned × 100/speed_index × 100/disruption_index` explains actual travel far better than the plan alone (correlation 0.949 vs 0.892). The simulator recomputes the speed index at the *simulated* departure hour. A delayed departure can therefore move into a slower traffic hour.

## 2. Labels are built exactly as the booklet defines them
- `service_min = leave − max(arrival, window_open)`. The booklet says an early vehicle *waits until the window opens*, and that waiting is not handling. Evidence: early arrivals have a median dwell of 30 min but a median service of only 13 min.
- `late = arrival > window_close`. The booklet defines lateness as *arrival* after close, not departure after close.
- The order-to-leg join on `(route_id, seq)` is 1:1 for all 91,894 dispatched orders. `not_run` orders have no route and are correctly left out.

## 3. Uncertainty is modelled honestly, not assumed
- The noise comes from **out-of-fold** residuals, from a 3-fold fit grouped by route. The simulator therefore samples the real out-of-sample error, not the smaller in-sample error.
- A **route-level random effect** (σ_u estimated by variance decomposition) is added because residuals are correlated within a route (lag-1 correlation 0.50). Without it, a bad day would be treated as independent bad luck at each stop, and the simulator would understate the risk to late stops on long routes.
- The noise is **per brand**, because Style and Tech service times vary far more than Fresh.
- The result: the simulator alone is already almost calibrated, with a mean holdout P(late) of 0.136 against an observed 0.131 in the smoke test.

## 4. The ML corrector fixes what the simulator gets wrong, without leakage
- The corrector learns from **out-of-fold simulator outputs**: each time block is simulated by a simulator that never saw it. A simulator that has seen its rows is over-confident on them, and a corrector trained on that output would trust it too much at test time.
- The corrector's most important feature is `sim_p_late` (65% of gain), followed by the simulated late-by quantiles (about 27%). The corrector is *refining* the simulator, not ignoring it. It adds outlet-specific and calendar effects that the simulator's noise model averages away.

## 5. Each part adds measurable value (forward holdout, 2026-01-03 → 02-14)
| Step | Late log-loss | Service MAE | Service RMSE |
|---|---|---|---|
| Dispatcher allowance + base rate (B0) | 0.4047 | 7.05 | 11.65 |
| Outlet history (B1) | 0.3025 | 5.23 | 8.97 |
| Plain LightGBM, same features, no simulator (B2) | 0.1347 | 3.87 | 6.57 |
| Simulator alone (M1) | 0.1391 | 3.85 | 6.41 |
| **Simulator + corrector (final)** | **0.1278** | **3.80** | **6.38** |

- The simulator alone is already competitive with a tuned black-box model, and it is built from interpretable parts.
- The combination beats both: log-loss is 5.1% lower than plain LightGBM and 8.1% lower than the simulator alone. This shows the two approaches carry *complementary* information.
- Compared with what the business uses today (the service allowance table), service MAE falls by 46%.

## 6. No overfitting
| | Late log-loss | Service MAE |
|---|---|---|
| In-sample (dev) | 0.1286 | 3.88 |
| Time-blocked CV (dev) | 0.1455 | 4.17 |
| **Forward holdout** | **0.1278** | **3.80** |

- The holdout score is as good as the in-sample score, so the model is not memorising its training data.
- The CV folds are stable (log-loss 0.141–0.155). CV is a little worse only because its blocks contain the 2024/25 festival peaks, which are harder than January–February.
- Model capacity is controlled throughout: every tree count is set by **forward-in-time** early stopping, leaves are capped at 31 for the classifier with at least 100 samples per leaf, and no hyper-parameter or objective was tuned on the holdout. The L1/L2 service blend was chosen on dev CV.
- The model is calibrated. Every probability bin on the holdout matches the observed rate within about 0.05 (for example, predicted 0.506 → observed 0.552, predicted 0.987 → observed 0.990). A probability like 0.7 can therefore be read literally.

## 7. Fast enough for production
- Inference on the full test set (5,014 orders, 1,381 routes, 100 Monte Carlo draws each) takes **2.5 s on a CPU**, about 0.5 ms per order. A single route takes 81 ms. The model file is 2.9 MB.
- Full retraining takes about 4 minutes, so monthly retraining is cheap.

## 8. Useful to the business, not only accurate
- The simulator can answer **what-if questions**: move the departure 15 minutes earlier, swap two stops, or ask what happens if a road is disrupted (set `disruption_index`). Each one is a re-simulation of under 0.1 s. A plain classifier can only score a plan; it cannot suggest how to improve one.
- It gives full **distributions**, not just point estimates: P90 late-by and service-time spread. A dispatcher can use these to build buffers.
- Every component maps to an operational concept (departure discipline, traffic, outlet handling), so a planner can see *why* a stop is flagged.

## 9. Within the rules
- No pre-trained models, no external APIs and no AutoML. Every model is trained from scratch on the supplied data with open-source LightGBM.
- Only information available **before departure** is used: planned times, the calendar, the road-condition feed (published for the test dates) and the reference tables. Actual times appear only as training targets.

## Expected questions and answers
- **"Why not just one big gradient-boosted model?"** We built one (B2). It scores worse on the holdout (log-loss 0.1347 vs 0.1278), it cannot propagate delays along a route, and it cannot run what-if scenarios.
- **"Isn't Monte Carlo slow?"** It is vectorised across all routes and draws: 2.5 s for the whole test set.
- **"How do you know the probabilities are right?"** The calibration table above, plus a Brier score of 0.040.
- **"Where does it struggle?"** Style and Tech service times (holdout MAE 10.3 and 15.5 min). These brands have few deliveries (2.7k and 1.7k training stops) and naturally long, variable unloading. Their lateness is still well predicted (AUC 0.987 and 0.993).

## Comparison with the other models (see `model_comparison.md`)
- On the same 5,173 unseen deliveries, our model beats the statistical baseline by a wide margin. Against the single LightGBM, it has lower service error for every brand and 13 fewer false alarms, while catching 12 fewer late deliveries.
- Our earlier 2-pipeline blend is slightly more accurate: 0.14 min better on service time and 0.2 percentage points better on the late/on-time call. We chose the simpler model anyway. It uses 6 trained models instead of 11 or more, and 1 library instead of 3. Its file is 11× smaller, it predicts 2–3× faster and trains 7–10× faster. It needs no special library versions; the blend would not load without a separate Python 3.12 environment. It also supports "what-if" route planning.
- **Hypothesis tests (`significance_test.md`):** on lateness, the blend's advantage is not statistically significant (p = 0.24 and 0.18). On service time, its 0.14-min advantage is significant but practically equivalent: the whole CI lies inside a ±1-min margin, the resolution of the data. If asked: "Yes, the blend is detectably better on service time, by about 8 seconds per delivery. That is below the data's 1-minute resolution and doesn't change any dispatch decision."

## "You treat outlet and vehicle IDs as numbers. Isn't that wrong?"
- **Yes, that is how the final model handles them, and we tested the alternative.** All 11 text columns (brand, district, `outlet_id`, `vehicle_id`, and so on) are stored as integer codes.
- **For two-value columns it makes no difference.** A split on "code ≤ 0" is the same as "is it X?".
- **For `outlet_id` (120 values), `vehicle_id` (60) and `district` (12), the trees can only split by ranges.** This still carries meaning, because outlet IDs are numbered in blocks by brand and district, so neighbouring codes are similar outlets.
- **The model needs these IDs less than it seems.** It already receives each outlet's properties (dock type, parking, window, district, brand), and the simulator's outputs carry most of the signal: 65% of the late model's gain and 93% of the service model's.
- **The test (`cat_experiment.py`, same dev fit and holdout).** We switched these columns to LightGBM's native category handling:

| | Service error | Late log-loss | Late caught | False alarms | Dev training time |
|---|---|---|---|---|---|
| Integer codes (final) | 3.80 min | 0.1278 | 481 | 91 | ~4 min |
| Native categories | 3.77 min | 0.1279 | 468 | 84 | 63 min |

- **What the test showed:**
  - Service time improved by 0.03 min (about 2 seconds).
  - Lateness did not change.
  - Training became about 15× slower, because each simulation step must convert millions of rows.
- **We kept integer codes.** Native categories bring no meaningful gain and a large cost.
