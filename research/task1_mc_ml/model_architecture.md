# Task 1 Model Architecture: Monte-Carlo Route Simulator + ML Correction

**Task (Challenge Booklet, Datathon Task 1):** for every planned delivery (`delivery_id`), before the vehicle leaves, predict
- `pred_service_min`: handling time at the outlet, in minutes
- `pred_late_prob`: the probability of arriving after the outlet's delivery window closes

**Model:** a **Monte-Carlo route simulator** (layer 1) replays every planned route 1,000 times, so delays carry from stop to stop. A **LightGBM correction layer** (layer 2, 4 models) learns what the simulator gets wrong. The final prediction combines the two.

| | |
|---|---|
| Model file | `task1_mc_ml_model.joblib` (9.55 MB; an identical `.pkl` copy is included, because the kick-off session asked for `.h5`/`.pkl`) |
| Submission | `submission_task1.csv`: 5,014 rows, template columns and row order unchanged |
| Training data | 91,894 labelled route legs, 2024-01-01 to 2026-02-14 |
| Held-out test score | Lateness log-loss **0.1287** (base rate 0.4076), AUC **0.977**, service MAE **3.74 min** (planner allowance 7.09) |
| Inference | About 0.1 s per day of stops; about 30 ms per route (model only) |
| Libraries | numpy, pandas, lightgbm. No pre-trained model and no external API. |

---

## 1. Labels

Neither target is a column in the data. Both are built from the actual times in `route_legs_train.csv`, following the Booklet's rules:

| Label | Definition | Evidence for it (from the team's data analysis) |
|---|---|---|
| `svc` (service minutes) | `leave_outlet_time − max(arrival_time, window_open_time)` | The Booklet says an early vehicle waits for the window. Raw dwell time rises with the minutes waited at a slope of **0.93**, so the wait is subtracted. After that the slope is −0.07, and medians are 13 vs 15 min. |
| `late` | 1 if `arrival_time > window_close_time` (strict) | A service-time model without a late term leaves a jump in its residual at window close: −0.062 just before, **+0.166** just after. Lateness is therefore defined by arrival vs close. 279 arrivals exactly at the closing minute are counted as on time (0.3% of labels). |

The join between orders and route legs is one-to-one on `(route_id, seq_in_route) = (route_id, seq)`. The 413 `not_run` orders have no leg and are excluded. Late base rate: 19.6%. Service time: median 15, mean 19.0, max 428 min. Long service times are real long unloads and are kept.

---

## 2. Architecture overview

```
 INPUTS (planned information only)
 task1_test_inputs.csv · route_legs_test.csv · calendar · outlets · service_allowance · traffic_speed
 road_conditions · district_travel · vehicles
        │
        ▼
 FEATURE LAYER  (final_model/features.py)
   join order ↔ leg · clock times → minutes · payday + 2 days after (pay12) · festival ramps
   expected travel = planned × 100/speed × 100/disruption · slack to window · cumulative excess/waits/units
   GUARDS: outlet missing in master → window from order row · road row missing → district mean + flag
           district missing in speed table → all-district hourly speed
        │
        ▼
 FEED CHECK (per date): whole road feed missing? ── yes ──► FALLBACK STACK (same structure, trained
        │ no                                               with disruption = 100)
        ▼
 ┌─ LAYER 1  MONTE-CARLO ROUTE SIMULATOR  (final_model/simulator.py) ─────────────────────────┐
 │ 1,000 runs per route, fixed seed. Per stop:                                                 │
 │   leave depot (planned + sampled start delay) → travel → arrive → late? → serve → depart   │
 │ outputs: p_sim · simulated service (median, mean) · arrival mean & 90th pct · margin · mu0  │
 └───────────────┬─────────────────────────────────────────────────────┬───────────────────────┘
                 │ 6 simulator outputs                                  │ p_sim
                 ▼                                                      │
 ┌─ LAYER 2  ML CORRECTION  (final_model/pipeline_b.py, LightGBM) ────┐ │
 │ 42 planned + 6 simulator features ─► svc_l1  (absolute error)      │ │
 │ 42 planned + 6 simulator features ─► svc_l2  (squared error)       │ │
 │ 42 planned features only          ─► late_direct  (log-loss)       │ │
 │ 42 planned + 6 simulator features ─► late_hybrid  (log-loss)       │ │
 └───────────────┬────────────────────────────────────────────────────┘ │
                 ▼                                                      ▼
 COMBINE   pred_service_min = max(1, ½ (svc_l1 + svc_l2))
           pred_late_prob   = clip( ⅓ (p_sim + late_direct + late_hybrid), 0.0005, 0.9995 )
        │
        ▼
 OUTPUT  submission_task1.csv  (+ component predictions, arrival window, flags in checks/submission_details_components.csv)
```

---

## 3. Layer 1: the Monte-Carlo route simulator

### 3.1 Why simulate

A route is a chain of stops. The vehicle waits if it is early, serves more slowly if it is late, and leaves for the next stop only when service ends. **A delay at one stop pushes back every later stop.** A model that looks at one stop at a time cannot see this chain. The simulator models it directly.

### 3.2 One simulated run

```
depart  = planned departure + start delay ~ empirical pool (25,198 observed route starts; mean 7.7, median 6 min)
for each stop k on the route:
    speed   = traffic_speed[district, hour of the SIMULATED departure, monsoon]
    travel  = planned_travel × 100/disruption[district, date] × weekday factor × 100/speed × exp(ε)
              ε ~ empirical travel residuals of that district
    arrive  = round(depart + travel)
    late    = arrive > window_close                                   → counts towards p_sim
    log(s)  = μ0(stop) + 0.251·late + route effect + residual         (late ⇒ service × 1.285)
    service = max(1, round(exp(log s)))
    depart  = max(arrive, window_open) + service                     → start of stop k+1
```

### 3.3 Statistical models inside the simulator (all fitted from the training legs)

| Component | Model | Fitted values |
|---|---|---|
| Travel | Multiplicative physics model: planned × 100/speed × 100/disruption. The exponents were measured at **−0.995 and −1.003**, so the formula holds almost exactly. | Weekday factors Mon 1.018 · Tue 0.963 · Wed 0.949 · Thu 0.961 · Fri 1.012 · **Sat 1.108** |
| Travel noise | Empirical residual distribution per district (bootstrap) | Spread ≈ 0.12–0.15; **0.35 in the hill districts** (Badulla, Nuwara Eliya) |
| Service time | **Linear mixed-effects model** on log service time: 31 fixed effects (intercept, brand × dock, weekday, order size, monsoon, payday, `pay12`, holiday, chilled, van, trend, 7 festival ramps, late) | Late penalty **0.251** (×1.285) |
| Outlet effect | **Random effect with empirical-Bayes shrinkage** (k = 1.18). An outlet with little history is pulled toward its brand × dock average; a new outlet gets that average exactly. | 120 outlets, effects −0.66 to +0.60 on the log scale |
| Route effect | Random effect (some routes are slower at every stop) | sd 0.041 on the log scale |
| Residual noise | Empirical distribution (bootstrap) | sd 0.256 on the log scale |
| Start delay | Empirical distribution | 25,198 observed values |

### 3.4 Computation

Every route is computed at once as a **routes × 1,000** matrix, walking forward one stop position at a time (at most 10). The steps are vectorised numpy, and memory for the whole test set is about 80 MB. The **fixed seed** makes the outputs exactly reproducible.

---

## 4. Layer 2: the ML correction

The simulator is right on average, but it misses patterns specific to individual outlets and vehicles, along with interactions it was never given. Four LightGBM models learn these corrections.

| Model | Objective | Inputs | Trees | Most important features (share of gain) |
|---|---|---|---|---|
| `svc_l1` | Absolute error (median) | 42 planned + 6 simulator | 600 | simulated median service 70%, `mu0` 14%, outlet 4%, vehicle 2% |
| `svc_l2` | Squared error (mean) | 42 planned + 6 simulator | 600 | simulated median service 78%, `mu0` 11%, brand 2% |
| `late_direct` | Log-loss | 42 planned only | 500 | `cum_travel_excess` 32%, `slack_close` 31%, outlet 8% |
| `late_hybrid` | Log-loss | 42 planned + 6 simulator | 500 | `p_sim` 65%, `sim_margin` 20%, `arr_sim_q90` 5% |

**Settings:**
- learning rate 0.03
- 31 leaves
- at least 50 rows per leaf
- 80% feature and row bagging
- L2 penalty 1.0
- categorical smoothing 20
- seed 1

The training-time simulator features use 150 runs per route. Categories come from the training data only; unseen values are handled as missing.

**The 42 planned features:**
- 8 categorical: brand, dock type, parking, district, outlet, vehicle, vehicle type, temperature
- 34 numeric:
  - stop position and number of stops
  - order units, volume and weight (raw and log)
  - service allowance, weekday, monsoon, payday, `pay12`, festival ramp, holiday
  - disruption, planned-hour speed, expected travel, planned travel, distance
  - planned arrival and departure, window open and close, slack to window close and open
  - cumulative allowance, cumulative travel excess, cumulative early waits, cumulative units
  - route start, days deferred, chilled, van

**Why combine as averages:**
- **Service time:** the average of an L1 (median) and an L2 (mean) model hedges against the undisclosed metric (MAE or RMSE).
- **P(late):** averaging the simulator, a tree that never sees the simulator, and a tree that does, keeps the prediction anchored to the physics. It also gives three components whose disagreement can be monitored.

---

## 5. Robustness built into the model

| Situation | Behaviour |
|---|---|
| New outlet | Simulator: brand × dock average (shrinkage). Trees: unknown category. `flag_new_outlet = 1`. |
| New district | All-district hourly speed and pooled travel noise. `flag_new_district = 1`. |
| Road feed missing for a whole date | Automatic switch to the fallback stack (trained with disruption = 100) |
| Road feed missing for some district-dates | District training mean; `flag_disruption_imputed = 1` |
| Outlet missing from `outlets.csv` | Delivery window taken from the order row |
| Probabilities | Never exactly 0 or 1 (clipped to 0.0005–0.9995) |

The test inputs contain none of these situations: 0 new outlets, 0 new districts, 0 fallback rows. The submission is therefore produced entirely by the main stack.

---

## 6. Pre-publish checks

These are produced by `publish_checks.py`. Every number is in `checks/`.

### 6.1 Score on test data

The competition test file has **no labels**, so the score comes from the most recent labelled period. That period, **2026-01-01 to 2026-02-14 (5,461 stops, 1,509 routes)**, sits right before the competition test window (2026-02-16 to 2026-03-28). The model was trained only on data before 2026-01-01.

| Metric | Final model |
|---|---|
| Lateness log-loss | **0.1287** |
| Lateness Brier score | 0.0402 |
| Lateness AUC | **0.977** |
| Mean predicted P(late) / actual late rate | 0.1327 / 0.1331 |
| Service MAE | **3.74 min** |
| Service RMSE | 5.88 min |
| Service bias (actual − predicted) | +0.30 min |

**Calibration on the test period (deciles of predicted P):**

| Predicted range | Stops | Observed late | Mean predicted |
|---|---|---|---|
| ≤ 0.001 | 2,731 | 0.000 | 0.0005 |
| 0.001–0.005 | 546 | 0.002 | 0.003 |
| 0.005–0.032 | 545 | 0.004 | 0.014 |
| 0.032–0.175 | 547 | 0.106 | 0.088 |
| 0.175–0.604 | 546 | 0.350 | 0.355 |
| 0.604–0.999 | 546 | 0.870 | 0.866 |

### 6.2 Comparison with baselines (same test period, paired route-clustered tests)

**Difference** = loss of the final model minus loss of the baseline. A negative value means the final model is better.

| Model | Log-loss | AUC | Service MAE | Lateness vs final: difference [95% interval], p | Service vs final: difference [95% interval], p |
|---|---|---|---|---|---|
| B0: planner allowance / base rate | 0.4076 | 0.500 | 7.09 | −0.279 [−0.293, −0.265], p < 1e-200 | −3.34 [−3.57, −3.13], p < 1e-150 |
| B1: outlet median / outlet late rate | 0.3062 | 0.862 | 5.28 | −0.178 [−0.190, −0.166], p < 1e-140 | −1.54 [−1.70, −1.38], p < 1e-60 |
| B2: LightGBM without the simulator | 0.1368 | 0.974 | 3.79 | **−0.0082** [−0.0113, −0.0053], p = 2e-7 | −0.052 [−0.094, −0.011], p = 0.016 |
| B3: simulator alone | 0.1285 | 0.977 | 3.80 | +0.0001 [−0.0023, +0.0024], p = 0.92 (equivalent, TOST p = 0.01) | **−0.062** [−0.093, −0.031], p = 1e-4 |
| **Final: simulator + ML correction** | **0.1287** | **0.977** | **3.74** | – | – |

- **Against the business baselines,** the final model cuts lateness log-loss by **68%** compared with the planner's view (base rate) and by **58%** compared with each outlet's own history. It cuts service-time error by **47%** compared with the planner's allowance.
- **Against pure ML:** adding the simulator to LightGBM improves lateness significantly (−0.008 log-loss) and service time (−0.05 min).
- **Against the pure simulator:** the ML correction improves service time significantly (−0.06 min), and lateness is equivalent.
- **Against the 11-model blend in the team's package,** on the earlier 2-fold validation, this model was **statistically equivalent on both targets in both folds** (TOST p < 0.001) with 4 boosted models instead of 11.

### 6.3 Overfitting

**(a) Training vs unseen data.** The model was trained on data before 2026-01-01, then scored on 1,500 of its own training routes and on the unseen test period:

| Component | Log-loss on training | Log-loss on unseen | MAE on training | MAE on unseen |
|---|---|---|---|---|
| **Final model** | 0.1189 | 0.1287 | 3.73 | 3.74 |
| Simulator layer | 0.1360 | 0.1285 | 4.04 | 3.80 |
| Tree `late_direct` | 0.1178 | 0.1368 | – | – |
| Tree `late_hybrid` | 0.1107 | 0.1297 | – | – |
| Tree `svc_l2` | – | – | 3.71 | 3.76 |
| LightGBM without simulator | 0.1178 | 0.1368 | 3.78 | 3.79 |

The unseen period is easier: its late rate is 13.3%, against about 20% in training. That is why the simulator *improves* on it. Read the table **relative to the simulator**:
- the trees fit their training data better than they generalise: about +0.019 log-loss for each tree classifier
- the simulator generalises cleanly

**The final model's unseen score equals the simulator's (0.1287 vs 0.1285)**, so the overfitting in the tree layer does **not** make the final lateness prediction worse than the physics alone. For service time, the final model stays better on unseen data (3.74 vs 3.80).

**Verdict:** the overfitting is contained in the tree layer. Averaging with the simulator neutralises it. Every reported score is out-of-sample.

**(b) Stability over 7 rolling origins.** Each origin was trained only on earlier data and tested on the following 4 weeks, covering festival, monsoon and dry periods.

| Origin | 2024-10-01 | 2025-01-01 | 2025-04-07 | 2025-06-02 | 2025-08-04 | 2025-10-06 | 2025-12-01 |
|---|---|---|---|---|---|---|---|
| Log-loss | 0.168 | 0.148 | 0.147 | 0.160 | 0.131 | 0.155 | 0.129 |
| AUC | 0.977 | 0.970 | 0.984 | 0.981 | 0.977 | 0.982 | 0.979 |
| Service MAE | 4.75 | 3.61 | 5.25 | 4.25 | 3.93 | 4.72 | 4.16 |

Mean log-loss 0.148 (sd 0.015). The ML correction beats the simulator on service time in **7 of 7** origins. No origin collapses.

**(c) Outlets never seen in training** (24 of 120 outlets held out; whole routes kept; test 2025-10-01 to 2026-02-14):

| Model | Log-loss | AUC | Service MAE |
|---|---|---|---|
| **Final model** | **0.133** | **0.983** | 5.90 |
| Simulator layer | 0.129 | 0.982 | 5.60 |
| LightGBM without simulator | 0.163 | 0.976 | **8.11** |

Pure LightGBM breaks down on new outlets (+2.2 min MAE), because it relies on memorised outlet IDs. The simulator's shrunk outlet effects keep the hybrid close to the simulator.

### 6.4 Inference time

These timings are from one run on a Windows laptop (16 threads, LightGBM on 4 threads) that was busy with other work, so treat them as upper bounds. A quieter earlier run measured 24 s for training and 24.5 ms per route.

| Measure | Value |
|---|---|
| Training, main + fallback, 91,894 legs | 44 s |
| Model file | 9.55 MB |
| Load time | 0.21 s |
| **Full competition test set (5,014 stops)** | **1.2 s** |
| One day (135 stops) | 0.10 s |
| One route, model only (median / p95) | 29.8 / 33.6 ms |
| One route, including pandas feature building (median / p95) | 77 / 102 ms |

The real use is a nightly batch after orders close at 16:00 (about 139 stops). That takes about 0.1 s, far inside any operational window.

---

## 7. Files

| File | Content |
|---|---|
| `task1_mc_ml_model.joblib`, `task1_mc_ml_model.pkl` | The fitted model: main stack + fallback stack + fill values. Load it with `final_model/` importable. |
| `submission_task1.csv` | The predictions in the template's format |
| `final_model/` | `pipeline_b.py` (model and public API), `simulator.py` (layer 1), `features.py` (features + guards), `data_io.py` (loading) |
| `publish_checks.py` | Runs the 4 checks, trains the final model, writes the model and the submission |
| `checks/` | Every check result: `test_score_and_baselines.csv`, `baseline_paired_tests.csv`, `test_calibration_bins.csv`, `overfitting_*.csv`, `inference_time.json`, `checks_log.txt`, component predictions; `supporting/` holds the mixed-model vs GBM experiment |
| `defense_points.md` | The arguments for this architecture, with evidence |

**Reproduce:**

```
py -3.13 publish_checks.py --data-dir <folder with General Data / Training Data / Test Data / Submission Templates>
```

**Load and predict:**

```python
import sys, joblib; sys.path.insert(0, '<this folder>')
from final_model import data_io
m = joblib.load('task1_mc_ml_model.joblib'); g = data_io.load_general(DATA)
pred = m.predict(orders_df, legs_df, g)        # delivery_id, pred_service_min, pred_late_prob, components, flags
```

## 8. Limitations

1. **Service time is slightly underestimated** in festival and peak windows (bias up to about +1.7 min). The start-delay distribution is pooled, while festival ramps roughly double the start delay. The competition test window has no festival ramp.
2. **Delays on the same day are not correlated across legs.** Travel noise is drawn independently per leg; a shared day × district noise term is not modelled.
3. **Routes past midnight are not handled**, because clock times do not wrap. No such routes exist in the data.
4. **Outlet and vehicle IDs are used as tree features.** On new outlets the hybrid is slightly worse than the simulator alone (0.133 vs 0.129). The production alternative is to replace them with shrunk encodings.
5. **The test score is from a labelled held-out period,** not the competition's hidden labels. That period has a lower late rate (13.3%) than the long-run average.
