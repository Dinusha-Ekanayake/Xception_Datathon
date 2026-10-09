# Task 1 – Model Architecture: Monte Carlo Route Simulator + ML Corrector

**Predicts, for every planned delivery:**
- `pred_service_min`: handling time at the outlet, in minutes.
- `pred_late_prob`: the probability that the vehicle arrives after the outlet's delivery window closes.

**Saved model:** `task1_mc_model.joblib`, 2.9 MB. It loads into one `Task1Model` object; the class is defined in `mc_task1.py`.

---

## 1. Label construction

Each dispatched order in `deliveries_train.csv` is joined to exactly one leg in `route_legs_train.csv` on `(route_id, seq_in_route) = (route_id, seq)`. The join is 1:1: 91,894 orders and 91,894 legs. Every `dispatch_date` equals the leg's `date`. Orders with status `not_run` (413) have no route, so they have no label.

| Label | Definition | Reason |
|---|---|---|
| `service_min` | `leave_outlet_time − max(arrival_time, window_open_time)` | The booklet says a vehicle that arrives early waits until the window opens. That waiting is not handling, so the service clock starts at window open. Minimum value is 2, with no negative values. Early arrivals (4,023 stops) have a median dwell of 30 min but a median service of only 13 min. |
| `late` | `1 if arrival_time > window_close_time else 0` | Lateness means arriving after the window closes. The decision depends on arrival only, not on when handling finishes. Late rate is 19.6% (Fresh 20.4%, Style 5.5%, Tech 2.5%). |

Facts from the data that the simulator is built on:
- **Delays carry forward along a route.** In 100% of legs, the next leg's `actual_depart_time` equals the previous stop's `leave_outlet_time`. Lateness at one stop pushes back every later stop.
- **Travel time is a multiplier on the plan.** `actual_travel ≈ planned_travel × 100/speed_index(district, hour, monsoon) × 100/disruption_index(district, date) × noise`. This product correlates 0.949 with actual travel time; planned travel alone correlates 0.892. Differences of ±1 min between `arrival` and `depart + travel` are rounding.
- **Service time depends on the arrival state.** A Fresh stop that arrives late takes about 21–23 min to handle, against about 15–16 min on time. A stop that arrives early and waits takes about 12–15 min. Service time cannot be predicted in isolation.
- **Errors are correlated within a route.** Service residuals have a lag-1 correlation of 0.50 within a route. A route that runs slow tends to stay slow.

## 2. Pipeline

```
 task1_test_inputs.csv ─┐
 route_legs_test.csv ───┼─► [A] Feature frame (only data known before departure)
 outlets / calendar /   │      plan times, window, slack, order size, route position,
 road_conditions /      │      cumulative planned travel, speed index at the planned hour,
 traffic_speed /        │      disruption index, payday lag/lead, festival ramp, monsoon, ...
 service_allowance ─────┘
                                   │
            ┌──────────────────────┴───────────────────────┐
            ▼                                              │
 [B] Monte Carlo route simulator  (100 draws per route)    │
   DEP  LightGBM  depot departure delay   log1p(min)       │
   TRV  LightGBM  travel ratio  log(actual/planned)        │  static
        + state: simulated departure clock, delay so far,  │  features
          speed index at the simulated hour                │
   SVC  LightGBM  log(service_min)                         │
        + state: simulated late-by, wait, arrival clock    │
   noise = out-of-fold empirical residuals (per brand)     │
         + route random effect u_r ~ N(0, σ_u,brand)       │
                                                           │
   roll every route stop by stop:                          │
     depart_0 = planned + delay                            │
     arrive_s = depart_s + travel_s                        │
     start_s  = max(arrive_s, window_open)                 │
     leave_s  = start_s + service_s  ─► depart_{s+1}       │
            │                                              │
            ▼  12 simulator features per stop              │
   P(late), late-by q10/q50/q90/mean/std, P(wait),         │
   service mean/median/log-mean/std, mean arrival delay    │
            │                                              │
            ▼                                              ▼
 [C] ML corrector  (trained on OUT-OF-FOLD simulator output + static features)
   late : LightGBM binary (log-loss)                    ─► pred_late_prob
   svc  : 0.5 × LightGBM L2 + 0.5 × LightGBM L1          ─► pred_service_min
```

### Why the corrector is trained on out-of-fold simulator output
Suppose the simulator were fitted on the same rows the corrector learns from. Its P(late) would be over-confident on those rows, and the corrector would learn to trust it too much. To prevent this, the training period is cut into contiguous time blocks: 5 blocks for the development model and 6 for the final model. For each block, a simulator is fitted on the other blocks and then used to simulate that block. The corrector learns only from these honest simulator outputs. At inference, one simulator fitted on all the training data feeds the corrector.

### Component details
| Part | Model | Target | Trees (final) | Noise model |
|---|---|---|---|---|
| DEP | LightGBM regressor (route-level, seq 0) | log1p(depart delay) | early stopped (≈50) | OOF residual pool per brand |
| TRV | LightGBM regressor | log(actual/planned travel) | early stopped (≈110) | OOF within-route pool + route effect (Fresh σ_u = 0.069) |
| SVC | LightGBM regressor | log(service_min) | early stopped (≈340) | OOF within-route pool + route effect (Fresh 0.038, Style 0.059, Tech 0.094) |
| Late corrector | LightGBM binary | late | 226 | — |
| Service corrector | LightGBM L2 + L1, averaged | service_min | 157 / 142 | — |

**ID columns:** categorical columns, including `outlet_id` and `vehicle_id`, enter LightGBM as integer codes. An ablation with native LightGBM categories (`cat_experiment.py`) changed service MAE by only −0.03 min and left late log-loss unchanged (0.1279 vs 0.1278), while dev training became about 15× slower, so integer codes were kept.

Every LightGBM model sets its tree count by early stopping on the *latest* 15% of its training dates, then refits on all rows with that count. The residual pools come from a 3-fold grouped-by-route OOF fit. The simulator therefore samples the real out-of-sample error spread, not the smaller in-sample one.

## 3. Validation protocol
- **Forward holdout:** the model is fitted on 2024-01-01 → 2026-01-02 and tested on **2026-01-03 → 2026-02-14** (5,173 stops). This is the period just before the real test period (2026-02-16 → 2026-03-28). It was used for nothing except scoring.
- **Time-blocked CV:** 5 contiguous blocks inside the development period, used to check the corrector for overfitting.
- **Service objective (L1 / L2 / blend):** chosen on development CV only, before the holdout was scored (see §4).

## 4. Results

### Holdout (forward, unseen)
| Model | Service MAE | Service RMSE | Late log-loss | Late Brier | Late AUC |
|---|---|---|---|---|---|
| B0: base rate + dispatcher service allowance | 7.052 | 11.649 | 0.4047 | 0.1186 | 0.500 |
| B1: outlet late rate + outlet median service | 5.235 | 8.974 | 0.3025 | 0.0934 | 0.864 |
| B2: plain LightGBM on the same static features (no simulator) | 3.871 | 6.568 | 0.1347 | 0.0419 | 0.974 |
| M1: Monte Carlo simulator alone | 3.852 | 6.415 | 0.1391 | 0.0410 | 0.970 |
| **FINAL: simulator + ML corrector** | **3.803** | **6.379** | **0.1278** | **0.0402** | **0.977** |

Change against the strongest baseline (B2): late log-loss −5.1%, service RMSE −2.9%, service MAE −1.8%. Against the dispatcher's allowance (B0): service MAE −46%, log-loss −68%.

### Overfitting check
| Evaluation | Service MAE | Service RMSE | Late log-loss | Late AUC |
|---|---|---|---|---|
| Corrector in-sample (dev) | 3.877 | 6.258 | 0.1286 | 0.984 |
| 5-fold time-blocked CV (dev) | 4.171 | 6.945 | 0.1455 | 0.979 |
| Forward holdout | 3.803 | 6.379 | 0.1278 | 0.977 |

- The holdout score equals the in-sample score (log-loss 0.1278 vs 0.1286), so the model is not memorising its training data.
- The CV score is a little worse. The CV blocks include the festival peaks of 2024 and 2025 (Vesak, Poson, Esala, Deepavali, Christmas), which are harder than the holdout window. Per-fold log-loss stays between 0.141 and 0.155, a stable result.
- The model is small. The late classifier has 226 trees with 31 leaves and at least 100 samples per leaf. Every tree count is set by forward early stopping.

**Calibration (holdout)**, mean predicted vs observed late rate:

| Predicted bin | 0–0.02 | 0.02–0.05 | 0.05–0.1 | 0.1–0.2 | 0.2–0.4 | 0.4–0.6 | 0.6–0.8 | 0.8–0.95 | 0.95–1 |
|---|---|---|---|---|---|---|---|---|---|
| Predicted | 0.002 | 0.034 | 0.074 | 0.147 | 0.298 | 0.506 | 0.697 | 0.888 | 0.987 |
| Observed | 0.001 | 0.035 | 0.095 | 0.161 | 0.326 | 0.552 | 0.733 | 0.907 | 0.990 |

**Service objective, development CV:**

| Objective | MAE | RMSE |
|---|---|---|
| L2 | 4.205 | 6.942 |
| L1 | 4.171 | 7.066 |
| Blend | 4.171 | 6.945 |

The blend was kept because it is the best on both metrics together. The competition does not say which service metric it uses.

### Inference time (full test set, CPU, median of 3 runs)
| Step | Time |
|---|---|
| Load the joblib | 0.08 s |
| Predict 5,014 orders on 1,381 routes (100 draws each) | 2.52 s, about 0.5 ms per order |
| Predict one 4-stop route | 81 ms |
| Full training (OOF simulators + corrector + final simulator) | about 4 min |

## 5. Test-set predictions
`submission_task1.csv` keeps all 5,014 rows in template order. Mean predicted service is 18.1 min and mean P(late) is 0.216. P(late) is higher than in the January holdout (0.131) because the test window contains paydays (25 and 28 Feb, 25 Mar) and the start of the inter-monsoon period in March. Both conditions raised lateness in the training history.

## 6. How to run
```python
import sys, joblib, pandas as pd
sys.path.insert(0, "task1_mc")                 # folder containing mc_task1.py
model = joblib.load("task1_mc_model.joblib")
orders = pd.read_csv("data/Test Data/task1_test_inputs.csv")
legs   = pd.read_csv("data/Test Data/route_legs_test.csv")
pred = model.predict(orders, legs)             # delivery_id, pred_service_min, pred_late_prob
```
To retrain from scratch, run `python task1_mc/run_task1.py`. It writes all logs, tables, the joblib and the submission to `task1_mc/out/`.

## 7. Proposed deployment
The model runs as a nightly batch job after dispatch planning. It reads tomorrow's planned routes and the road-condition feed, then returns P(late) and expected service time for each stop. The planner sees the high-risk stops, and can re-sequence a route or move its departure earlier, then re-run the simulator in about 0.1 s to compare the options. Each week, predictions are compared with actual outcomes (log-loss, service MAE). The model is retrained monthly, or sooner if those errors drift.
