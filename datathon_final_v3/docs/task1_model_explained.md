# Task 1 Model Explained

A reading guide to how the Task 1 model predicts service time and lateness, what each part does, and how well it works.

---

## 1. The task

For each of the **5,014 planned test deliveries** (2026-02-16 to 2026-03-28), predict:

| Output | Meaning |
|---|---|
| `pred_service_min` | Minutes the vehicle spends at the outlet |
| `pred_late_prob` | Probability that the vehicle arrives after the delivery window closes |

The predictions may use only information known **before departure**: planned times, order size, outlet and vehicle attributes, the calendar, the published traffic table and the day's road-condition index.

---

## 2. Building the labels

Neither target is a column in the data. Both are built from the actual times in `route_legs_train.csv` ([src/data.py](../src/data.py)).

| Label | Definition | Why |
|---|---|---|
| `service_min` | `leave_outlet_time − max(arrival_time, window_open_time)` | An early vehicle waits for the window to open. Raw dwell time rises almost one-for-one with that wait (slope 0.93), so the wait is not service. |
| `late` | 1 if `arrival_time > window_close_time` (strict) | This is the Booklet's definition. Handling also slows from the first minute after the window closes. |

**Join:** each order matches exactly one route leg on `(route_id, seq_in_route) = (route_id, seq)`. The 413 `not_run` orders have no leg and are excluded.

**Label facts:**
- Late base rate: **19.6%** (Fresh 20.4%, Style 5.5%, Tech 2.5%)
- Service time: minimum 2, median 15, mean 19.0, maximum 428 minutes
- Long service times (above 120 minutes, mostly Style and Tech) are **kept**. Capping them made validation worse.
- Late deliveries take about **28% longer** to serve (coefficient 0.25 on log service).

---

## 3. The core idea: delays carry along the route

A delivery is not an independent row. If the vehicle is 20 minutes behind at stop 2, it is probably still behind at stop 5. So lateness is a property of the **whole route**.

Two observations from the data drive the design:
1. **Planned travel time ignores traffic.** It is just distance ÷ free-flow speed. Actual travel follows

   `actual ≈ planned × 100/speed_index × 100/disruption_index`

   with fitted exponents of −0.995 and −1.003, which is almost exact.
2. **A delay at one stop propagates.** The next departure equals the time service ends at the previous stop.

So the team built a **Monte-Carlo route simulator** that replays each planned route many times.

---

## 4. The route simulator ([src/simulator.py](../src/simulator.py))

![Route simulator](architecture_3.png)

Each planned route is simulated **1,000 times**. In each run, for every stop in order:

| Step | What happens |
|---|---|
| **1. Leave depot** | Planned departure + a start delay drawn from the delays seen in training (mean about 7.7 min) |
| **2. Travel** | `planned × 100/speed[district, hour, monsoon] × 100/disruption[district, date] × weekday factor × exp(noise)`. The noise is drawn from that district's own residuals; hill districts are noisier (sd about 0.35). |
| **3. Arrive** | If early, wait until the window opens |
| **4. Serve** | Log service time = outlet model + late penalty + route random effect + residual noise |
| **5. Depart** | Leave when service ends. This becomes the start time for the next stop. |

**The service model inside the simulator** is a log-linear regression with:
- an outlet fixed effect (one coefficient per outlet)
- log units, log volume, log weight
- weekday, monsoon, payday, `pay12` (the two days after a payday), holiday
- chilled, van, trend
- one ramp per festival
- a **late flag** (late deliveries are slower)

**Outputs per stop** (summarised over the 1,000 runs):

| Output | Meaning |
|---|---|
| `p_sim` | Share of runs that arrived after the window closed, i.e. the simulated P(late) |
| `arr_sim_mean`, `arr_sim_q90` | Mean and 90th-percentile arrival time |
| `sim_margin` | Window close minus mean arrival (positive = buffer) |
| `svc_sim_med`, `svc_sim_mean` | Simulated service time |
| `mu0` | Baseline log service from the outlet model |

On its own, the simulator already reaches **lateness AUC 0.978**.

---

## 5. Two pipelines and a blend

![Models and preprocessing pipeline](architecture_1.png)

```
                 Planned orders + route legs + General Data
                                    │
                  Join on (route_id, seq)  →  labels (svc, late)
                    ┌───────────────┴───────────────┐
             Feature table B                  Feature table A
                    │                                │
 ┌──────────── PIPELINE B ───────────┐   ┌──────────── PIPELINE A ──────────────┐
 │ Route simulator (1000 runs)       │   │ Stage-1 LightGBM: log service,       │
 │            │                      │   │ predicted with late=0 and late=1     │
 │ SERVICE:                          │   │            │                         │
 │  mean(LGBM-L1, LGBM-L2)           │   │ Route simulator (uses stage-1)       │
 │  [features + sim outputs]         │   │            │                         │
 │ LATE:                             │   │ SERVICE:                             │
 │  mean( sim P(late),               │   │  mean(LightGBM, XGBoost, CatBoost)   │
 │        LGBM classifier,           │   │ LATE:                                │
 │        LGBM classifier + sim )    │   │  0.5 × sim P(late)                   │
 │                                   │   │ + 0.5 × mean(LGBM, XGB, CatBoost)    │
 └────────────────┬──────────────────┘   └───────────────┬──────────────────────┘
                  │  0.6 late, 0.7 svc                    │  0.4 late, 0.3 svc
                  └────────────────┬──────────────────────┘
                              FINAL BLEND
               P(late) clipped to [0.0005, 0.9995]
                                   │
                        submission_task1.csv
```

### 5.1 Pipeline B: simulator + LightGBM ([src/task1_b.py](../src/task1_b.py))

The main pipeline. It trains in about 1.3 minutes.

**Features** ([src/features_b.py](../src/features_b.py)):

| Group | Features |
|---|---|
| Categorical | brand, dock type, parking constraint, district, outlet, vehicle, vehicle type, temperature |
| Order | units, volume, weight (raw and log) |
| Route position | `seq`, `n_stops`, `start_pdep`, `cum_units` |
| Times and windows | planned arrival and departure, window open and close, `slack_close`, `slack_open` |
| Travel mechanism | `spd_pl` (speed at the planned hour), `disruption_index`, `exp_travel`, `cum_travel_excess` (expected minus planned travel so far) |
| Waits | `pwait`, `cum_pwait` (early-arrival waits the planner ignores) |
| Calendar | weekday, monsoon, payday, `pay12`, festival ramp, holiday |
| Other | `service_allowance_min`, `days_deferred`, chilled, van |
| Simulator outputs | `p_sim`, `svc_sim_med`, `arr_sim_mean`, `arr_sim_q90`, `sim_margin`, `mu0` |

`trend` is used only in the parametric simulator model, never in the trees, because trees cannot extrapolate a trend into the future.

**Models:**

| Target | Models | Combination |
|---|---|---|
| Service | LightGBM with L1 loss (median) and LightGBM with L2 loss (mean), both with simulator features | Average |
| Late | (1) simulator `p_sim`; (2) LightGBM classifier without simulator features; (3) LightGBM classifier with simulator features | Average of the three |

LightGBM settings: learning rate 0.03, 31 leaves, at least 50 rows per leaf, 80% feature and row bagging, L2 penalty 1.0, 500 to 600 rounds.

### 5.2 Pipeline A: boosted ensemble ([src/task1_a.py](../src/task1_a.py))

The heavier, accuracy-first pipeline. It trains in about 16.7 minutes.

1. **Stage 1:** a LightGBM model predicts log service time with `late` as a feature. With 4-fold GroupKFold by route, it is scored twice for each row, once with late=0 and once with late=1, giving a "service if on time" and a "service if late" estimate.
2. **Simulator:** a second simulator uses those stage-1 estimates as the service model, plus noise pools for start delay and district travel. It produces 9 features: `sim_p_late`, arrival mean and sd, slack mean and 10th percentile, P(early), mean wait, and service mean and median.
3. **Service:** the average of LightGBM, XGBoost and CatBoost regressors on the planned features ([src/features_a.py](../src/features_a.py): route structure, load fraction, cumulative distance and travel, traffic at the departure and arrival hours, vehicle capacity).
4. **Late:** `0.5 × simulator P(late) (1,000 runs) + 0.5 × mean(LightGBM, XGBoost, CatBoost classifiers)`. The classifiers also use the simulator features.

### 5.3 Final blend ([models/task1_blend.json](../models/task1_blend.json))

```
P(late)  = 0.4 × A + 0.6 × B      → clipped to [0.0005, 0.9995]
service  = 0.3 × A + 0.7 × B
```

The weights were **set by hand**, not fitted.

### 5.4 Fallback model

Pipeline B retrained with `disruption_index = 100` (clear roads), saved as `task1_B_no_road_conditions.joblib`. It is for days when the road-condition feed is not available yet. It is **not** used in the submission.

---

## 6. Validation

Validation uses two **time folds**, each trained only on earlier data ([models/validation_task1.csv](../models/validation_task1.csv)):
- **Same season 2025** (2025-02-17 to 2025-03-29, 4,986 orders): resembles the test period; late rate 21.5%
- **Last 6 weeks** (2026-01-01 to 2026-02-14, 5,461 orders): closest in time; late rate 13.3%

### Lateness (log-loss: lower is better)

| Model | Same season | Last 6 weeks | AUC (same season) |
|---|---|---|---|
| Base rate only | 0.523 | 0.408 | 0.500 |
| Outlet late rate | 0.393 | 0.306 | 0.833 |
| LightGBM, no simulator | 0.161 | 0.137 | 0.977 |
| B fallback (no road conditions) | 0.238 | 0.166 | 0.943 |
| A final | 0.154 | 0.130 | 0.978 |
| B simulator only | 0.152 | 0.130 | 0.978 |
| B final | 0.152 | 0.129 | 0.979 |
| **Final blend** | **0.151** | **0.128** | **0.979** |

### Service time (MAE in minutes: lower is better)

| Model | Same season | Last 6 weeks |
|---|---|---|
| Service allowance (the planner's figure) | 6.47 | 7.09 |
| Outlet median | 4.55 | 5.28 |
| LightGBM, no simulator | 3.60 | 3.79 |
| A final | 3.59 | 3.74 |
| B final | 3.57 | 3.75 |
| **Final blend** | **3.55** | **3.72** |

The model roughly **halves the service-time error** of the planning allowance and cuts lateness log-loss by about **70%** against the base rate.

Route-resampling 95% intervals for the blend: log-loss 0.138 to 0.165 and 0.117 to 0.139; MAE 3.44 to 3.69 and 3.58 to 3.87.

---

## 7. Design choices that were tested

| Choice | Result |
|---|---|
| Add `pay12` (the two days after a payday) | Service is slower on those days (residual +0.062 and +0.064, back to 0 on the third day). Adopted. |
| Cap service-time outliers at the 99th percentile | MAE got worse (3.60 → 3.61 and 3.79 → 3.84). Rejected. |
| 1,000 instead of 150 simulator runs for the training features | Gain of at most 0.0003 log-loss, within noise. Not adopted. |
| Separate service models for Style and Tech | Worse in both folds. Rejected. |
| Platt or isotonic recalibration | Platt slope 0.999 (already calibrated); isotonic made things worse. Rejected. |
| Reweight classes | Not done: calibrated probabilities are needed. |

**Adoption rule:** a change was adopted only if it improved **both folds on both measures**.

---

## 8. Limitations

1. **The blend barely beats Pipeline B alone.** On lateness it scores 0.151 vs 0.152, and the confidence interval of the difference includes zero. On service time it gains 0.015 to 0.030 minutes. Pipeline A costs about 13× the training time for that gain.
2. **The blend weights were chosen on the same folds that report the scores**, so the reported numbers are slightly optimistic.
3. **The model depends on the disruption index.** Without it, log-loss rises from 0.152 to 0.238 (same season).
4. **The start delay comes from one pooled distribution.** In the data it doubles during festival ramps (14.1 vs 7.1 min). The test window has no festival ramp, so the submission is unaffected, but a deployed model would need this fixed.
5. **No automated hyperparameter search.** Values were set by hand during development.

---

## 9. Main takeaway

The gain comes from **modelling the mechanism, not from stacking more trees**:

- The simulator alone matches the full ensemble on lateness (AUC 0.978).
- Removing the simulator costs about 0.009 log-loss, a significant loss, while removing Pipeline A costs almost nothing.
- The physics (`planned × 100/speed × 100/disruption`) plus delay propagation explain most of the lateness. The boosted trees fix what remains.

---

## 10. File map

| File | Role |
|---|---|
| [src/data.py](../src/data.py) | Load data, parse clock times, build labels, `pay12` |
| [src/features_b.py](../src/features_b.py) | Feature table for Pipeline B |
| [src/features_a.py](../src/features_a.py) | Feature table for Pipeline A |
| [src/simulator.py](../src/simulator.py) | Pipeline B route simulator |
| [src/task1_b.py](../src/task1_b.py) | Pipeline B fit and predict |
| [src/task1_a.py](../src/task1_a.py) | Pipeline A: stage 1, its simulator, ensembles |
| [src/inference.py](../src/inference.py) | Load saved models; `predict_task1(orders, legs, use_fallback=False)` |
| [src/config.py](../src/config.py) | Blend weights `W_A_LATE = 0.4`, `W_A_SVC = 0.3` |
| [models/task1_A.joblib](../models/task1_A.joblib), [models/task1_B.joblib](../models/task1_B.joblib) | Saved pipelines |
| [models/task1_B_no_road_conditions.joblib](../models/task1_B_no_road_conditions.joblib) | Fallback model |
| [models/validation_task1.csv](../models/validation_task1.csv) | Validation metrics |
| [submissions/submission_task1.csv](../submissions/submission_task1.csv) | Submitted predictions |
