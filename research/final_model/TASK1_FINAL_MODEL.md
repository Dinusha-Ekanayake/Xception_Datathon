# Task 1 Final Model: Pipeline B, Fixed (v2.0.0)

**Purpose:** for every planned delivery stop, before the vehicle leaves, predict
- **service time** (minutes at the outlet), and
- **P(late)** (the probability of arriving after the delivery window closes).

**Model:** a single pipeline with two layers.
1. A **Monte-Carlo route simulator** replays each route 1,000 times, so delays carry from stop to stop.
2. **4 LightGBM models** correct the simulator, using the planned features together with the simulator's outputs.

It also has three robustness fixes and a fallback pipeline that takes over automatically when road-condition data is missing.

| | |
|---|---|
| **Models** | 1 simulator + 4 LightGBM (+ an identical fallback stack) |
| **Library** | LightGBM only (plus numpy and pandas) |
| **Training** | **24 s** for main + fallback on 91,894 legs |
| **Scoring** | **0.7 s** for all 5,014 test stops |
| **Accuracy** | **Statistically equivalent to the submitted 11-model blend** on lateness and service time (section 5.3) |

**Why this model:**
- It matches the accuracy of the submitted blend with 4 boosted models instead of 11, one library instead of three, and seconds of training instead of about 39 minutes.
- Unlike the package's pipeline B, it handles new outlets, new districts and missing data without crashing or failing silently.

The evidence is in [`../task1_recommended_architecture.md`](../task1_recommended_architecture.md) and in section 5 below.

> **Important:** this folder sits **outside** the submission package. The package's `submissions/submission_task1.csv` is still the **11-model blend**. Section 11 explains how to switch, if the team decides to.

---

## 1. Deliverables

| File | What it is |
|---|---|
| [`artifacts/task1_final_pipeline_b.joblib`](artifacts/task1_final_pipeline_b.joblib) | **The fitted model**: main pipeline (simulator + 4 LightGBM) + no-road fallback pipeline + fill values (9.5 MB) |
| [`artifacts/submission_task1_final.csv`](artifacts/submission_task1_final.csv) | **Submission file**: 5,014 rows in template order with columns `delivery_id, pred_service_min, pred_late_prob` |
| [`artifacts/task1_final_details.csv`](artifacts/task1_final_details.csv) | The same rows with every component prediction (simulator, each LightGBM), arrival mean and 90th percentile, model used, flags |
| [`artifacts/validation_final.csv`](artifacts/validation_final.csv) | Metrics on 2 folds + 7 rolling origins, for the final model and for its simulator layer alone; the package's pipelines on the same folds |
| [`artifacts/validation_tests.csv`](artifacts/validation_tests.csv) | Paired route-clustered tests: final vs its simulator layer, vs the package's pipeline B, vs the submitted blend |
| [`artifacts/checks.txt`](artifacts/checks.txt) | Run log: validation, reload check, timing, stress checks, comparison with the submitted blend |
| [`final_model/`](final_model/) | Model code: `pipeline_b.py` (final model), `simulator.py`, `features.py`, `data_io.py`; plus `model.py` for the simulator-only alternative |
| [`train_final.py`](train_final.py) | One script that validates, trains, saves, scores and checks (about 2 minutes) |
| [`artifacts/alternative_simulator_only/`](artifacts/alternative_simulator_only/) | The simulator-only model (v1.0.0) with its own submission, for comparison. Built by [`train_simulator_only.py`](train_simulator_only.py). |

---

## 2. How the model works

### 2.1 The idea

A delivery route is a chain of stops. A delay at one stop pushes back every stop after it. The model works in two layers:

1. **Simulator: the cause.** It replays the route 1,000 times with realistic random start delays, traffic, road disruption and service times. Each run follows the truck stop by stop, so delays build up the way they do in reality.
2. **LightGBM: the correction.** Gradient-boosted trees learn whatever the simulator gets systematically wrong. They see the planned features (outlet, vehicle, order size, time slack, calendar) **and** the simulator's own outputs.

The final answer averages the two:

```
service  = ½ × ( LightGBM-L1 + LightGBM-L2 )                  both trees see planned features + simulator outputs
P(late)  = ⅓ × ( simulator P(late) + LightGBM-direct + LightGBM-hybrid )
                     │                     │                   └ planned features + simulator outputs
                     │                     └ planned features only (an independent view)
                     └ share of the 1,000 simulated runs that arrive after window close
```

### 2.2 Layer 1: the route simulator

Each of the 1,000 runs goes through these steps for every stop:

```
depart  = planned departure + start delay ~ observed start delays (mean 7.7 min, median 6)
for each stop on the route:
    travel  = planned_travel × 100/speed[district, hour, monsoon] × 100/disruption[district, date]
              × weekday_factor × exp(noise ~ district residuals)
    arrive  = depart + travel
    late    = arrive > window_close
    start   = max(arrive, window_open)                        # early vehicles wait
    log(service) = intercept + brand×dock + outlet effect (shrunk) + order size + calendar
                   + 0.251 × late + route effect + residual   # late → service × 1.285
    depart  = start + service                                 # the delay carries forward
```

| Part | Fitted from the 91,894 training legs |
|---|---|
| Start delay | Pool of 25,198 observed route starts (mean 7.7, median 6 min) |
| Travel physics | `planned × 100/speed × 100/disruption` (exponents measured at −0.995 / −1.003) |
| Weekday travel factor | Mon 1.018, Tue 0.963, Wed 0.949, Thu 0.961, Fri 1.012, **Sat 1.108** |
| Travel noise | Residual pools by district: spread about 0.12–0.15, and **0.35 for Badulla and Nuwara Eliya** (hill districts) |
| Service regression | 31 coefficients: intercept, 7 brand×dock, 5 weekday, 10 covariates (log units, log volume, log weight, monsoon, payday, `pay12`, holiday, chilled, van, trend), 7 festival ramps, late |
| Outlet effects | 120 effects, shrunk by empirical Bayes (k = 1.18). A new outlet gets 0, which is its brand×dock average. |
| Late penalty | 0.251 on the log scale, so **service is 28.5% longer** after window close |
| Route effect / residual | sd 0.041 / 0.256 (log scale) |

**Simulator outputs passed to layer 2:**
- `p_sim`: the share of runs that were late
- `svc_sim_med`: median simulated service
- `arr_sim_mean`, `arr_sim_q90`: mean and 90th-percentile arrival time
- `sim_margin`: window close minus mean arrival
- `mu0`: the service regression's baseline for the stop

### 2.3 Layer 2: the 4 LightGBM models

| Model | Objective | Inputs | Trees | Top features (share of gain) |
|---|---|---|---|---|
| `svc_l1` | Absolute error (median) | 42 planned + 6 simulator | 600 | `svc_sim_med` 70%, `mu0` 14%, `outlet_id` 4%, `vehicle_id` 2% |
| `svc_l2` | Squared error (mean) | 42 planned + 6 simulator | 600 | `svc_sim_med` 78%, `mu0` 11%, `brand` 2%, log units 1% |
| `late_direct` | Binary log-loss | 42 planned only | 500 | `cum_travel_excess` 32%, `slack_close` 31%, `outlet_id` 8%, `cum_units` 6% |
| `late_hybrid` | Binary log-loss | 42 planned + 6 simulator | 500 | `p_sim` 65%, `sim_margin` 20%, `arr_sim_q90` 5% |

**Settings, the same as the package's pipeline B:**
- learning rate 0.03
- 31 leaves
- at least 50 rows per leaf
- 80% feature and row bagging
- L2 penalty 1.0
- categorical smoothing 20
- seed 1

The simulator outputs used as training features come from 150 runs per training route.

**The 42 planned features:**
- 8 categorical: brand, dock type, parking constraint, district, outlet, vehicle, vehicle type, temperature
- 34 numeric:
  - stop position and number of stops
  - order units, volume and weight (raw and log)
  - service allowance, weekday, monsoon, payday, `pay12`, festival ramp, holiday
  - disruption, speed at the planned hour, expected travel, planned travel, distance
  - planned arrival and departure, window open and close
  - slack to window close and open
  - cumulative allowance, cumulative travel excess, cumulative early-arrival waits
  - route start, days deferred, cumulative units, chilled, van

`trend` is deliberately left out of the trees, because trees cannot extrapolate a trend into the future.

**What the trees learn:** the simulator does the heavy lifting. Its outputs carry 65–85% of the gain in the three models that see them. The trees add corrections for each outlet and vehicle, plus an independent view built only from planned features (`late_direct`), which keeps the average from relying on a single source.

### 2.4 Robustness fixes compared with the package's pipeline B

| Situation | Package pipeline B | This model |
|---|---|---|
| **New outlet** | Simulator has no intercept, so a new outlet gets about 1–3 min of service. Service MAE 11.9, bias −11.8 min. | Intercept + brand×dock + shrunk outlet effects: brand×dock average (stress-test MAE 6.07, bias −0.6). Trees treat the unknown outlet as a missing category. |
| **New district** | Crash (`KeyError`) | All-district hourly speed + pooled travel noise, and a flag (stress test: log-loss 0.1401) |
| **Road feed missing for a whole date** | Manual flag | **Automatic** switch to the fallback pipeline for that date |
| **Road feed missing for some district-dates** | Treated as clear roads, without any warning, so P(late) collapses | District training mean + `flag_disruption_imputed` |
| **Outlet missing from `outlets.csv`** | NaN windows, so P = 0 for every later stop | Window taken from the order row |
| **District missing from the speed table** | Crash | All-district hourly speed |
| **Categories** | Built from training **and test** data | Built from **training data only**, as in deployment. Unseen values are handled as missing. |

---

## 3. Model architecture

### 3.1 Prediction flow

```
 ┌─────────────────────────── INPUTS (planned information only) ───────────────────────────┐
 │ task1_test_inputs.csv (orders)      route_legs_test.csv (planned legs)                  │
 │ General Data: calendar · outlets · service_allowance · traffic_speed · road_conditions  │
 │               district_travel · vehicles                                                │
 └───────────────────────────────────────────┬─────────────────────────────────────────────┘
                                             ▼
 ┌──────────────── data_io.py ──────────────────┐
 │ read CSVs; calendar + pay12; "HH:MM" → min   │
 └──────────────────────┬───────────────────────┘
                        ▼
 ┌──────────────── features.py (feature frame + input guards) ────────────────────────────┐
 │ join order ↔ leg on (route_id, seq) · outlet, calendar, road, speed lookups            │
 │ GUARD outlet missing in outlets.csv      → window from the order row                   │
 │ GUARD district-date missing in road feed → district training mean, disr_imputed = 1    │
 │ GUARD district missing in speed table    → all-district hourly speed                   │
 │ 42 planned features: slack, expected travel, cumulative excess/waits/units, calendar…  │
 └──────────────────────┬─────────────────────────────────────────────────────────────────┘
                        ▼
 ┌──────────────── pipeline_b.py: feed check per date ────────────┐
 │ every stop of the date has disr_imputed = 1 (whole feed down)? │
 └──────────┬──────────────────────────────────────┬──────────────┘
         no │                                      │ yes
            ▼                                      ▼
   MAIN STACK (trained with road feed)     FALLBACK STACK (trained with disruption = 100)
            │                                      │          (same structure as main)
            ▼
 ┌──────────────── LAYER 1: route simulator (simulator.py) ──────────────────────────────┐
 │ 1,000 runs per route, seed 7 → p_sim · svc_sim_med/mean · arr_sim_mean/q90 ·          │
 │                                sim_margin · mu0                                        │
 └───────────────┬───────────────────────────────────────┬────────────────────────────────┘
                 │ simulator outputs (6)                 │ p_sim
                 ▼                                       │
 ┌──────────────── LAYER 2: LightGBM (4 models) ────────┐│
 │ planned (42) + simulator (6) ─► svc_l1  (L1, 600)    ││
 │ planned (42) + simulator (6) ─► svc_l2  (L2, 600)    ││
 │ planned (42) only            ─► late_direct (500)    ││
 │ planned (42) + simulator (6) ─► late_hybrid (500)    ││
 └───────────────┬──────────────────────────────────────┘│
                 ▼                                       ▼
 ┌──────────────── COMBINE ──────────────────────────────────────────────────────────────┐
 │ pred_service_min = max(1, ½ (svc_l1 + svc_l2))                                        │
 │ pred_late_prob   = clip( ⅓ (p_sim + late_direct + late_hybrid), 0.0005, 0.9995 )      │
 │ + components, arrival mean/q90, model_used, flag_new_outlet / district / imputed      │
 └───────────────┬───────────────────────────────────────────────────────────────────────┘
                 ▼
   submission_task1_final.csv (delivery_id, pred_service_min, pred_late_prob)
   task1_final_details.csv    (+ every component, arrival window, flags)
```

### 3.2 Inside layer 1: how the simulator computes a batch

The simulator scores all routes at once. It keeps a **routes × runs** matrix of "current time" and walks forward one stop position at a time:

```
 dep[R × N]  ← planned departure + start delay ~ empirical pool    (R routes, N = 1,000 runs)
 for stop position k = 0 … 9:
   ① SPEED    speed = SPD[district, ⌊dep/60⌋, monsoon]   (uses the SIMULATED departure hour)
   ② TRAVEL   planned × 100/disruption × weekday × 100/speed × exp(ε), ε ~ district pool
   ③ ARRIVE   round(dep + travel)
   ④ LATE     arrive > window_close
   ⑤ SERVICE  exp( μ0 + 0.251·late + u_route + e ),  e ~ residual pool  (min 1 minute)
   ⑥ DEPART   max(arrive, window_open) + service   ──► next stop
 summaries per stop over N runs → the 6 simulator outputs
```

- Each step is one numpy operation on an R × 1,000 matrix. The only Python loops are over ≤ 10 stop positions and 12 districts.
- Memory: about 80 MB for the full test set, about 2 MB for one day.
- The fixed seed makes the output repeatable.

### 3.3 Training: what is learned from which data

```
 91,894 training legs with actual times (2024-01-01 … 2026-02-14)
   labels: service = leave − max(arrival, window_open);   late = arrival > window_close
   │
   ├─► LAYER 1  simulator.fit
   │     service regression (31 β) → empirical-Bayes outlet effects (120, k = 1.18)
   │     → route effect + residual pool;  travel ratio → weekday factors + district noise pools;
   │     start-delay pool (25,198);  traffic_speed.csv → speed table [13 × 24 × 2]
   │
   ├─► simulator.run(training routes, 150 runs, seed 1) → 6 simulator features per training leg
   │
   ├─► LAYER 2  lightgbm.train × 4  (svc_l1, svc_l2, late_direct, late_hybrid)
   │
   └─► the same again with disruption = 100 → fallback stack;  district mean disruption → fill values
 Total: 24 s for main + fallback (4 LightGBM threads).
```

### 3.4 What is stored in `task1_final_pipeline_b.joblib`

```
Task1PipelineB  (version 2.0.0, n_sim = 1000, seed = 7, n_sim_train = 150)
├── main : _Stack
│   ├── cats {8}             training categories per categorical feature
│   ├── sim : RouteSimulator speed table, β[31], late penalty, outlet effects {120}, residual pools,
│   │                        weekday factors, district travel pools {12}, start-delay pool
│   ├── svc_l1, svc_l2       LightGBM Boosters (600 trees each)
│   └── late_direct, late_hybrid  LightGBM Boosters (500 trees each)
├── fallback : _Stack        same structure, trained with disruption = 100
├── disr_fill {12}           district mean disruption (for missing district-dates)
├── known_outlets, known_districts
└── train_info               rows, date range, shrinkage k, late penalty, fit time
```

### 3.5 Code modules

| Module | Responsibility |
|---|---|
| [`final_model/data_io.py`](final_model/data_io.py) | Read raw CSVs; calendar with `pay12`; clock parsing |
| [`final_model/features.py`](final_model/features.py) | Leg-level feature frame + input guards |
| [`final_model/simulator.py`](final_model/simulator.py) | Layer 1: speed table, service and travel fitting, Monte-Carlo engine (fixed version) |
| [`final_model/pipeline_b.py`](final_model/pipeline_b.py) | **Final model**: layer 2 LightGBM, combining the outputs, main + fallback stacks, feed check, flags, public API (`fit`, `predict_frame`, `predict`) |
| [`final_model/model.py`](final_model/model.py) | The simulator-only alternative |
| [`train_final.py`](train_final.py) | Validation, final training, saving, submission, checks |

The model does not need the package's `src` folder to make predictions.

### 3.6 Place in the production system

```
 ingest → data contract (schemas, freshness) → feature layer (guards)              ← features.py
        → MODEL LAYER: champion = this model (simulator + LightGBM)
                       fallback = its no-road stack (automatic)                     ← pipeline_b.py
        → business rules (risk threshold, P80 allowance, arrival window, overrides)
        → output + audit log
 around it: Docker image · model registry with one-step rollback · 16:00 scoring + 06:00 re-score
            with the road feed · weekly accuracy check vs actuals · monthly retrain (24 s)
```

---

## 4. Inputs and outputs

**Inputs:**
- `task1_test_inputs.csv` (orders)
- `route_legs_test.csv` (planned legs)
- the 7 General Data tables

Only planned information is used.

**Outputs**, one row per order. The first three columns form the submission.

| Column | Meaning |
|---|---|
| `pred_service_min` | Service time in minutes (average of the two LightGBM service models) |
| `pred_late_prob` | Probability of arriving after window close (average of simulator, direct and hybrid) |
| `p_sim`, `p_lgb_direct`, `p_lgb_hybrid` | The three lateness components, for explaining and monitoring |
| `svc_sim_mean`, `svc_sim_median`, `svc_lgb_l1`, `svc_lgb_l2` | The service components |
| `arr_mean_min`, `arr_q90_min` | Simulated mean and 90th-percentile arrival time (minutes after midnight). Can be used for the store manager's arrival window. |
| `model_used` | `main`, or `fallback_no_road` |
| `flag_new_outlet`, `flag_new_district`, `flag_disruption_imputed` | Data-quality flags for the dispatcher |

---

## 5. Performance

### 5.1 Time-based validation

Each window was trained only on data before it, using the final configuration.

| Window | Stops | Late rate | Mean P | Log-loss | Brier | AUC | Service MAE | RMSE |
|---|---|---|---|---|---|---|---|---|
| Fold: same season 2025 (02-17 to 03-29) | 4,986 | 0.215 | 0.209 | **0.1510** | 0.0484 | 0.979 | **3.57** | 5.31 |
| Fold: last 6 weeks 2026 (01-01 to 02-14) | 5,461 | 0.133 | 0.133 | **0.1287** | 0.0402 | 0.977 | **3.74** | 5.88 |
| Origin 2024-10-01 | 3,366 | 0.255 | 0.252 | 0.1678 | 0.0536 | 0.977 | 4.75 | 8.68 |
| Origin 2025-01-01 | 3,343 | 0.139 | 0.138 | 0.1477 | 0.0463 | 0.970 | 3.61 | 5.44 |
| Origin 2025-04-07 (Avurudu) | 2,923 | 0.293 | 0.293 | 0.1474 | 0.0457 | 0.984 | 5.25 | 8.81 |
| Origin 2025-06-02 (monsoon) | 3,321 | 0.286 | 0.277 | 0.1604 | 0.0510 | 0.981 | 4.25 | 6.30 |
| Origin 2025-08-04 | 3,366 | 0.139 | 0.134 | 0.1308 | 0.0409 | 0.977 | 3.93 | 6.52 |
| Origin 2025-10-06 | 3,309 | 0.293 | 0.286 | 0.1551 | 0.0488 | 0.982 | 4.72 | 7.28 |
| Origin 2025-12-01 | 3,220 | 0.144 | 0.143 | 0.1290 | 0.0396 | 0.979 | 4.16 | 7.79 |
| **All 7 origins pooled** | **22,848** | 0.220 | 0.216 | **0.1484** | 0.0466 | **0.980** | **4.37** | 7.32 |

**Calibration:** the mean predicted P is within 0.01 of the observed late rate in every window.

**Service bias** (actual minus predicted) is +0.2 to +1.7 min: service is slightly underestimated, most in festival and peak windows.

### 5.2 Against the baselines and the submitted models, on the same 2 folds

| Model | Log-loss 2025 | Log-loss 2026 | Service MAE 2025 | MAE 2026 | Boosted models | Training |
|---|---|---|---|---|---|---|
| Overall late rate / planning allowance | 0.5229 | 0.4076 | 6.47 | 7.09 | 0 | – |
| Outlet late rate / outlet median | 0.3926 | 0.3062 | 4.55 | 5.28 | 0 | – |
| Simulator layer alone | 0.1500 | 0.1285 | 3.61 | 3.80 | 0 | 1 s |
| Package pipeline B (unfixed) | 0.1518 | 0.1291 | 3.57 | 3.75 | 4 | ~1.3 min (documented) |
| **Final model (pipeline B fixed)** | **0.1510** | **0.1287** | **3.57** | **3.74** | **4** | **24 s incl. fallback** |
| Final blend (submitted) | 0.1512 | 0.1283 | 3.55 | 3.72 | 11 + 2 simulators | ~39 min (documented) |

### 5.3 Paired route-clustered tests

**How to read the table:**
- **Difference** = loss of the final model minus loss of the other model. A negative value means the final model is better.
- The 95% interval comes from resampling whole routes.
- The margins are 0.003 for log-loss and 0.10 min for MAE.
- **"Equivalent"** means the TOST test shows the whole difference lies inside the margin.

| Compared with | Data | Target | Difference [95% interval] | p | TOST p | Result |
|---|---|---|---|---|---|---|
| **Submitted blend** | fold 2025 | lateness | −0.0003 [−0.0017, +0.0011] | 0.70 | <0.001 | **Equivalent** |
| **Submitted blend** | fold 2025 | service | +0.010 [−0.009, +0.029] | 0.30 | <0.001 | **Equivalent** |
| **Submitted blend** | fold 2026 | lateness | +0.0004 [−0.0008, +0.0017] | 0.51 | <0.001 | **Equivalent** |
| **Submitted blend** | fold 2026 | service | +0.026 [+0.008, +0.044] | 0.005 | <0.001 | **Equivalent** (0.026 min = 1.6 s per stop) |
| Package pipeline B | fold 2025 | lateness / service | −0.0008 / −0.005 | 0.14 / 0.56 | <0.001 | Equivalent: the fixes cost nothing |
| Package pipeline B | fold 2026 | lateness / service | −0.0004 / −0.004 | 0.33 / 0.59 | <0.001 | Equivalent |
| Its simulator layer alone | 7 origins | lateness | +0.0010 [−0.0004, +0.0024] | 0.15 | 0.003 | Equivalent |
| Its simulator layer alone | 7 origins | service | **−0.051** [−0.077, −0.027] | <0.001 | <0.001 | LightGBM layer **significantly better**, within the margin |

**What the tests show:**
- **Against the submitted blend:** **equivalent on both targets in both folds**, with 4 boosted models instead of 11 and seconds of training instead of about 39 minutes.
- **The fixes cost no accuracy:** the model is equivalent to the package's pipeline B.
- **The LightGBM layer** improves service time significantly and consistently, by 0.04–0.06 min (better in 9 of 9 windows). It leaves lateness unchanged.

### 5.4 Stress checks

**Built into `train_final.py`**, results in [`artifacts/checks.txt`](artifacts/checks.txt):

| Check | Result |
|---|---|
| Reload the joblib file and predict again | Identical predictions ✅ |
| Road feed removed for 2026-02-16 | All 135 stops of that date switched to the fallback pipeline automatically; no NaN ✅ |
| Outlet `OUT001` renamed to an unseen id | Flagged on 60 rows; service 10.86 → 10.85 min; no NaN, no crash ✅ |
| District `Kandy` renamed to an unseen name | 768 rows flagged; no NaN, no crash ✅ |

**From the stress-test study** (M4fix is this model's configuration), in [`../evidence/robustness/`](../evidence/robustness/):

| Scenario | This model | Package pipeline B | Pipeline A without CatBoost |
|---|---|---|---|
| 20% of outlets never seen: log-loss / service MAE / bias | 0.1768 / 6.07 / −0.6 | 0.1934 / 11.94 / −11.8 | 0.1705 / 6.73 / +0.2 |
| Unseen district: log-loss | 0.1401 | crash | crash (0.2746 if forced to run) |
| Edge cases (master-data gaps, missing road rows) | All run, no silent collapse | 1 crash, 2 silent errors | 3 crashes, 1 silent error |
| Festival ramp days / normal days (log-loss ratio) | 1.12 | 1.12 / 1.13 | 1.13 / 1.18 |
| Road feed missing (fallback): log-loss Δ | +0.076 | – | +0.077 |

---

## 6. Speed and resources

| | Final model | Submitted blend |
|---|---|---|
| Training, all 91,894 legs, main + fallback | **24 s** (4 LightGBM threads) | about 39 min (`train.py`, documented) |
| Scoring all 5,014 test stops | **0.7 s** | not re-measured |
| Model file | 9.5 MB | about 33 MB (A + B) |
| Libraries | lightgbm, numpy, pandas | lightgbm, xgboost, catboost, scikit-learn, numpy, pandas |
| Boosted models | 4 (+ 4 in the fallback) | 11 |

---

## 7. Comparison with the submitted blend on the test set

| Measure | Value |
|---|---|
| Correlation of P(late) | **0.9990** |
| Correlation of service time | **0.9992** |
| Mean absolute difference in P(late) | 0.0069 |
| Mean absolute difference in service | 0.28 min |
| Mean P(late): final / blend | 0.2201 / 0.2188 |
| Mean service: final / blend | 18.78 / 18.64 min |

The final model and the blend produce almost the same predictions.

---

## 8. How to use it

### 8.1 Retrain and rescore

```powershell
cd D:\datathon_xpection\Xception_Datathon\research\final_model
py -3.13 train_final.py --data-dir D:\datathon_xpection\Xception_Datathon\data
```

The script validates (2 folds + 7 origins), trains on all data, saves, writes the submission and runs the checks. It takes about 2 minutes. It needs pandas, numpy, lightgbm and joblib, plus scipy and scikit-learn for the validation metrics. The model was built with LightGBM 4.7.0, the same version as the package.

### 8.2 Load and predict

```python
import sys, joblib, pandas as pd
sys.path.insert(0, r'D:\datathon_xpection\Xception_Datathon\research\final_model')   # makes `final_model` importable
from final_model import data_io

model = joblib.load(r'...\research\final_model\artifacts\task1_final_pipeline_b.joblib')
g = data_io.load_general(r'...\Xception_Datathon\data')
orders = pd.read_csv(r'...\data\Test Data\task1_test_inputs.csv')
legs = pd.read_csv(r'...\data\Test Data\route_legs_test.csv')
pred = model.predict(orders, legs, g)       # delivery_id, pred_service_min, pred_late_prob, components, flags
```

> The joblib file is a Python pickle. Load it only from a trusted source, with the `final_model` package importable. For portable storage:
> - the LightGBM boosters can be saved in LightGBM's native text format (`booster.save_model`)
> - the simulator parameters can be saved as `.npz` + JSON

---

## 9. Operating rules

| Situation | What the model does | What operations should do |
|---|---|---|
| Road feed missing for a whole date | Fallback pipeline; `model_used=fallback_no_road` | Expect weaker lateness ranking (log-loss about +0.08) |
| Road feed missing for some districts | District mean; `flag_disruption_imputed=1` | Treat those stops' P(late) as less certain |
| **Stale feed (yesterday's values)** | **Do not supply it.** Leave the rows missing. | A stale feed scores worse than no feed (log-loss 0.308 vs 0.216) |
| New outlet | Simulator: brand×dock average. Trees: unknown category. `flag_new_outlet=1`. | It is learned automatically at the next retrain |
| New district | All-district speed and noise; `flag_new_district=1` | Add the district to `traffic_speed.csv` and `road_conditions` |
| Monthly | Retrain (24 s) | Promote only if the new model is not worse than the current one on the last 8 weeks (section 5.3 tests) |
| Weekly | – | Compare predictions with actual outcomes. Alert if log-loss is above 1.25× its baseline or service bias exceeds 1 min for any brand. |
| Monitoring the components | `p_sim`, `p_lgb_direct` and `p_lgb_hybrid` are in the details file | If the components start to disagree a lot, the data has probably shifted |

---

## 10. Limitations

1. **Cold-start lateness:** on never-seen outlets, log-loss is 0.1768, against 0.1697 for the simulator alone. The trees use `outlet_id`, which is unknown for a new outlet. Possible fix: for flagged new outlets, give the simulator component more weight. Not yet tested.
2. **Service is slightly underestimated** on average (+0.2 to +1.7 min), most in festival and peak periods. The simulator's start-delay distribution is pooled, while festival ramps roughly double the start delay. The test window has no festival ramp.
3. **Delays on the same day and district are not correlated in the simulation.** A bad-traffic day slows all legs in a district together, but the simulator draws travel noise independently for each leg; this is captured only partly, through the route effect. A shared day×district noise term is on the roadmap.
4. **The service output is a mean–median compromise.** It averages an L1 (median) model and an L2 (mean) model, which hedges against the undisclosed scoring metric (MAE or RMSE).
5. **The blend comparison uses saved predictions.** Pipeline A could not be retrained here, because CatBoost was not installable.

---

## 11. Relation to the datathon submission

| | Package (`datathon_final_v3`) | This folder |
|---|---|---|
| Task 1 submission | `submissions/submission_task1.csv`: **11-model blend** | `artifacts/submission_task1_final.csv`: **pipeline B, fixed** |
| Model files | `task1_A.joblib` (23.8 MB), `task1_B.joblib` (9.6 MB), `task1_blend.json` | `task1_final_pipeline_b.joblib` (9.5 MB) |
| Validation (2 folds) | Log-loss 0.1512 / 0.1283, MAE 3.55 / 3.72 | Log-loss 0.1510 / 0.1287, MAE 3.57 / 3.74 (**equivalent**) |
| Test predictions | – | Correlation with the blend: 0.999 (P), 0.999 (service) |

**Whether to switch the submission is a team decision.**
- **For switching:** this model is equivalent in accuracy, simpler, robust, and it is the one this analysis recommends.
- **Against switching:** the package's README, notebook, `models/README.md`, architecture document and validation outputs all describe the blend. Switching means updating them all, regenerating the PDFs and rebuilding the zip before the deadline (**9 Oct 2026, 23:59**).

**A low-risk option:** keep the blend as the submission (the predictions are 99.9% correlated anyway), and present this model as the production model in the demo video and the Q&A.

### Alternative: the simulator alone

[`artifacts/alternative_simulator_only/`](artifacts/alternative_simulator_only/) holds the simulator layer on its own (v1.0.0): 1 s training, numpy only.

- Lateness: equivalent to this model.
- Service time: about 0.05 min (3 s) per stop less accurate.
- New outlets: slightly better, log-loss 0.1697.

It is the most minimal option if LightGBM is ever unwanted.
