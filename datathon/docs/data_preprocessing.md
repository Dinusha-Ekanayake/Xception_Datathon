# Data preprocessing, label construction and feature engineering

All steps are implemented in `src/` and called by `train.py`. Raw CSVs are read from `DATA_DIR`; none are copied into this package.

## 1. Inputs and integrity checks (`src/data.py`)

**Joins**

| Check | Result |
|---|---|
| `deliveries.(route_id, seq_in_route)` ↔ `route_legs.(route_id, seq)` | 1:1. All 91,894 dispatched training orders match exactly one leg, and 5,014/5,014 test orders match. |
| `not_run` orders (413) | Have no route, so they are excluded from Task 1. They are kept for Task 2A as demand. |
| Outlet, vehicle, date, planned arrival | Agree in 100% of joined rows. |

**Windows**
- The window on the order row equals the `outlets.csv` window in 100% of rows.
- For `mall_dock` outlets, that window is the mall window.
- So there is exactly one applicable window per order.

**Clock times**
- All times fall within 02:00–23:33, so there is no midnight wrap.
- No values are missing or negative.
- The next leg's `actual_depart_time` equals the previous `leave_outlet_time` in 100% of rows.

**Planned schedule**
- `planned_travel = distance / free_flow_kmh × 60` exactly.
- The next planned departure equals planned arrival + `service_allowance`, with std 0.
- The planner therefore ignores both early-arrival waits and congestion.

## 2. Label construction

| Label | Definition | Evidence |
|---|---|---|
| `service_min` | `leave_outlet_time − max(arrival_time, window_open_time)` | The booklet says early vehicles wait for the window. For the 4.4% of early arrivals, `leave − arrival` regressed on the wait has slope **0.93** (0.95 when controlling for the allowance): the wait is inside it. Its median is 30 min vs 15 for on-window arrivals. With `max(arrival, open)` the early and on-time distributions line up (correlation with the wait −0.11). Minimum 2 min, never ≤ 0; median 15, mean 19.0. |
| `late` | `arrival_time > window_close_time` (strict) | Service-time residuals show a step **exactly at close**: arrivals in (−5, 0] min have mean log-residual −0.048, arrivals in (0, 5] have +0.168. The generator itself treats "> close" as late and makes late deliveries about 25% slower ("staff moved to other duties"). Base rate 19.6% (Fresh 20.4%, Style 5.5%, Tech 2.5%). |

Deferred orders (dispatched on a later date) are kept. The leg's `date` equals `dispatch_date`, and `days_deferred` is a feature.

**Cleaning.**
- Nothing needed imputation. Test features are complete, and `road_conditions` covers every district-date through 2026-06-28.
- The long right tail of service time (max 428 min, Tech) is genuine and is kept.
- For the two-agent evaluation, labels were asserted to be identical row by row.

## 3. Generator findings (reverse-engineered; they drive the features and the simulator)

| Component | Finding |
|---|---|
| Route start delay | `actual − planned` departure at seq 0: mean 7.7 min, sd 6.0, range 0–63. i.i.d.: it does not depend on brand, depot, dow, monsoon, vehicle, or whether the vehicle's previous route overran. |
| Travel time | `actual = planned × 100/speed_index[district, hour(actual depart), monsoon] × 100/disruption[district, date] × dow × e^ε`. Log-coefficients −0.996 and −1.004. The actual-depart hour fits best (residual sd 0.187, vs 0.229 using the planned hour). dow factor: Saturday +10%, Tue–Thu −5%. ε depends on district: hill districts ≈ 0.35, urban/highway ≈ 0.13. |
| Service time | log-linear, R² 0.78, residual sd 0.265. Per-outlet effect (sd 0.24; 2024 vs 2025 estimates correlate r = 0.987) + 0.42·log units + dow + 0.13·monsoon + 0.25·payday + **festival-specific** ramps (Christmas far above Thai Pongal) + 0.25·late + chilled + van; mild upward drift. |
| Delay propagation | Service starts at max(arrival, open). Next departure = service start + service, so delays compound along the route. Routes are independent. |

## 4. Features (all known at planning time)

**Order**
- units, weight, volume (and their logs), volume per unit, temperature requirement, `deferred` / `days_deferred`.

**Outlet and window**
- outlet id, dock type, parking constraint, window open/close/length, service allowance.

**Vehicle**
- id, type, temperature, capacities, route load fraction.

**Route structure**
- seq, number of stops, position fraction, last-stop flag, route start.
- Cumulative planned travel, cumulative allowance, cumulative distance.
- Cumulative planned early-arrival waits (the planner ignores these).
- Cumulative units before the stop.
- Slack of planned arrival to window close and from window open.

**Traffic mechanism**
- Speed index at planned departure/arrival hour and the date's disruption index.
- Expected travel = planned × 100/speed × 100/disruption, and its cumulative excess over plan.

**Calendar**
- dow, month, monsoon, payday, holiday, festival ramp, festival-specific ramps.
- A linear trend, used **only** in the parametric service model. Tree models get no time index: a trend feature raised a GBM's service MAE from 3.74 to 4.07.

**Simulator outputs** (Monte-Carlo, 150–1,000 paths per route)
- P(late), mean and 90th-percentile arrival, margin to close, median/mean service, and the parametric log-service mean.

## 5. Task 2A data preparation

**Demand history**
- Every order is counted once, including `deferred` and `not_run`. Sources: `deliveries_train.csv` + `task1_test_inputs.csv` (97,321 unique ids).
- Each order is assigned to the calendar `iso_year`/`iso_week` of its `order_date`. Chilled volume = volume of `temp_requirement == chilled` orders, which only occur for Fresh.
- No orders fall on non-operating days. History ends Saturday 2026-03-28, so week 2026-13 is complete (Sunday never operates).

**Structure**
- Fresh and Style order *counts* follow exact weekday schedules (count CV = 0 per depot × brand × dow). Tech is Poisson-like.
- Order counts on the day after a closure equal the weekday baseline (ratio 1.000). Orders on closed days are **lost, not shifted**. Fresh volume per order is +5% on those days.
- Chilled share of Fresh volume: no festival effect (p = 0.43). It varies by weekday from 0.324 (Fri) to 0.392 (Tue) and drifts down slowly. It is therefore modelled weekday-aware, not as a constant.

**Features**
- Festival-specific ramps (`festival_ramp × 1[next festival = f]`), payday and payday lag, post-holiday, holiday, monsoon, day-after-closure, dow, depot, trend, and the Style week-10 event.

## 6. Task 2B data preparation

- The trip-time formula is taken exactly from the booklet: outbound + inter_stop × (n − 1) + Σ service allowance(brand, dock).
- Only `available` vehicles from the Peliyagoda depot are used.
- Each order's individual feasibility (temperature, access, depot, per-order capacity, budget) is precomputed before optimisation.
