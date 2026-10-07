# Data preprocessing, label construction and feature engineering

**Summary**
- **Labels (Task 1):** `service_min = leave_outlet_time − max(arrival_time, window_open_time)`; `late = arrival_time > window_close_time`.
- **Joins:** each dispatched order matches exactly one route leg on `(route_id, seq)`; never-run orders have no leg and are used for Task 2A only.
- **Cleaning:** nothing needed imputing; no clock time wraps past midnight; long service times are genuine and kept.
- **Features (Task 1):** planned-time information only: order size, outlet and window, vehicle, route position, expected travel from traffic and road disruption, calendar including the two days after payday.
- **Task 2A rules:** every order counted once (including deferred and never-run, with 24 never-run test-period orders recovered), in the ISO week of its order date; chilled demand only for Fresh.

All steps are implemented in `src/` and called by `train.py`. Raw CSVs are read from the data folder (see `src/config.py`); none are copied into this package. Each figure below is printed by `Xception_FinalNotebook.ipynb` (marked **N**) or by `notebooks/Xception_Experiments.ipynb` (marked **E**, with the section number).

## 1. Inputs and integrity checks (`src/data.py`)

**Joins** (N, section 1.1)

| Check | Result |
|---|---|
| `deliveries.(route_id, seq_in_route)` ↔ `route_legs.(route_id, seq)` | 1:1. All 91,894 training legs match exactly one dispatched order; all 5,014 test orders match one leg. |
| `not_run` orders (413 in training) | Have no route, so they are excluded from Task 1. They are kept for Task 2A as demand. |
| Outlet and planned arrival on the order row and on the leg | Agree in 100% of joined rows. |
| Delivery window on the order row and in `outlets.csv` | Agree in 100% of rows, so each order has exactly one window. |
| Next leg's `actual_depart_time` and the previous `leave_outlet_time` | Equal in 100% of rows. |

**Clock times.** All actual times in the supplied legs lie between 02:00 and 23:33 and no leg leaves an outlet before it arrives, so nothing wraps past midnight (N 1.1, E 1.5). One caveat: 20 leg ids and 16 route ids are missing from their otherwise consecutive sequences. They line up, date for date, with the 20 ambient `not_run` orders: 15 at the two Badulla outlets OUT114 and OUT115, whose latest recorded departure is 23:33, and one 5-stop Nuwara Eliya Fresh route. This is consistent with routes that would have finished after midnight having been removed from the data. It is an inference from the pattern; the files do not say so.

**Planned schedule.** `planned_travel = distance / free_flow_kmh × 60` exactly (N, section 2). The planner therefore ignores congestion, and it also ignores early-arrival waits.

## 2. Label construction

| Label | Definition | Evidence |
|---|---|---|
| `service_min` | `leave_outlet_time − max(arrival_time, window_open_time)` | The booklet says a vehicle that arrives early waits until the window opens. For the 4.4% of legs that arrive early, raw dwell (`leave − arrival`) rises with the minutes waited at a slope of **0.93**: the wait sits inside it, and its median is 30 min against 15 for the other legs. Under the chosen definition the medians are 13 and 15 and the slope on the wait is −0.07. Service is never ≤ 0 (minimum 2, median 15, mean 19.0, maximum 428 min). (N 1.2, E 1.1) |
| `late` | `arrival_time > window_close_time` (strict) | A log-service model without any lateness term leaves a step in its residual at the window close: −0.062 for arrivals 1 to 5 minutes before close, +0.031 for the 279 legs that arrive exactly at the closing minute, +0.166 for arrivals 1 to 5 minutes after. So lateness is decided on the arrival clock at the window close, and late deliveries take longer to handle ("staff moved to other duties"). Base rate 19.6% (Fresh 20.4%, Style 5.5%, Tech 2.5%). (E 1.2) |

**Strict or not.** 279 training legs (0.3%) arrive exactly at the closing minute. Their mean residual, +0.031, lies between the on-time and the late groups. Times are recorded in whole minutes, so some of these vehicles may have arrived seconds after close; the data cannot tell. We follow the booklet's wording, "arrives after the outlet's delivery window has closed", and use the strict rule. (E 1.2)

**Deferred orders** (dispatched on a later date) are kept. The leg's `date` is the dispatch date, and the days between order and dispatch are a feature.

**Cleaning.** Nothing needed imputation: test features are complete and `road_conditions` has a row for the district and date of all 5,014 test legs (E 1.6). The long right tail of service time is kept as it is.

## 3. Structure found in the data (it drives the features and the simulators)

| Component | Finding |
|---|---|
| Route start delay | Actual minus planned departure of the first leg: mean 7.7 min, sd 6.0, range 0 to 63 (N, section 2). It is **not** identically distributed: it averages 7.0 min when `festival_ramp` is below 0.6 and 14.1 min when it is 0.6 or more (13.6 to 14.6 at each ramp level). Both simulators draw the start delay from one pooled distribution. The test window (2026-02-16 to 2026-03-28) has `festival_ramp` = 0 on every day, so its start delays come from the ordinary regime and this submission's predictions are not affected. A deployment that covers festival weeks should draw the delay by ramp level. (E 1.4) |
| Travel time | `actual ≈ planned × 100/speed_index[district, hour of actual departure, monsoon] × 100/disruption_index[district, date] × weekday factor × noise`. The fitted log-coefficients on speed and disruption are −0.995 and −1.003. Saturday is about 9% slower and Tuesday to Thursday about 6% faster than Monday. The noise depends on the district: sd about 0.35 in the hill districts Badulla and Nuwara Eliya, 0.12 to 0.15 elsewhere. (N, section 2) |
| Service time | Log-linear in outlet, order size, weekday, monsoon, payday, festival ramp and lateness: R² 0.79, residual sd 0.26 (E 1.6). Coefficients: 0.46 on log units, 0.13 monsoon, 0.26 payday, 0.25 late. |
| Payday after-effect | Service is also slower on the first and second calendar day after a payday: residual +0.062 and +0.064 in a model that has only the payday flag, and 0.000 on the third day (E 1.3). See the `pay12` feature below. |
| Delay propagation | Service starts at `max(arrival, window_open)` and the next leg departs when service ends, so a delay carries along the route. |

## 4. Task 1 features (all known at planning time)

- **Order:** units, weight and volume in both frames; their logs in frame B; volume per unit in frame A only; temperature class; frame B carries the number of days deferred, frame A a deferred yes/no flag.
- **Outlet and window:** outlet id, dock type, parking constraint, window open, close and length, service allowance.
- **Vehicle:** id and type in both frames; vehicle temperature, capacities and route load fraction in frame A only.
- **Route structure:** stop position, number of stops, last-stop flag, route start; cumulative planned travel, allowance, distance and units before the stop; cumulative planned early-arrival waits (which the planner ignores); slack of the planned arrival to window open and close.
- **Traffic mechanism:** speed index at the planned departure and arrival hour, the date's disruption index, expected travel = planned × 100/speed × 100/disruption, and its cumulative excess over plan.
- **Calendar:** weekday, monsoon, payday, holiday and festival ramp in both frames; month in frame A only. One ramp per festival and a linear trend are used only in pipeline B's parametric service model, never in the tree models.
- The two frames are built separately and do not hold identical columns; the exact lists are `CAT` and `NUM` in `src/features_a.py` and `src/task1_b.py`.
- **`pay12`:** 1 on the first and second calendar day after a payday (`src/data.py`, `add_payday_window`). It is counted in calendar days from `calendar.csv`, so it is defined even when the day after payday is not an operating day. It is in both feature frames, in the tree models' feature lists and in the simulator's service model. Evidence: the residual pattern above; in training data the effect is clear for Fresh (+0.077 in log service, s.e. 0.005) and Style (+0.086, 0.013), not for Tech. In validation (E 2.3, 2.4) both folds score slightly better (log-loss 0.1517 → 0.1512 and 0.1290 → 0.1283; MAE 3.5646 → 3.5549 and 3.7282 → 3.7167), but these overall changes are within the folds' sampling uncertainty. The gain is on the targeted days: service bias there fell from about 1.65 to about 0.5 minutes.
- **Simulator outputs:** P(late), mean and 90th-percentile arrival, margin to window close, median and mean service, and the parametric log-service mean. Monte-Carlo paths per route: pipeline B uses 150 for the training features and 1,000 for prediction (300 inside the validation folds of `validate.py`); pipeline A uses 200 for its simulator features in training and prediction, and 1,000 for the simulator's own P(late) at prediction.
- **Tried and rejected (final checks).** Each had to improve both validation folds by more than their noise.
  - *Recalibrating P(late)*: Platt scaling, isotonic regression, and a logistic stack of the A and B probabilities, each fitted on one fold's predictions and scored on the other. The Platt slope came out at 1.00 and 1.07, so the blend is already calibrated. Held-out log-loss: shipped 0.12826 / 0.15124; Platt 0.12831 / 0.15130; isotonic 0.13027 / 0.15224; stack 0.12840 / 0.15122.
  - *1,000 instead of 150 simulator paths for pipeline B's training features*, matching prediction. Log-loss 0.15104 → 0.15104 and 0.12907 → 0.12887; MAE 3.566 → 3.559 and 3.743 → 3.729. The gain is consistent but far inside the fold uncertainty (about ±0.12 min MAE), and smaller than the cross-platform retraining noise (see README, Reproducibility). The shipped setting is kept.

## 5. Task 2A data preparation and model (`src/task2a_demand.py`)

**Demand history.** Every order is counted once in the calendar `iso_year` / `iso_week` of its `order_date`, including `deferred` and `not_run` orders. Chilled volume is the volume of `temp_requirement == chilled` orders, which occur only for Fresh.

| Source | Orders |
|---|---|
| `deliveries_train.csv` (2024-01-01 to 2026-02-14) | 92,307 |
| `task1_test_inputs.csv` (2026-02-16 to 2026-03-28) | 5,014 |
| Never-run orders of the test period, recovered | 24 |
| Total | 97,345 |

**The hidden orders.** `task1_test_inputs.csv` holds dispatched orders only (its `dispatch_status` is `attempted` or `deferred`), but the booklet counts never-dispatched orders as demand. The training file's `delivery_id`s are consecutive with no gap and follow (date, outlet, temperature) order; the test file's ids have 24 gaps (E 3.1). Each gap is an order that never ran. Its date and outlet follow from its neighbours: a gap right after an outlet's ambient order is that outlet's chilled order.
- *Check of the rule:* removing the 413 never-run orders from the training file and applying the rule recovers all 413 ids, with the right date, outlet and temperature for all 393 chilled ones and for 3 of the 20 ambient ones (E 3.2).
- *What was recovered:* 24 chilled Fresh orders at Colombo outlets (Peliyagoda), the same kind as 390 of the 413 never-run orders in training.
- *Volumes:* unknown. They cannot enter the volume regressions. For the weekly history they are filled with the model's expected volume: 39.0 m³ in total, 0.65% of Peliyagoda Fresh volume in those six weeks and 1.78% of its chilled volume (E 3.3). Never-run orders in training are of ordinary size (mean log-volume residual −0.016, residual sd 0.151).
- *Why it barely matters for this model:* the forecast is built from a schedule (which outlet orders on which weekday), not from weekly totals. All 24 recovered orders fall on weekdays the schedule already treats as chilled days for their outlet, and the 60 forecasts are identical to the last decimal with and without them (E 3.3). A model fitted to weekly totals would see the last six weeks slightly too low.

**Structure of demand** (E 3.5)
- Order counts are regular. Every Fresh outlet (80) places an ambient order on every operating day and a chilled order on its own 4 weekdays; every Style outlet (25) orders on one weekday. The schedule reproduces every one of the 55,600 + 37,055 + 2,890 Fresh and Style orders in the history, with no outlet-day wrong.
- Tech (15 outlets) is irregular: at most one order per outlet and day. The model uses the observed outlet × weekday rate.
- No order falls on a non-operating day. Closed days lose their orders; they are not moved.
- The day after a closure has no effect on Fresh volume per order (coefficient −0.007 in log volume, E 3.4). There is a payday window: Fresh volume per order is about 14% higher on payday and on the next two days (N 4.2).

**Features** (all from `calendar.csv`, so known for the forecast weeks): outlet effect, linear trend, weekday, payday and the two days after it, monsoon, an annual sine and cosine pair for Fresh, dummies for the recurring Style peak weeks (ISO 10, 15 and 32), and one ramp per festival (`festival_ramp` × the next festival), because festivals differ in strength: the fitted New Year effect on Fresh volume is +92% at full ramp and Thai Pongal's is +24% (N 4.2). The Task 2A payday window marks days 1 and 2 after the *nearest* payday, which is how the model was built and validated. It differs from the Task 1 `pay12` flag (days 1 and 2 after the *previous* payday) on two history dates, 2025-02-27 and 2026-02-27, where the next payday is one day away, and on no date in the forecast weeks.

**Model.** Four log-linear regressions of volume per order (Fresh ambient, Fresh chilled, Style, Tech), returned to m³ with Duan's smearing factor. Weekly forecast = Σ over scheduled orders of expected count × expected volume; chilled = the Fresh chilled segment. The output is rounded to 3 decimals; chilled is exactly 0 for Style and Tech and never exceeds the total.

**Model comparison** (`python validate.py --task 2a`; E section 4). The final model and the earlier model (`src/task2a_benchmark.py`: schedule counts × a per-brand regression of daily volume per order, chilled through a GLM share) were refitted at 25 origins, every second Monday from 2025-01-06 to 2025-12-08, each on orders dated before the origin, and scored on the next 10 ISO weeks with the same formulas. WAPE = Σ|forecast − actual| ÷ Σ actual, pooled over the rows named.

| WAPE | Final model | Benchmark |
|---|---|---|
| Total, all 25 origins × 60 rows | **3.06%** | 3.76% |
| Fresh chilled, all origins | **2.17%** | 4.23% |
| Total by brand: Fresh / Style / Tech | 1.90% / 5.02% / 28.03% | 2.54% / 6.09% / 28.73% |
| Mean of the 25 per-origin WAPEs, total / chilled | 3.06% / 2.18% | 3.76% / 4.23% |
| Origin 2025-03-31 (ISO weeks 14 to 23, the test weeks one year earlier), total / chilled | **3.16% / 1.95%** | 4.33% / 5.52% |
| Origins won, total / chilled | 25 / 25 | 0 / 0 |

For scale, the recent-8-week mean scores 7.62% and the same week last year 9.19% on the pooled total. Tech's error is large for every method because it has a few random orders per depot-week; it carries about 3% of the volume, which is why the pooled WAPE is the headline and not an unweighted average over series (11.84% for the final model). One caution: the Style peak weeks were chosen with the full history in view, so the earliest origins benefit slightly from hindsight in that one design choice. The benchmark's week-10 dummy has the same property.

## 6. Task 2B data preparation

- The trip-time formula is the booklet's: outbound + inter-stop × (n − 1) + Σ service allowance (brand, dock type).
- Only `available` vehicles of the Peliyagoda depot are used.
- Each order's feasibility on each vehicle (temperature, access, depot, capacity, time budget) is computed before optimisation.
