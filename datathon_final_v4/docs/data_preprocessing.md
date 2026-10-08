# Data preprocessing

This document follows the five headings of the Challenge Booklet: data preparation, label construction, data cleaning, feature engineering and rationale. All steps are implemented in `src/` and run by `train.py`. Each figure is printed by `Xception_FinalNotebook.ipynb` (cited as "final notebook" with its section number) or by `notebooks/Xception_Experiments.ipynb` ("experiments notebook"). Raw CSV files are read from the data folder and are not copied into the package.

## 1. Data preparation

| Source | Rows | Period | Use |
|---|---|---|---|
| `deliveries_train.csv` | 92,307 orders | 2024-01-01 to 2026-02-14 | Task 1 training, Task 2A history |
| `route_legs_train.csv` | 91,894 legs | same period | Actual times: source of both labels |
| `task1_test_inputs.csv`, `route_legs_test.csv` | 5,014 orders, 5,014 legs | 2026-02-16 to 2026-03-28 | Task 1 prediction, Task 2A history |
| General Data (7 tables) | | calendar and road conditions run to 2026-06-28 | Outlets, vehicles, calendar, traffic, road conditions, district travel, service allowances |

**Join.** Each dispatched order is matched to one route leg on `(route_id, seq_in_route)` = `(route_id, seq)`. The match is one-to-one for all 91,894 training legs and all 5,014 test orders. The 413 `not_run` orders have no leg; they are excluded from Task 1 and kept as demand for Task 2A (`src/data.py`; final notebook, section 3.1).

**Task 2A history.** The Booklet gives four data rules; each is met as follows (`src/task2a_demand.py`).

| Rule in the Booklet | Implementation |
|---|---|
| "Count every order once, including orders that were deferred or never dispatched." | One row per `delivery_id`; `deferred` and `not_run` orders are included. |
| "Assign each order to the week the store requested the order." | Week of `order_date`, not of `dispatch_date`. |
| "Use `iso_year` and `iso_week` from `calendar.csv`." | Joined from `calendar.csv` on the order date. |
| "Only Fresh has chilled demand. Set `pred_chilled_volume_m3` to 0 for Style and Tech." | Chilled volume is the Fresh chilled segment; exactly 0 for Style and Tech. |

**Never-run orders of the test period (inferred).** `task1_test_inputs.csv` contains dispatched orders only. Training `delivery_id` values are consecutive and sorted by date, outlet and temperature class; the test file has 24 gaps. Each gap is treated as an order that never ran, with date and outlet taken from its neighbours. This is an inference, not a recorded fact. Withholding the 413 known never-run orders from the training file and applying the same rule finds all 413 ids, with the correct outlet and temperature class for all 393 chilled orders and for 3 of the 20 ambient ones. All 24 inferred orders are chilled Fresh orders at Colombo outlets. The history therefore holds 92,307 + 5,014 + 24 = 97,345 orders. Their volume is unknown and enters no regression; the 60 forecasts are identical with and without them (final notebook, section 7.4; experiments notebook, section 3).

## 2. Label construction

Neither Task 1 target is a column. Both are built from the actual times in `route_legs_train.csv` (`src/data.py`).

| Label | Definition |
|---|---|
| `service_min` | `leave_outlet_time` minus the later of `arrival_time` and `window_open_time` |
| `late` | 1 if `arrival_time` is strictly after `window_close_time`, else 0 |

**Service time.** The Booklet states that a vehicle arriving early waits until the window opens. For the 4.4% of legs that arrive early, the raw dwell (`leave - arrival`) rises with the minutes waited at a slope of 0.93, and its median is 30 minutes against 15 for other legs: raw dwell therefore includes the wait. Under the chosen definition the medians are 13 and 15 and the slope on the wait is -0.07. Service time is never zero or negative (minimum 2, median 15, mean 19.0, maximum 428 minutes).

**Lateness.** A log-service model without a lateness term leaves a step in its residual at window close: -0.062 for arrivals 1 to 5 minutes before close and +0.166 for arrivals 1 to 5 minutes after. Lateness is therefore determined by the arrival time against window close, and late deliveries take longer to handle. The base rate is 19.6% (Fresh 20.4%, Style 5.5%, Tech 2.5%).

**Arrivals at the closing minute.** 279 legs arrive exactly at the closing minute. Their mean residual, +0.031, lies between the two behaviours because clock times are rounded to the minute. The Booklet defines lateness as arrival after the window has closed, so the strict rule is used. The choice affects about 0.3% of labels (late rate 19.58% strict, 19.88% otherwise).

**Late arrivals and deferred orders.** Late arrivals are kept in the service time label, because the Booklet states that a late arrival is still delivered. Orders dispatched on a later date are kept; the leg date is the dispatch date and the days between order and dispatch are a feature. Evidence: final notebook, section 3.

## 3. Data cleaning

| Checked | Found | Action |
|---|---|---|
| Missing values | Seven trip columns blank on the 413 never-run orders; `mall_window` blank for the 108 outlets outside malls; `festival` blank on non-festival dates; test files complete | No imputation; each blank carries meaning |
| Duplicate rows and keys | None | None |
| Agreement between tables | Outlet, planned arrival and delivery window agree in 100% of joined rows across the order row, the leg and `outlets.csv` | One window per order |
| Mall access windows | For all 12 mall outlets, `mall_window` equals the delivery window (`window_open_time` to `window_close_time`) | No separate mall rule: the delivery window used for the labels is the mall's access window |
| Clock times | 02:00 to 23:33; no leg leaves before it arrives | No midnight handling needed |
| Gaps in id sequences | 20 leg ids and 16 route ids are absent; their dates match the 20 ambient never-run orders | None; recorded as a pattern, not explained by the files |
| Coverage of the test period | `road_conditions.csv` has a row for all 5,014 test legs; no outlet, vehicle, district or brand is new in the test files | None |
| Orders on non-operating days | None | Closed days lose their orders in the demand schedule |
| Service time outliers | 99th percentile 80 minutes (Fresh 54, Style 168, Tech 195); 235 legs above 120 minutes, 89% of them Style or Tech | Kept: long unloads of large orders, not recording errors. Capping training labels at the 99th percentile per brand was tested and raised the validation MAE in both folds (3.60 to 3.61 and 3.79 to 3.84 minutes; final notebook, section 3.5) |

## 4. Feature engineering

**Task 1.** All features are known before the vehicle leaves; the four actual time columns of the training legs are never model inputs (final notebook, section 6.2). Two feature tables are built, one for each pipeline (`src/features_b.py`, `src/features_a.py`); the exact lists are `CAT` and `NUM` in `src/task1_b.py` and `src/features_a.py`.

| Family | Features |
|---|---|
| Order | Units, weight, volume and their logs; temperature class; days deferred |
| Outlet and window | Outlet, dock type, parking constraint, window open, close and length, service allowance |
| Vehicle | Vehicle, type, capacities and load fraction |
| Route structure | Stop position, number of stops, cumulative planned travel, allowance, distance and units before the stop; planned slack to window open and close |
| Traffic and roads | Speed index at the planned hour, the date's disruption index, expected travel = planned x 100/speed x 100/disruption, and its cumulative excess over plan |
| Calendar | Weekday, monsoon, payday, holiday, festival ramp, and `pay12` (the first and second calendar day after a payday) |
| Route simulator outputs | Simulated P(late), mean and 90th-percentile arrival, margin to window close, simulated service time |

**Task 2A.** All inputs come from `calendar.csv` and are known for the forecast weeks: outlet effect, trend, weekday, payday and the two following days, monsoon, an annual cycle for Fresh, indicators for the recurring Style peak weeks, and one ramp per festival.

**Task 2B.** Trip time follows the Booklet's formula, whose time budgets already allow for the return journey. Feasibility of each order on each available Peliyagoda vehicle (temperature, access, depot, capacity, time budget) is computed before optimisation.

## 5. Rationale

- **Label definitions.** Service time excludes the wait before the window opens, because the Booklet states that an early vehicle waits and raw dwell rises almost one-for-one with the wait. Lateness uses the strict rule, because handling slows from the first minute after close and the Booklet defines lateness as arrival after close.
- **Mechanism-based features.** Planned travel equals distance / free-flow speed, so the plan ignores congestion and disruption. Actual travel follows planned x 100/speed x 100/disruption (fitted exponents -0.995 and -1.003), and a delay carries along the route. These relations drive the features and the route simulator (final notebook, section 5); without the simulator, LightGBM scores lateness log loss 0.1607 and 0.1369 against 0.1512 and 0.1283 (section 8.5).
- **Payday after-effect.** Service is slower on the first and second day after a payday (residual +0.062 and +0.064, 0.000 on the third), hence `pay12` (experiments notebook, sections 1.1 and 2.2).
- **Demand as schedule x volume.** A schedule built from the calendar reproduces all 55,600 + 37,055 + 2,890 Fresh and Style orders in the history. Volume per order varies with the calendar: about +14% for Fresh on payday and the next two days, +92% at the New Year peak against +24% for Thai Pongal, hence one ramp per festival. The chilled order size drifts more than the other segments, so the Fresh chilled regression weights each order by recency (weights halve every year back from the end of the history). On the 25-origin backtest this lowers chilled WAPE from 2.17% to 2.12% (better at 24 of 25 origins) and total WAPE from 3.06% to 3.05% (23 of 25). The pooled backtest WAPE is 3.05%, against 6.99% to 8.56% for four methods fitted on weekly totals or history (final notebook, section 9.1).
- **Unserved orders.** 1,911 of the 1,956 orders not dispatched on their order date are Peliyagoda chilled orders, with unserved chilled orders on all 110 operating Tuesdays. Refrigerated capacity at Peliyagoda is the recurring constraint, the same one that binds in Task 2B (final notebook, section 4.5).
- **Road conditions and scaling.** The disruption index is used, and a fallback model without it is provided (`road_conditions_note.md`). Tree models need no scaling; classes are not reweighted, because calibrated probabilities are required.
- **Changes examined and not adopted.** `python -m src.final_checks` re-runs eight candidate changes (`models/validation_final_checks.csv`; experiments notebook, section 6). A change is adopted only if it improves both validation folds on both measures (Task 1), or lowers the pooled WAPE and is better at 18 or more of the 25 origins (Task 2A).
  - *Task 1, measured on the simulator-LightGBM pipeline (B):* 1,000 instead of 150 simulator paths for the training features and a learning rate of 0.05 lower both measures in both folds, by at most 0.0003 in log loss and 0.008 minutes, far below the fold sampling uncertainty (about +/-0.013 and +/-0.13 minutes); they are treated as no measurable difference and the submitted settings are kept. Three other LightGBM settings improve one measure or fold and worsen another. Separate service time models for Style and Tech are worse in both folds. Platt recalibration of the final blend has a slope of 0.999 and does not lower the log loss; isotonic recalibration raises it.
  - *Task 2A:* recency weights on every segment lower the total WAPE from 3.05% to 3.04% but are better at only 13 of 25 origins; a Gamma regression, outlet-specific trends and a second annual harmonic raise the total WAPE.
  - *Simulator assumption:* both simulators draw the start delay from one pooled distribution, although the mean delay is 14.1 minutes at a festival ramp of 0.6 or more against 7.1 below it. The ramp is zero throughout the test period; a refit with the festival routes removed from the pool changed the validation log loss by at most 0.0002 (experiments notebook, sections 1.2 and 9.3).
- **Robustness checks.** `python -m src.robustness_checks` tests the validation claims without changing any model (`models/validation_robustness.csv`; experiments notebook, section 9). A window used for no model decision (2025-08-18 to 2025-09-27) gives log loss 0.117, ROC-AUC 0.979 and service MAE 3.28 minutes. Between 300 and 1,000 simulator paths and three seeds the fold log loss varies by up to 0.001, as much as the gap between the blend and the simpler pipeline. Simulator features generated out of sample change the log loss by at most 0.0002. The simulated 90th-percentile arrival covers 90% of actual arrivals; the 80% demand band covers 76% of later weeks. Without the Style peak week indicators, chosen with the full history, the backtest WAPE is 3.28% instead of 3.05%.
