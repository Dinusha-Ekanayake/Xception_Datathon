# Team Xception — Data preprocessing and label construction

## 1. Sources and joins
* Orders (`deliveries_train`, `task1_test_inputs`) join route legs (`route_legs_train`, `route_legs_test`) on `route_id + seq_in_route ↔ route_id + seq`. This is one-to-one for all 91,894 dispatched training orders and all 5,014 test orders.
* Reference joins: `outlets` (dock type, access), `service_allowance` (brand × dock), `calendar` (on the **route date**, which is the dispatch date, not the order date), `road_conditions` (district × date), `traffic_speed` (district × hour × monsoon), `district_travel` (road class, free-flow).

## 2. Data quality
An automated audit covered keys, referential integrity, master-data copies, timestamp physics, calendar logic and the booklet's operating rules. It found 0 failures, so no cleaning was needed; effort went into signal. The data is **synthetic** (booklet page 7), and we confirmed it statistically:
* delivery IDs are contiguous and sorted;
* order schedules are exact;
* planned travel is a formula;
* leg distances have ±10% noise in every district;
* there are no rule violations.

## 3. Label construction (Task 1)
* `service_min = leave_outlet_time − max(arrival_time, window_open_time)`. Early vehicles wait for the window to open (booklet p.15). Evidence: early arrivals show a naive dwell of 30 min but a corrected 13 min, the same as on-time arrivals (15 min).
* `late = 1 if arrival_time > window_close_time`. Arriving exactly at close is on time.
* Training late rate 19.58%. Service time is right-skewed (median 15, mean 19.0 min).

## 4. Features
* **Calendar:**
  * `d_from_pay` → `pay0` (payday) and `pay12` (next two days). Service time rises +30% on payday but only +9% on the following days.
  * Per-festival build-up ramps (festival strengths differ up to ~3×).
  * Linear trend and annual Fourier terms.
* **Physics:** planned travel × 100/speed × 100/disruption (log-exponents 0.995 and 1.009, both ≈ 1). Travel noise is pooled by road class.
* **Twin outputs:** P(late), mean and median simulated service, simulated arrival margin and spread. For training rows these are computed out-of-fold (4 time blocks).
* **Planned-only features:** slack, window times, stop position, allowance, order size, distance, disruption, monsoon, weekday, deferred flag, and categorical outlet, district, road class, brand, dock, access and vehicle.

## 5. Leakage controls
Actual times (`actual_*`, `arrival_time`, `leave_outlet_time`) are used only to build labels and to estimate the twin's noise distributions. They never enter a feature. Stacking uses out-of-fold twin features.

## 6. Task 2A preparation
* Every order counts once (attempted, deferred, not run), assigned to the ISO week (calendar.csv) of its **order date**.
* **Hidden orders:** `task1_test_inputs` omits never-dispatched orders. The 24 gaps in the delivery-ID sequence identify them exactly (all Peliyagoda Colombo chilled). They were added with model-imputed volumes.
* Chilled volume is 0 for Style and Tech by definition.

## 7. Validation design
* **Task 1:** fold A = train ≤ 2025-02-15, validate 2025-02-16 → 2025-03-28 (same season as the test); fold B = train ≤ 2026-01-03, validate 2026-01-05 → 2026-02-14.
  * Final model, fold A: AUC 0.978, log loss 0.155, Brier 0.050, service MAE 3.58 / RMSE 5.39.
  * Fold B: AUC 0.978, log loss 0.125, service MAE 3.77.
* **Task 2A:** three 10-week back-tests with ≥1 year of history. Mean WAPE is 9.5% for our model vs 13.2% for the best baseline.
