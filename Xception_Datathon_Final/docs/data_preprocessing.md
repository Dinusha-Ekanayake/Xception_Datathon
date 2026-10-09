# Data preprocessing

How the raw files become the tables the models are trained on, per task. The cells that do this are in `Xception_FinalNotebook.ipynb` (part 1, sections 2 to 4, and part 2, sections 2.2 to 2.4).

## Task 1: service time and lateness

**Files used.** `deliveries_train.csv`, `route_legs_train.csv`, `outlets.csv`, `calendar.csv`, `traffic_speed.csv`, `road_conditions.csv`, `service_allowance.csv`. Vehicle capacity and the files of the other tasks are left out: they do not change when a truck arrives or how long it unloads.

**Cleaning.**
- The 413 orders that were never dispatched are removed: they have no route and no times, so there is nothing to learn from them. Deferred orders are kept, because they were delivered on a later day.
- No duplicate orders and no times that cross midnight were found.

**Label construction.** Neither target exists in the data. Every order is matched to its route leg on route and stop sequence (a one-to-one match), and the labels are built from the actual times of the leg:

- `service_min = leave_outlet_time − max(arrival_time, window_open_time)`. The booklet states that a vehicle that arrives early waits until the window opens. Waiting is not unloading, so the clock starts at the later of arrival and window opening.
- `late = 1 if arrival_time > window_close_time`, the booklet's definition: arrival after the window closes.

**Feature engineering.** 47 features, all known before the truck leaves: the route plan (stop position, slack before the window closes, travel planned so far), the outlet and order size, traffic and road disruption, calendar effects. Identifiers such as `outlet_id` are treated as categories. Day of year is not used, because festival dates move each year.

**Split.** By time: development data up to 2 January 2026 for training and all choices; the last six weeks (3 January to 14 February 2026) as a holdout that no model trained on.

**Leakage control.** Actual departure, travel, arrival and leave times are used only to build labels and to train the simulator's parts; no feature uses a time that is not known at planning.

## Task 2A: weekly demand

**Files used.** `deliveries_train.csv`, `task1_test_inputs.csv`, `calendar.csv`, `outlets.csv`.

**Cleaning and counting, following the booklet.**
- Every order counts once, including deferred and never-dispatched orders: they are demand.
- An order belongs to the ISO week (`iso_year`, `iso_week` of `calendar.csv`) of its order date.
- Only Fresh has chilled demand; this is checked.
- Checks: no duplicate order number, no missing or non-positive volume, no order date outside the calendar.
- The test file contains no never-run orders. Order numbers are consecutive, so a missing number inside the test period is an order that never ran; these are recovered with their outlet, date and temperature class. Their volume is unknown, so they inform the ordering pattern only.

**Target.** The volume of one order (m³), modelled on the log scale per segment. Weekly totals per depot and brand are obtained by summing expected orders.

**Feature engineering.** From `calendar.csv` only: trend, weekday, payday and the two days after it, monsoon, sine and cosine of the time of year, one ramp per festival, and indicator weeks for recurring Style peaks found in the training data.

**Evaluation split.** Rolling forecast starts through 2025, 10 weeks each, with the model fitted only on orders before each start.

## Task 2B: busy day plan

**Files used.** `task2b_peak_day_scenarios.csv`, `task2b_peak_day_fleet.csv`, `vehicles.csv`, `district_travel.csv`, `service_allowance.csv`.

**Preparation.** Only vehicles with status available are used. Each order gets its handling allowance from brand and dock type. Trip time follows the booklet: outbound travel once, travel between stops times the number of orders minus one, plus the handling allowances; the return journey is not added.
