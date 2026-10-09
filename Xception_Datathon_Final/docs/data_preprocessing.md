# Data preprocessing

How the raw files become the tables the models are trained on, per task, and the reason for each choice (data preparation, cleaning, label construction, feature engineering, rationale). The cells that do this are in `Xception_FinalNotebook.ipynb` (part 1, sections 2 to 4, and part 2, sections 2.2 to 2.4).

## Task 1: service time and lateness

**Files used.** `deliveries_train.csv`, `route_legs_train.csv`, `outlets.csv`, `calendar.csv`, `traffic_speed.csv`, `road_conditions.csv`, `service_allowance.csv`. Vehicle capacity and the files of the other tasks are left out: they do not change when a truck arrives or how long it unloads.

**Cleaning.**
- The 413 orders that were never dispatched are removed: they have no route and no times, so there is nothing to learn from them. Deferred orders are kept, because they were delivered on a later day.
- No duplicate orders and no times that cross midnight were found.

**Label construction.** Neither target exists in the data. Every order is matched to its route leg on route and stop sequence (a one-to-one match), and the labels are built from the actual times of the leg:

- `service_min = leave_outlet_time − max(arrival_time, window_open_time)`. The booklet states that a vehicle that arrives early waits until the window opens. Waiting is not unloading, so the clock starts at the later of arrival and window opening.
- `late = 1 if arrival_time > window_close_time`, the booklet's definition: arrival after the window closes.

**Feature engineering.** 47 features, all known before the truck leaves: the route plan (stop position, slack before the window closes, travel planned so far), the outlet and order size, traffic and road disruption, calendar effects. Identifiers such as `outlet_id` are treated as categories. Day of year is not used, because festival dates move each year.

**Rationale for the features.** Each group answers a finding of the exploration (final notebook, part 1, section 4):

| Finding in the data | What we did because of it |
|---|---|
| Each drive starts exactly when the previous unloading ends, so delay is carried from stop to stop (late rate 8% at the first stop, almost 80% at the eighth) | Features of the route plan (stop position, slack, travel and unloading planned before the stop), and a simulator that replays the whole route |
| Trucks that arrive after the window closes unload about 5 minutes longer | Lateness and service time are modelled together |
| Congestion doubles the planned travel time and badly disrupted roads triple it | Traffic speed and road disruption per district, with an expected travel time |
| Unloading is slower on payday and before festivals | Calendar features: days since and until payday, festival build-up, holidays |
| Outlets with the same dock type unload at very different speeds (8 to 29 minutes) | The outlet itself is a categorical feature |
| Festivals fall on different dates each year | Day of year is left out, so the model cannot memorise last year's dates |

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

**Rationale.**

| Finding in the data | What we did because of it |
|---|---|
| Fresh outlets order ambient goods every operating day, chilled goods on four fixed weekdays, Style outlets on one weekday | When an order comes is taken from a schedule learned from the history, not predicted |
| A week with a closed day carries less volume | The forecast is built from single days; closed days get no orders |
| One order is about 27% (Fresh) and 38% (Style) larger on a full festival ramp, and festivals move between years | One ramp feature per festival instead of week-of-year effects |
| Fresh orders are about 13% larger on payday and the two days after | Payday and after-payday features |
| Effects are proportional (percent), and the residuals on the log scale are level and close to normal | Order size is modelled on the log scale, with a smearing factor to return to cubic metres |
| Chilled order size drifts over time | Recent chilled orders get more weight (half-life half a year) |
| The booklet counts never-run orders as demand, and the test file does not contain them | They are recovered from gaps in the order numbers |

**Evaluation split.** Rolling forecast starts through 2025, 10 weeks each, with the model fitted only on orders before each start. A split by time is used because the task is a forecast: a random split would let the model see the future.

## Task 2B: busy day plan

**Files used.** `task2b_peak_day_scenarios.csv`, `task2b_peak_day_fleet.csv`, `vehicles.csv`, `district_travel.csv`, `service_allowance.csv`.

**Preparation and rationale.** No label and no trained model: the seven rules are exact, so the data is prepared for an optimiser. Only vehicles with status available are used. Each order gets its handling allowance from brand and dock type. Trip time follows the booklet: outbound travel once, travel between stops times the number of orders minus one, plus the handling allowances; the return journey is not added.
