# Data preprocessing

This document describes, for each task, the five things the Challenge Booklet asks for: data preparation, data cleaning, label construction, feature engineering, and the rationale for each choice. Every step is a cell of `Xception_FinalNotebook.ipynb`; the section numbers are given so that each statement can be checked against its output.

| Task | Where in the final notebook |
|---|---|
| Task 1: service time and lateness | Part 1, sections 2 to 4 (data, cleaning, labels, features) and 5.19 (split) |
| Task 2A: weekly demand | Part 2, sections 2.2 to 2.5 |
| Task 2B: busy day plan | Part 3, section 3.1 |

---

## Task 1: service time and lateness

### 1. Data preparation

| File | Rows | Used for |
|---|---|---|
| `deliveries_train.csv` | 92,307 | one row per order: outlet, size, delivery window, position on the route |
| `route_legs_train.csv` | 91,894 | planned times, and the actual departure, arrival and leave times |
| `task1_test_inputs.csv`, `route_legs_test.csv` | 5,014 each | the orders to predict, with planned times only |
| `outlets.csv` | 120 | dock type, parking constraint, mall window |
| `calendar.csv` | 910 | payday, festival build-up, holidays, weekends |
| `traffic_speed.csv` | 576 | typical congestion by district, hour and season |
| `road_conditions.csv` | 10,920 | road disruption by district and date |
| `service_allowance.csv` | 9 | the dispatcher's planned handling time per brand and dock type |

- **Joining.** Each dispatched order is joined to its route leg on `route_id` and the position on the route (`seq_in_route` = `seq`). The join is checked to be one-to-one: 91,894 of 91,894 orders matched, and the outlet, the date and the planned arrival agree in both files on every row.
- **Times.** Clock times (`HH:MM`) are converted to minutes after midnight so that they can be subtracted and compared.
- **Split.** By time, never at random: development data from 1 January 2024 to 2 January 2026 (86,721 deliveries) for training and every choice; the last six weeks, 3 January to 14 February 2026 (5,173 deliveries), as a holdout that no model trained on; the test period is 16 February to 28 March 2026.

### 2. Data cleaning

| Check | Result | Action |
|---|---|---|
| Dispatch status | 90,351 attempted, 1,543 deferred, 413 never run | The 413 never-run orders are removed. Deferred orders are kept |
| Missing values | Only in the 413 never-run orders (no route, vehicle or times) | Removed with those orders; nothing is imputed |
| Duplicate `delivery_id`, duplicate route legs | 0 | None needed |
| Trips that cross midnight | 0 | None needed |
| Arrival before departure | 0 | None needed |
| Mall outlets: mall window against delivery window | Equal for 100% | No extra time rule needed |
| Missing traffic, road condition or allowance rows after joining | 0 | None needed |

### 3. Label construction

Neither target is given in the data. Both are built from the actual times in the route legs.

| Label | Definition | Basis in the booklet |
|---|---|---|
| `service_min` | `leave_outlet_time − max(arrival_time, window_open_time)` | "A vehicle that arrives early waits until the window opens." Waiting is not handling, so the clock starts at the later of arrival and window opening |
| `late` | `1` if `arrival_time > window_close_time`, else `0` | "Lateness refers to arrival after the window closes." |

Checks that the definitions are right:

- Every service time is positive; none is zero or negative.
- 4,023 deliveries arrived before their window opened. Their median time at the outlet is 30 minutes, but their median service time under our definition is 13 minutes, the same as for trucks that arrive inside the window. The difference is the wait.
- No truck ever left before its window opened, which confirms that handling starts only when the window opens.
- Late rates: 20.4% for Fresh, 5.5% for Style, 2.5% for Tech.

### 4. Feature engineering

47 features, all known before the truck leaves the depot. 11 are categorical.

| Group | Features | Source |
|---|---|---|
| Route plan | Position on the route, slack between planned arrival and window close, planned wait for the window to open, travel and unloading planned before the stop, smallest slack earlier on the route | planned times of the route legs |
| Traffic and roads | Typical speed for the district and planned departure hour, road disruption index for the district and date, expected travel time from both | `traffic_speed.csv`, `road_conditions.csv` |
| Calendar | Payday, days since the last and until the next payday, festival build-up, holiday, weekend | `calendar.csv` |
| Outlet and order | Outlet, brand, district, depot, dock type, parking constraint, mall flag, planned handling allowance, order size, temperature requirement, vehicle type and temperature class | order and outlet files |

- **Encoding.** Identifiers such as `outlet_id` and `vehicle_id` are treated as categories, not numbers.
- **Final check.** No missing value, no unknown category, and no actual time or label among the features.

### 5. Rationale

| What we found in the data | What we did because of it |
|---|---|
| Never-run orders have no route and no times | Removed: there is no arrival or unloading to learn from |
| Deferred orders were delivered on a later day | Kept: they are real deliveries |
| Early trucks spend 30 minutes at the outlet but only 13 unloading | Service time starts at window opening, as the booklet describes |
| Each drive starts exactly when the previous unloading ends, so delay is carried from stop to stop (late rate 8% at the first stop, almost 80% at the eighth) | Route-plan features, and a simulator that replays the whole route |
| Trucks that arrive after the window closes unload about 5 minutes longer | Lateness and service time are modelled together |
| Congestion doubles the planned travel time; badly disrupted roads triple it | Traffic and road features, and an expected travel time |
| Unloading is slower on payday and before festivals | Calendar features |
| Outlets with the same dock type unload at very different speeds (8 to 29 minutes) | The outlet itself is a feature |
| Festivals fall on different dates each year | Day of year is left out, so the model cannot memorise last year's dates |
| The task is a prediction of the future | Split by time; actual times are used only for labels and for training the simulator's parts, never as features |

---

## Task 2A: weekly demand

### 1. Data preparation

| File | Used for |
|---|---|
| `deliveries_train.csv` (92,307 orders) and `task1_test_inputs.csv` (5,014 orders) | the order history: date, outlet, brand, depot, temperature class, volume |
| `calendar.csv` | ISO year and week, operating days, payday, festival ramp, monsoon |
| `outlets.csv` | brand and depot of each outlet |
| `task2a_test_inputs.csv` | the 60 rows to forecast |

- **Counting, as the booklet requires.** Every order counts once, including orders that were deferred or never dispatched. An order belongs to the ISO week (`iso_year`, `iso_week` of `calendar.csv`) of its order date. Only Fresh has chilled demand.
- **Result.** One history of 97,345 orders from 1 January 2024 to 28 March 2026, summed per depot, brand and ISO week into six weekly series.
- **Evaluation split.** By time: the model is fitted on orders before a forecast start and forecasts the next 10 weeks, at 15 starts used for choosing the model and at later starts used for confirming it.

### 2. Data cleaning

| Check | Result | Action |
|---|---|---|
| Duplicate `delivery_id` within and between the two files | 0 | None needed |
| Missing or non-positive order volume | 0 | None needed |
| Order date outside `calendar.csv` | 0 | None needed |
| Chilled orders outside Fresh | 0 | None needed |
| Deferred or never-run orders | 2,046 | Kept: the booklet counts them as demand |
| Never-run orders in the test period | The test file contains none | 24 are recovered from gaps in the consecutive order numbers, with their outlet, date and temperature class. Their volume is unknown, so they inform when orders are placed, not how large they are |

### 3. Label construction

The task gives no label column; the target is built from the orders.

| Target | Definition |
|---|---|
| Order size | `order_volume_m3` of one order, modelled on the log scale, separately for four segments: Fresh ambient, Fresh chilled, Style, Tech |
| Weekly total volume | the sum of the volumes of all orders of a depot and brand in an ISO week |
| Weekly chilled volume | the Fresh chilled part of that sum; 0 for Style and Tech |

### 4. Feature engineering

All features come from `calendar.csv`, which is published for the whole forecast horizon, or from the order history before the forecast start.

| Feature | Meaning |
|---|---|
| Outlet | each outlet's own level of order size |
| Trend | years since 1 January 2024 |
| Weekday | day of the week of the order |
| Payday, after payday | the payday, and the two days after it |
| Monsoon | monsoon flag of the date |
| Time of year | sine and cosine of the day of the year (Fresh) |
| Festival ramps | one build-up feature per festival |
| Style peak weeks | weeks in which Style volume was far above its yearly median in every complete year of the training data |
| Order schedule | which outlet orders on which weekday; for Tech, an order rate per outlet and weekday |

### 5. Rationale

| What we found in the data | What we did because of it |
|---|---|
| Fresh outlets order ambient goods every operating day and chilled goods on four fixed weekdays; Style outlets on one fixed weekday | When an order comes is taken from a schedule learned from the history, not predicted |
| A week with a closed day carries less volume | The forecast is built from single days; closed days get no orders |
| One order is about 27% (Fresh) and 38% (Style) larger on a full festival ramp, and festivals move between years | One ramp feature per festival instead of week-of-year effects |
| Fresh orders are about 13% larger on payday and the two days after | Payday features |
| Effects are proportional, and the residuals on the log scale are level and close to normal | Order size is modelled on the log scale, with a smearing factor to return to cubic metres |
| Chilled order size drifts over time | Recent chilled orders get more weight |
| The booklet counts never-run orders as demand | They are kept, and those missing from the test file are recovered |
| The task is a forecast | Split by time; no feature uses a volume of the forecast weeks |

---

## Task 2B: busy day plan

### 1. Data preparation

`task2b_peak_day_scenarios.csv` (85 orders), `task2b_peak_day_fleet.csv` (availability of the vehicles), `vehicles.csv`, `district_travel.csv`, `service_allowance.csv`. Each order gets its handling allowance from its brand and dock type. Trip time follows the booklet: outbound travel once, travel between stops times the number of orders minus one, plus the handling allowances; the return journey is not added.

### 2. Data cleaning

Only vehicles with status available are used (28 of 38). No order is changed or split.

### 3. Label construction

None. Task 2B has no label and no trained model.

### 4. Feature engineering

For each order and vehicle pair we work out whether the vehicle may carry the order at all: refrigeration, van-only access, home depot, capacity and trip time. For the priority order of the policy, each order carries whether it was postponed the day before and how many days it has gone unserved.

### 5. Rationale

The seven feasibility rules are exact, so the allocation is solved as an optimisation problem and not learned from data. The preparation therefore only turns the files into the quantities the rules use.
