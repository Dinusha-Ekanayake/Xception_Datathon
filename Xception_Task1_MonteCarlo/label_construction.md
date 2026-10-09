# Task 1: How We Built the Training Labels

Neither target is given in the data. Both are built from the route records using the column definitions in the booklet. Every check below was run on `deliveries_train.csv` (92,307 orders) and `route_legs_train.csv` (91,894 legs).

## Final definitions

| Target | Label | Formula |
|---|---|---|
| `pred_service_min` | `service_min` | `leave_outlet_time − max(arrival_time, window_open_time)` |
| `pred_late_prob` | `late` | `1 if arrival_time > window_close_time else 0` |

---

## Step 1: Link each order to its route leg

**Booklet:**
- Each dispatched order "is delivered as its own stop where its `route_id` and `seq_in_route` match exactly one route leg".
- Actual times exist "only in these route records".

**Join:** `deliveries.(route_id, seq_in_route)` = `route_legs.(route_id, seq)`.

| Check | Result |
|---|---|
| Orders with a route that found their leg | 91,894 of 91,894 |
| Legs with no order | 0 |
| Duplicate `(route_id, seq)` keys in the legs file | 0 |
| Leg's `to_outlet` = order's `outlet_id` | 100% |
| Leg's `date` = order's `dispatch_date` | 100% |
| `planned_arrival_time` identical in both files | 100% |

The join is exactly one-to-one, and the redundant columns agree.

## Step 2: Decide which orders get a label

| `dispatch_status` | Orders | Route and dispatch date? | Labelled? |
|---|---|---|---|
| `attempted` (ran on its order date) | 90,351 | Yes | Yes |
| `deferred` (ran later, fleet short) | 1,543 | Yes, dispatched 1–5 days later (1 day for 1,033) | Yes |
| `not_run` (never dispatched) | 413 | No (blank) | **No:** nothing was delivered, so there is no arrival or handling to measure |

**Labelled: 91,894 orders.**
- **Deferred orders are kept,** because they were really delivered. Their labels describe the day they actually ran: the leg date equals `dispatch_date` in 100% of cases.
- **The test set fits this:** all 5,014 test orders have a route (4,924 attempted, 90 deferred). That matches the booklet's "all were dispatched".

## Step 3: Use the right delivery window

- The window on each order matches `outlets.csv` for 100% of orders.
- For mall outlets, `mall_window` equals the delivery window for 100% of mall orders, so no separate mall rule is needed.

## Step 4: Service time

### Booklet rules
- Service time is "how long the delivery will take to handle at the outlet".
- "A vehicle that arrives early **waits until the window opens**."
- `leave_outlet_time` is "time the vehicle left after **completing** the delivery".

### Reasoning
- The time a truck spends at an outlet (`leave − arrival`, the *dwell*) contains two different things:
  1. **waiting** for the window to open, when the truck is early;
  2. **handling**: the unloading itself.
- The waiting depends on the plan, not on the outlet's handling. So handling starts at the later of the two moments: when the truck arrives, or when the window opens.

```
service_min = leave_outlet_time − max(arrival_time, window_open_time)
```

### Evidence that this split is right
4,023 orders (4.4%) arrived before the window opened:

| Check on early arrivals | Result | What it shows |
|---|---|---|
| Typical wait before the window opened | 14 min | Early arrivals really wait |
| Dwell time: median | 30 min | Dwell is inflated by the wait |
| Service time (our label): median | 13 min | Same level as on-time arrivals (15 min) |
| Correlation of **dwell** with the wait | **0.81** | Dwell is mostly waiting |
| Correlation of **our service label** with the wait | **−0.11** | The wait has been cleanly removed |
| Vehicles that left before the window opened | **0** | Nobody unloads before the window opens, confirming the rule |

If we had used dwell instead, about 4% of labels would include idle waiting, and the model would learn that early arrivals are slow to unload, which is false.

### Sanity checks
| Check | Result |
|---|---|
| Negative or zero service times | 0 (minimum 2 min) |
| Times crossing midnight | 0 (arrivals 02:30–21:55, departures 03:06–23:33) |
| Arrival before departure from the previous point | 0 |
| Longest service time | 428 min. Kept: a real, rare event, not a data error. |

## Step 5: Late flag

### Booklet rules
- "the probability it runs late, meaning it **arrives after the outlet's delivery window has closed**"
- "Lateness refers to **arrival** after the window closes."
- "A late arrival is still delivered", so late orders have normal records and stay in training.

### Definition
```
late = 1 if arrival_time > window_close_time else 0
```

### Choices and the alternatives we rejected

| Choice | Our rule | Alternative | Why we rejected it |
|---|---|---|---|
| Which clock to use | **Arrival** | Leave time > close (25.3% late) | The booklet defines lateness by arrival, not by when unloading ends |
| What to compare against | **Window close** | Arrival later than planned (94.3% "late") | That measures plan slippage, not lateness at the outlet |
| Arrival exactly at closing time (279 orders) | **On time** (strict `>`) | Counted as late | The booklet says "after the window has closed". At closing time it has not closed yet. |
| Plans already scheduled after closing (619 orders) | **Labelled by what actually happened** | Forced to late | The label must describe the outcome, not the plan |

### Result
- **Late rate: 19.58%** (17,991 orders).
- **By brand:** Fresh 20.4%, Style 5.5%, Tech 2.5%.
- **By status:** attempted 19.6%, deferred 20.7%.

## Step 6: No information from the future in the features

- **Actual times** (`actual_depart_time`, `actual_travel_duration_min`, `arrival_time`, `leave_outlet_time`) are used **only to build the labels** and to train the simulator's components. They are never inputs at prediction time; the test files don't contain them.
- **Prediction-time inputs are planned or known-in-advance values only:** planned departure, travel and arrival; the window; order size; the calendar; the traffic table; and road conditions (a fallback model without road conditions is also provided).
- **`delivery_id` and `route_id` are not features.** They are new for every order and route.

## Where this is in the code
- **Label construction:** `mc_task1.build_frame()`.
- **Notebook:** section 3 ("Build the labels") of `parallel_model/Task1_Parallel_Model.ipynb` recomputes both labels from the raw columns and asserts they match.
