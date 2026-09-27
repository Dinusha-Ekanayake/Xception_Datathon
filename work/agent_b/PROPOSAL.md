# Agent B proposal: mechanism first, ML only where it measurably helps

All numbers below come from scripts in `work/agent_b/`. Draft submissions: `submission_task1.csv`, `submission_task2a.csv`, `submission_task2b.csv`. All three match the template ids and row order, and 2B passes `check_2b.py`.

---

## 1. Label construction (Task 1), with evidence (`explore1-3.py`, `explore6.py`)

**Join.** `deliveries.(route_id, seq_in_route)` matches `legs.(route_id, seq)` 1:1.
- All 91,894 dispatched orders match exactly one leg. The 413 `not_run` orders have no route.
- The joined rows agree on `outlet_id == to_outlet`, `dispatch_date == date`, planned arrival and vehicle in 100% of rows.
- Order-row windows equal `outlets.csv` windows in 100% of rows. For `mall_dock` outlets the window *is* the mall window. So the choice of window does not matter.

**Timing sanity.**
- Next leg `actual_depart_time` equals `leave_outlet_time` in 100% of rows (a service start/stop chain with no hidden gaps).
- `arrival = actual_depart + actual_travel` holds within ±1 min (rounding).
- No midnight wrap: all times fall between 02:00 and 23:33. There are no missing or negative values.
- Routes have contiguous seq starting at 0, in both train and test.

**Service time label:** `svc = leave_outlet − max(arrival, window_open)`.
- The alternative `leave − arrival` contains the wait. Regressing it on the wait for the 4.4% of early arrivals gives slope **0.95**. Its early-arrival median is 30 min vs 15 for on-time arrivals.
- With the max() definition the early and on-time distributions line up: correlation with the wait is −0.11 (vs 0.81), minimum 2 min, never ≤0.
- Label stats: median 16, mean 19.9, max 428 min.

**Late label:** `late = arrival_time > window_close` (strict).
- Evidence for strict `>`: service residuals show a sharp step at exactly the close time. Arrivals in (−5, 0] min have mean log-residual −0.048; arrivals in (0, 5] have +0.168. On-time vs late differ by about +25% service.
- So the generator itself treats `>` close as late, and late arrivals are handled more slowly (the booklet's "staff moved to other duties" story).
- Base rate 19.6%: Fresh 20.4%, Style 5.5%, Tech 2.5%. By parking type: normal/rear_dock 22%, van_only 8%, mall 11%.

---

## 2. What the generator does (quantified)

**Planned schedule**
- `planned_travel = distance / free_flow_kmh × 60`, exact in 100% of legs.
- The next leg's `planned_depart = planned_arrival + service_allowance(brand, dock)`, exact.
- **The planner ignores early-arrival waits and all congestion.** Real schedules therefore slip systematically, and that slip is the main driver of lateness.

**Departure delay**
- First leg: `actual_depart − planned_depart` is roughly gamma, mean 7.7, sd 6.0, range 0–63 min.
- It does not depend on brand, depot, dow, monsoon or vehicle.
- It is also independent of whether the same vehicle's previous route overran. Routes are simulated independently.

**Travel time**
- `actual = planned × 100/speed_index[district, hour(actual_depart), monsoon] × 100/disruption[district, date] × dow_factor × LogNormal`.
- Log-regression coefficients: −0.996 on log speed and −1.004 on log disruption.
- The actual-depart hour fits best: residual sd 0.187, vs 0.229 using the planned hour and 0.204 using interpolation.
- dow factor: Saturday +10%, Tue–Thu −4 to −5%.
- The noise depends on the district: hill districts (Badulla, Nuwara Eliya) sd ≈ 0.345; urban/highway ≈ 0.13.
- `road_conditions` is complete: 12 districts × every day from 2024-01-01 to 2026-06-28. That covers the test period.

**Service time (log-linear, R² 0.78, residual sd 0.265)**

`log svc ≈ outlet effect + 0.42·log units (+ small vol/weight) + dow + 0.13·monsoon + 0.25·payday + festival-specific ramp + 0.25·late + chilled + van`

| Finding | Evidence |
|---|---|
| Outlet effects are strong and stable | sd 0.24; 2024 vs 2025 estimates correlate r = 0.987 |
| Festival ramp effect depends on the festival | Christmas far larger than Thai Pongal |
| Mild upward drift | about +0.03/yr |
| Vehicle-id effect adds nothing once outlet is in | vehicles are nested in outlets |
| Residuals share a small route-level component | var ≈ 0.0026 |

The test window (2026-02-16 to 03-28) has **no festival ramp**, 3 paydays, and monsoon from March 1. Test mean `slack_close` and stops per route match train.

---

## 3. Task 1 models: time-based validation (`task1.py`, `task1_final.py`)

**Validation folds.** Models are trained strictly before each window.
- **F1**: the 6 weeks before test (2026-01-03 to 02-14).
- **F2**: seasonal analog of the test window (2025-02-17 to 03-29).

**Candidates.**
- **Simulator (MC).** For each route, draw 300–1000 paths:
  - departure delay from its empirical distribution;
  - travel = mechanism × district-specific empirical residuals, with speed looked up at the simulated depart hour;
  - arrival → wait until window open → service = OLS mean(features, late indicator from *this path*) + route effect + empirical residual → next departure.
  - Outputs: P(late), plus the median/mean of simulated service time.
- **Direct GBM.** LightGBM on plan and calendar features (slack to close/open, seq, cumulative allowance/units/waits, expected-travel excess, outlet, etc.).
- **Hybrid.** GBM with the simulator outputs added as features.

**Service time** (MAE / RMSE, min)

| Model | F1 | F2 |
|---|---|---|
| allowance | 7.05 / 11.65 | 6.47 / 9.65 |
| allowance × brand-dock median ratio | 6.90 / 11.44 | 6.40 / 9.78 |
| outlet median | 5.23 / 8.97 | 4.55 / 7.01 |
| sim (OLS) median | 3.74 / 6.11 | 3.63 / 5.47 |
| sim (OLS) mean | 3.76 / 6.04 | 3.62 / 5.38 |
| GBM log-L2 | 3.74 / 6.04 | 3.62 / 5.68 |
| GBM L1 | 3.81 / 6.52 | 3.66 / 5.74 |
| GBM L2 | 3.76 / 5.89 | 3.61 / 5.49 |
| hybrid GBM-L1 + sim | 3.70 / 6.00 | 3.61 / 5.46 |
| hybrid GBM-L2 + sim | 3.71 / 5.80 | 3.59 / 5.39 |
| **FINAL = mean(hybrid L1, hybrid L2)** | **3.69 / 5.78** | **3.58 / 5.37** |

The noise floor is about 0.8 × 0.265 × typical svc ≈ 3.5 min MAE, so everything below ~3.7 is near irreducible.

**Lateness** (log-loss / Brier / AUC)

| Model | F1 (late rate 13.1%) | F2 (late rate 21.5%) |
|---|---|---|
| base rate | 0.405 / 0.119 / 0.50 | 0.523 / 0.170 / 0.50 |
| outlet rate | 0.304 / 0.093 / 0.864 | 0.393 / 0.126 / 0.833 |
| **pure MC simulation (no classifier)** | 0.1279 / 0.0398 / 0.9767 | 0.1517 / 0.0489 / 0.9784 |
| direct GBM | 0.1336 / 0.0414 / 0.9746 | 0.1599 / 0.0506 / 0.9769 |
| hybrid GBM + sim | 0.1292 / 0.0400 / 0.9764 | 0.1540 / 0.0494 / 0.9780 |
| sim + Platt calibration | 0.1280 | 0.1521 (the sim is already calibrated) |
| **FINAL = avg(sim, direct, hybrid)** | **0.1268** / 0.0395 / 0.9773 | **0.1517** / 0.0486 / 0.9787 |

**Lessons that matter for the other agent.**
- A faithful simulator **beats a tuned direct GBM on both folds**: log-loss −0.006 on F1 and −0.008 on F2. The ensemble only adds about 0.001.
- Getting the travel noise right per district was worth 0.011–0.019 of log-loss. Before that fix the sim scored 0.139 / 0.171.
- Adding a linear `trend` feature to the GBMs **hurt** them. Service MAE went 3.74 → 4.07 on F1 because trees can't extrapolate a trend. Keep trend only in the parametric parts.
- Test predictions: mean P(late) is 0.220, against 0.203 in the last 12 months of train. That fits the test being mostly monsoon, where monsoon speeds are slower.

---

## 4. Task 2A (`task2a.py`, `task2a_final.py`)

**Series construction.**
- Built from `deliveries_train` plus `task1_test_inputs`, with no duplicate ids.
- Every order is counted once by `order_date`, including deferred and not_run orders.
- Week = calendar `iso_year/iso_week`. Chilled = volume where `temp_requirement == chilled`; this only occurs for Fresh.
- There are no orders on non-operating days. History ends Saturday 2026-03-28 and ISO week 13 is complete, so there is no partial week.
- The forecast covers weeks 14–23 of 2026. They include the New Year ramp and holiday (wk 15–16, two closed days), Vesak (wk 18) and Poson (wk 22).

**Demand drivers (daily Tweedie/Poisson GLM).**
- Festival-specific ramp effects: New Year +0.64 log for Fresh, Christmas +0.47, Poson/Thai Pongal ≈ +0.17.
- Payday +12%; the day after a closure +8%; trend about +5%/yr for Fresh.
- Style never orders on Tuesdays, and Style/Tech follow outlet weekday schedules. **Which weekday a holiday removes therefore matters**, so I forecast daily and sum to weeks.

**Rolling-origin backtest** (9 origins from 2024-09 to 2026-01, 10-week horizon; WAPE):

| Model | WAPE total | WAPE chilled | Analog origin 2025-03-31 (total/chilled) | Bias |
|---|---|---|---|---|
| seasonal naive (same ISO week last year) | 0.230 | 0.222 | 0.129 / 0.128 | −20% |
| recent 8 weeks by dow × operating days | 0.084 | 0.074 | 0.111 / 0.123 | −1% |
| ETS (damped) on per-operating-day weekly series | 0.078 | 0.075 | 0.097 / 0.107 | −1% |
| LightGBM on calendar features | 0.066 | 0.060 | 0.072 / 0.082 | −5% |
| GLM calendar, no trend | 0.064 | 0.056 | 0.061 / 0.064 | −5% |
| **GLM calendar + trend (FINAL)** | **0.051** | **0.051** | **0.045 / 0.052** | −1% |
| GLM + trend with recency weighting | 0.051 | 0.052 | 0.045 / 0.053 | −1% |

Final model: one Tweedie(1.5) log-link GLM per brand (and one for Fresh chilled). Terms: depot × dow, festival-specific ramps, payday, monsoon, after-closure day, linear trend. It is fit on all history and summed to weeks. The forecast shape matches 2025 actuals for the same weeks; New Year fell on Monday both years.

**Known small bias.** `task1_test_inputs` contains only dispatched orders, so not_run orders for Feb–Mar 2026 (about 0.45% of orders) are missing. The effect is negligible, and I did not adjust for it.

---

## 5. Task 2B (`task2b_v2.py`, `task2b_final.py`, checker `check_2b.py`)

**Demand vs capacity (Peliyagoda, available vehicles only)**

| Resource | Demand | Capacity | Verdict |
|---|---|---|---|
| Reefer volume (chilled, 26 orders) | 181.6 m³, 32.8 t | 3 reefer trucks + 1 reefer van: 86.2 m³ per wave, **172.4 m³ with 2 trips each and no time limit** | **binding** |
| Reefer time | far districts (Puttalam 173, Matara 137, Kurunegala 127 min outbound) | 270 Fresh min per vehicle | about 1 far trip per reefer |
| **Exact MILP bound** | | at most **143.77 m³ / 21 of 26** chilled orders servable | ≥ 37.9 m³ and ≥ 5 chilled orders **unavoidably** deferred |
| Van-only chilled (OUT001–003) | 1,095.7 kg | the only reefer van carries 1,040 kg | needs **2 van trips** |
| Ambient Fresh + Style/Tech | 207 m³ | 22 ambient trucks + 2 vans | slack |
| S1-078 (Style, 40.66 m³) | | largest vehicle in the *entire* fleet is 38.0 m³ | **unavoidable**; orders can't be split |

**Policy.** A lexicographic MILP, solved exactly with CBC. A stage is accepted only if it is proven optimal and integral; otherwise the previous stage's solution is kept.

1. **Fairness first.** Serve every at-risk order (`deferred_yesterday = 1` or `days_since_last_served ≥ 3`; 10 orders). All 10 are served.
2. **Access-exclusive.** Serve van-only chilled outlets, because only one vehicle in the fleet can ever reach them. All 3 are served using 2 short van trips.
3. **Maximise chilled volume served** (perishable value and spoilage risk). Result: 130.99 m³.
4. Maximise the number of orders served.
5. Minimise total trip minutes.

The ambient subproblem is solved separately: serve as many orders as possible (58 of 58 servable), then minimise minutes. Ambient Fresh trips are capped at 5 stops so that an indicative 03:30-start timeline meets every stop's window close. Without the cap, 3 stops were 6–38 min late even though the plan was rule-feasible.

**Result: 76 served, 9 deferred; 318.6 of 409.9 m³ delivered.**
- The plan uses 27 trips.
- The feasibility checker, written independently of the solver, confirms all 7 rules.
- Deferred:
  - S1-078: unavoidable.
  - 8 chilled Fresh orders (50.6 m³, 1,380 units): S1-007, 016 (Colombo), 056 (Galle), 064, 067 (Matara), 071, 073, 075 (Kurunegala). Every one has `deferred_yesterday = 0` and was served 1–2 days ago.
  - Every affected outlet still receives its ambient order today.

**Cost of choices vs the unavoidable minimum**

| Plan | Chilled m³ served | Chilled orders served | At-risk deferred |
|---|---|---|---|
| Volume-max (no fairness) | 143.77 | 19 | 1 (S1-083, Puttalam, 5 days unserved) |
| Fairness then volume | 132.84 | 17 | 0 (all 3 van-only chilled outlets cut) |
| **Chosen: fairness, then van access, then volume** | **130.99** | **18** | **0** |

- The fairness rule costs about 10.9 m³ of chilled.
- The van-access rule costs only 1.85 m³ more and serves one extra order.
- Tomorrow, the 8 deferred chilled orders become `deferred_yesterday = 1` and move to the top priority tier.

**Recommendation.** Releasing a single workshop reefer, e.g. VEH004 at 33.4 m³, would remove essentially all of the chilled shortfall. That is worth expediting before the festival.

**Process lesson.** My first all-in-one MILP hit its time limit in the last stage. CBC then returned an **infeasible** incumbent: 38.65 m³ on a 33.4 m³ truck, and a 305-minute Fresh budget. The independent checker caught it. So: always run the checker; never trust a timed-out solve.

---

## 6. Risks

- **Task 1 metric unknown.** I blend L1 and L2 hybrids, so the service estimate sits between the median and the mean.
- **Road-condition data.** The simulator uses `road_conditions` for the test dates. The data is supplied, but it is "future" information; in real use the disruption values would need to be forecasts.
- **Test-period shift.** The test is 67% monsoon vs 47% in train. Both the monsoon speed tables and the service effect are learned, and F2 (a monsoon-onset analog) validates this.
- **Festival effects** in 2A rest on 2 prior occurrences of each festival (New Year: 2024 and 2025).
- **2B timing.** Trip clock times are indicative only. The booklet's rules count no return legs, so a second-trip start time is a convention.

## 7. Please challenge

1. Do you agree service should be measured from `max(arrival, window_open)` and that `late` uses strict `>`? I cite the service step at close as evidence.
2. Can your direct GBM beat the pure simulator (log-loss 0.128 / 0.152) *without* using simulator features? If so, which features capture route-level delay propagation?
3. Did any trend or time-index feature leak into your tree models (see the 3.74 → 4.07 degradation)?
4. For 2A: daily GLM vs your weekly approach at the 2025-03-31 analog origin. How do you handle holidays that remove specific weekdays?
5. For 2B: would you trade the fairness tier (−10.9 m³ chilled) for volume? And would you let the only reefer van leave van-only outlets unserved?
