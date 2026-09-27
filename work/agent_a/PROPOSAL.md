# Agent A proposal — Datathon (accuracy-first ML + exact optimisation)

All code in `work/agent_a/`: `common.py`, `t1_features.py`, `t1_sim.py`, `t1_models.py` (validation), `t1_final.py`,
`t2a.py`, `t2b.py` (MILP + independent checker), `t2b_cpsat.py`, `t2b_final.py`, `t2b_fair.py`.
Submissions: `submission_task1.csv`, `submission_task2a.csv`, `submission_task2b.csv` (+ alternative `submission_task2b_maxcount79.csv`).

---
## 1. Data facts & label construction (Task 1)

**Joins.** deliveries (route_id, seq_in_route) ↔ legs (route_id, seq) is exactly 1:1 for all 91,894 dispatched training orders
(0 unmatched either side, 0 duplicate keys); outlet, vehicle, date and planned_arrival_time agree 100%. The 413 `not_run` rows have no
route and are excluded from Task 1 (kept for 2A). `deferred` rows (1,543) are dispatched later: dispatch_date ≠ order_date in 100% of
them, and the leg's `date` = dispatch_date. Test: 5,014/5,014 orders match exactly one leg (90 are `deferred`).

**Which window?** Order-row window == outlets.csv window for 100% of rows, and every `mall_window` equals the outlet window
(e.g. OUT015 09:00-11:00). So there is only one window; the mall question is moot.

**Clock times.** All actual times lie in 02:00–23:33; no midnight wrap, no missing values, no negative durations.
`next_leg.actual_depart == leave_outlet_time` for 100% of consecutive legs, so a stop's dwell is fully captured by (arrival, leave).

**Service label = leave_outlet_time − max(arrival_time, window_open_time).** Evidence:
- 4.4% of arrivals are before window open. Raw dwell (leave − arrival) for them has median 28–32 min (Fresh) vs 15 for on-window arrivals: a waiting component.
- Fit a service model on non-early rows, predict early rows: residual using `max(arrival, open)` = mean −1.4 / median −2.5 (≈ same as non-early, whose median residual is −1.4); using `arrival` = mean **+18.8**. The wait rule removes the bias completely.
- Resulting label: min 2, median 15, p99 Fresh 54, max 428 (Tech). Right-skewed tail (≈2% > 3× median) left in (it's real, the scorer will see it).
- Planned structure: `next.planned_depart − planned_arrival` equals `service_allowance.csv` exactly (std 0) for every brand×dock; plan ignores windows and waits. Actual service is 0.9–1.6× allowance depending on brand/dock, outlet-specific.

**Late label = arrival_time > window_close_time (strict).** Base rate 19.6% (Fresh 20.4%, Style 5.5%, Tech 2.5%; Style mall_dock 12.7%).
Only 0.3% arrive exactly at close, so > vs ≥ barely matters. Only 0.7% are planned-late; lateness is driven by execution delay.
Late stops have longer service (Fresh median 19 vs 14) — the generator adds a penalty when staff "moved to other duties".

**How actual delay is generated (verified, used for the simulator):**
- route start delay (seq 0 actual − planned depart): mean 7.7 min, i.i.d. across depot/dow/brand/monsoon;
- `actual_travel ≈ planned_travel × 100/speed_index(district, hour of ACTUAL depart, monsoon) × 100/disruption_index(district, date)`; OLS slope 1.018, R² 0.76 (vs 0.58 when the planned-depart hour is used); multiplicative residual median 1.00 (hill districts ~1.06);
- arrival_k = leave_{k−1} + travel; service starts at max(arrival, open). Delay therefore compounds along the route.
- `road_conditions.csv` covers 2024-01-01..2026-06-28, i.e. the whole test window — it's a published, date-specific table, so we use it as a known-in-advance feature (risk flagged below).

## 2. Task 1 features (planned-only; no earlier-stop actuals)
Order (units, kg, m³, m³/unit, temp, deferred flag); outlet (id, dock, parking, window open/close/length, allowance); vehicle (id, type, temp, caps,
load fraction of route); route structure (seq, n_stops, seq_frac, is_last, route start, cumulative planned travel/allowance/distance, elapsed planned time,
slack to close / from open); traffic (speed_index at planned depart & arrival hour, disruption_index, expected travel multiplier, cumulative expected extra travel);
calendar (dow, month, monsoon, payday, festival_ramp, holiday).
**Monte-Carlo route simulator features** (`t1_sim.py`, 200 draws/route): stage-1 LGBM predicts log-service with and without lateness; the simulator propagates
start delay, travel noise (empirical per-district pool) and service noise along each route with the wait rule, feeding simulated lateness back into service.
Outputs: P(late), mean/sd/q10 of arrival slack, P(early), E[wait], E[service]. For training rows stage-1 predictions are 4-fold out-of-fold by route.

## 3. Task 1 validation (time-based)
Test = 2026-02-16..03-28 (Feb non-monsoon, Mar monsoon). Fold A = seasonal mirror (train < 2025-02-17, eval 2025-02-17..03-29, n=4,986);
Fold B = most recent (train < 2026-01-01, eval 2026-01-01..02-14, n=5,461).

**Service (MAE / RMSE, minutes)**
| model | Fold A | Fold B |
|---|---|---|
| allowance lookup | 6.47 / 9.65 | 7.09 / 11.67 |
| outlet median | 4.55 / 7.01 | 5.28 / 8.98 |
| outlet mean | 4.68 / 6.91 | 5.51 / 8.87 |
| simulator E[service] only | 3.61 / 5.55 | 3.78 / 6.02 |
| LGBM L2 | 3.62 / 5.50 | 3.80 / 6.03 |
| LGBM L1 | 3.65 / 5.69 | 3.88 / 6.56 |
| LGBM Huber | 3.61 / 5.55 | 3.83 / 6.36 |
| LGBM log-target | 3.62 / 5.65 | 3.86 / 6.35 |
| XGB L2 | 3.63 / 5.50 | 3.77 / 5.96 |
| CatBoost RMSE | 3.63 / 5.58 | 3.79 / 6.03 |
| **Ensemble LGB+XGB+Cat (L2) — chosen** | **3.60 / 5.48** | **3.76 / 5.93** |
| same models + sim features (ens) | 3.62 / 5.51 | 3.78 / 5.95 |
Ensemble cuts MAE 21–29% vs outlet median and ~45% vs allowance. Sim features don't help service (the outlet effect dominates; lateness penalty is small in expectation).

**Late (log loss / Brier / AUC)**
| model | Fold A (rate 21.5%) | Fold B (rate 13.3%) |
|---|---|---|
| base rate | 0.523 / 0.170 / 0.50 | 0.408 / 0.120 / 0.50 |
| outlet rate | 0.391 / 0.126 / 0.835 | 0.305 / 0.094 / 0.862 |
| logistic on planned slack | 0.354 / 0.106 / 0.866 | 0.284 / 0.083 / 0.881 |
| simulator P(late) raw | 0.159 / 0.050 / 0.977 | 0.132 / 0.041 / 0.977 |
| LGBM / XGB / Cat (no sim) | 0.165 / 0.160 / 0.161 | 0.138 / 0.139 / 0.139 |
| ensemble (no sim) | 0.160 / 0.051 / 0.977 | 0.137 / 0.043 / 0.974 |
| LGBM / XGB / Cat + sim | 0.158 / 0.155 / 0.156 | 0.135 / 0.134 / 0.134 |
| ensemble + sim | 0.154 / 0.049 / 0.978 | 0.133 / 0.042 / 0.975 |
| **0.5·sim + 0.5·ens+sim — chosen** | **0.1535 / 0.0485** | **0.1309 / 0.0408** |
Calibration (Fold B, ens+sim): predicted vs observed per bin 0.003/0.004, 0.07/0.10, 0.15/0.18, 0.24/0.23, 0.39/0.40, 0.60/0.63, 0.80/0.82, 0.98/0.96 —
well calibrated, no post-hoc calibrator needed. Winner = mechanistic simulator + GBM correction: the simulator encodes the physics
(compounding delays, waits, traffic by hour), the GBM corrects its biases; each alone is worse.

Test predictions: mean pred_service 18.4 min (train label mean 19.0); mean pred_late 0.218 (train 0.196; test is half monsoon, fold-A mirror rate 0.215).

## 4. Task 2A
Weekly series built exactly per booklet: deliveries_train + task1_test_inputs (97,321 unique orders; all statuses incl. deferred/not_run), week = order_date's
calendar iso_year/iso_week, chilled = volume of chilled orders (Fresh only). History ends 2026-03-28 (Sat) → week 2026-13 is **complete** (6 operating days; Sunday never operates).
Forecast weeks 2026-14..23 include New Year (wk16: only 4 operating days; wk15 full pre-festival ramp), Vesak (wk18, 1 lost day), Poson (wk22 ramp).

Key structure found: order **counts** per depot×brand×weekday are essentially fixed schedules (Fresh 125–139/day; Style 4/0/4/11/5/1 by dow; Tech random ~2–3/day);
orders never fall on non-operating days (they are lost, not shifted); **volume per order** moves with festival_ramp (+~45% at peak), payday (+11%), holiday, dow and a
+~6%/yr trend; Style has a recurring week-10 spike (not in horizon); chilled share of Fresh is flat at 0.366 (independent of festival ramp).

**Chosen model `daily_ols`**: per-brand weighted log-linear regression of volume-per-order on ramp, ramp², payday, payday-lag, post-holiday, holiday, monsoon, dow, depot, trend;
future daily volume = expected order count (26-week mean per depot×brand×dow, 0 on non-operating days) × predicted vpo; summed to ISO weeks. Chilled = total × depot chilled share (last 26 weeks).

Rolling-origin backtest: 12 origins over the last ~1 year, 10-week horizon, 60 series-weeks each; plus the exact seasonal mirror (origin 2025-wk14, which contains New Year & Vesak).
| method | total WAPE (all origins) | total MAE | chilled WAPE | mirror total WAPE | mirror chilled WAPE |
|---|---|---|---|---|---|
| seasonal naive (same week LY) | 9.4% | 27.7 | 8.7% | 12.9% | 14.4% |
| recent 8-wk mean | 8.5% | 24.9 | 7.7% | 15.0% | 16.3% |
| recent mean × operating days | 8.1% | 23.9 | 7.3% | 11.4% | 13.9% |
| weekly OLS on calendar aggregates | 5.7% | 16.7 | 5.4% | 10.0% | 9.7% |
| weekly LGBM (ratio to level) | 7.4% | 21.8 | 7.4% | 11.6% | 11.8% |
| daily LGBM (detrended) | 5.3% | 15.6 | 5.2% | 7.0% | 8.3% |
| daily blend OLS+LGBM | 5.1% | 14.9 | 5.1% | 6.8% | 8.1% |
| **daily OLS — chosen** | **4.9%** | **14.4** | **5.0%** | **6.8%** | **7.9%** |
Per brand (daily OLS): Fresh WAPE 3.5%, Style 8.5%, Tech ~29% (Tech is small, Poisson-like order counts — irreducible noise; MAPE on Tech is the weak spot).
GBMs lose here because ~110 weeks of data can't teach them festival effects better than an explicit multiplicative calendar model.

## 5. Task 2B
**Demand vs capacity (S1, Peliyagoda, 85 orders, 30 available vehicles).** 26 chilled orders (181.6 m³, 32.8 t) across 7 districts, but only 4 reefers
available (VEH003, 006, 007 trucks + VEH036 van; VEH001/002/004/005/035 in workshop). Serving each chilled district in one trip needs
228+143+173+134+210+177+188 = **1,253 reefer-minutes > 1,080 available** (4×270), and Colombo/Gampaha chilled volume exceeds any single reefer.
**Binding constraint = reefer time (Fresh 270-min budget) × distance**, not weight (solution uses 22.9 t of 34 t reefer weight) and not ambient trucks (22 ambient trucks for 59 ambient orders — slack).
S1-078 (Style Kurunegala, 40.66 m³) exceeds the largest vehicle (38 m³) → **unavoidable** deferral.

**Optimiser.** Exact MIP: x[order,vehicle,trip], y[vehicle,trip,brand×district]; rules 1–7 as linear constraints (trip time linearised as
outbound − inter + Σ(inter + allowance) per family budget). CBC stalled on vehicle symmetry (PuLP even mislabels time-limited runs as "Optimal"), so I solve it with OR-Tools CP-SAT
plus symmetry breaking and a **decomposition proof**: chilled orders can only ride reefers (rule 2) and ambient orders all fit on the ambient fleet, so
max-served ≤ max_chilled_on_reefers (21, OPTIMAL) + servable ambient (58, OPTIMAL) = **79**, and 79 is attained ⇒ proven maximum.

**Policy (lexicographic):** L0 no outlet deferred two days running (every deferred_yesterday=1 order is served) → L1 max orders → L2 urgency
(40·deferred_yesterday + 10·(days_since−1) + 15 chilled / 8 other Fresh) → L3 max volume → L4 fewest trips.
Result: **77 served / 8 deferred**, 23 trips, all 10 deferred_yesterday orders served. Independent checker (`t2b.check`, re-derives all 7 rules from raw files): **0 violations**.
- Unavoidable (1): S1-078 (oversize).
- Forced by reefer time (5 of the 7 chilled deferrals exist in *any* max-count plan: max chilled = 21 of 26).
- **Chosen (2): the price of L0.** Serving S1-083 (Puttalam chilled, deferred yesterday, 5 days unserved) takes a reefer for 188 min alone; forcing it drops max chilled from 21 to 19.
  Deferred chilled: S1-003 (Colombo), S1-058 (Galle, 16.5 m³), S1-064/067 (Matara), S1-071/073/075 (Kurunegala) — all but one were served yesterday (days_since=1).
- Alternatives measured: pure max-count (79 served, but S1-083 deferred a 2nd day — kept as `submission_task2b_maxcount79.csv`); volume-first → 19 chilled; urgency-first → 19 chilled.

## 6. Risks / open questions
1. Using `road_conditions.csv` (disruption on the actual future date) as a feature: it's supplied for test dates and documented as date-specific, but in reality it's partly an ex-post signal. If judges consider it leakage, drop `disruption_index` (expect some loss in late log loss — not measured yet).
2. Simulator uses the ACTUAL-depart hour for traffic (simulated, not observed) — no leakage, but it depends on the stage-1 model; errors compound on long routes.
3. Task 1 scoring metric unknown (MAE vs RMSE; log loss vs AUC). I optimised L2/log loss; for MAE a median model would be ~0.03 better at best.
4. 2A Tech forecasts are noisy (WAPE ~29%); Poson week-22 forecast (+30%) relies on ramp effect extrapolated from 5 previous festivals.
5. 2B ignores delivery windows (not among the 7 rules); a 270-min Fresh trip starting 03:30 ends ~08:00, so late-in-trip stops may miss 07:30 windows.
6. The L0 fairness rule costs 2 chilled orders — a judgment call.

## 7. Please challenge
- Is the simulator overkill vs a well-featured GBM? (Measured: sim+GBM blend beats GBM-with-no-sim by 0.006–0.007 log loss on both folds.)
- Is excluding disruption_index safer? Is the strict `>` late definition right?
- Should service outliers (>3× median) be winsorised for training?
- 2A: is a regression on volume-per-order × scheduled counts too structural? Any better festival treatment (e.g. lost-day demand shifting)?
- 2B: L0 fairness vs pure max-count; the urgency weights; whether reefers should also carry ambient Fresh for the same district to free ambient trucks (not needed here — ambient is slack).
