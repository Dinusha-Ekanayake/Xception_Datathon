# Architecture

Three diagrams: (1) the models and the preprocessing pipeline, (2) the proposed deployment, (3) the route simulator. Diagrams 1 and 2 share one colour legend: violet for raw data, blue for preprocessing and checks, orange for models and the optimiser, green for saved files and outputs, yellow for people and roles. Diagram 3 uses the same violet, orange and green, with blue for quantities fitted from training legs and grey for validation results.

## 1. Models and preprocessing pipeline

![Models and preprocessing pipeline](architecture_1.png)

**Task 1: service time and P(late)**

| Stage | Description | Code |
|---|---|---|
| Join | Each dispatched order is matched to one route leg on `(route_id, seq)`. | `src/data.py` |
| Labels | Service = leave time minus the later of arrival and window open. Late = arrival after window close. | `src/data.py` |
| Features | Two feature tables built from planned times only: one with travel mechanism terms (B), one with route structure, slack, load and traffic (A). Both carry the payday terms. | `src/features_b.py`, `src/features_a.py` |
| Simulator-LightGBM pipeline (B) | Monte Carlo route simulator, then LightGBM. Service = mean of two LightGBM models with simulator features. Late = mean of the simulator probability and two LightGBM classifiers. | `src/simulator.py`, `src/task1_b.py` |
| Boosted-ensemble pipeline (A) | First stage LightGBM service model, a route simulator, then LightGBM, XGBoost and CatBoost models for service time and lateness. | `src/task1_a.py` |
| Final blend | Late = 0.4 × A + 0.6 × B; service = 0.3 × A + 0.7 × B. | `src/config.py`, `train.py` |
| Fallback | Simulator-LightGBM pipeline (B) trained without `road_conditions.csv`, for days on which the disruption index is unknown. Saved for deployment; not used for the submitted predictions. | `train.py` |

**Submitted predictions.** `submissions/submission_task1.csv` comes from the final blend of the two pipelines. The fallback and the Task 2A benchmark model are not used for any submitted file.

**Task 2A: weekly demand per depot and brand**

| Stage | Description | Code |
|---|---|---|
| History | Every order once, in the ISO week of its `order_date`: both order files plus the never-run orders of the test period, inferred from gaps in the `delivery_id` sequence. | `src/task2a_demand.py` |
| Calendar features | One ramp per festival, payday and the two following days, annual cycle, trend, monsoon; all from `calendar.csv`. | `src/task2a_demand.py` |
| Order schedule | Deterministic: Fresh ambient on every operating day, Fresh chilled and Style on fixed weekdays per outlet, Tech at an outlet × weekday rate. | `src/task2a_demand.py` |
| Volume per order | One log-linear regression per segment (Fresh ambient, Fresh chilled, Style, Tech); the Fresh chilled one is weighted by recency (half-life one year). | `src/task2a_demand.py` |
| Forecast | Sum over scheduled orders of expected count × expected volume; chilled volume is the Fresh chilled segment. | `src/task2a_demand.py` |
| Benchmark model | A simpler schedule-based model scored by `validate.py` on the same backtest origins; it produces no submission. | `src/task2a_benchmark.py` |

**Task 2B: peak day allocation** (no trained model)

| Stage | Description | Code |
|---|---|---|
| Feasibility | Per order and vehicle: refrigeration, van-only access, home depot, capacity, trip time. | `src/task2b.py` |
| Optimiser | Lexicographic CP-SAT model, solved for chilled orders on reefers and for ambient orders on the ambient fleet. Goals in order: serve every order deferred yesterday and every van-only chilled order; most orders; urgency (ambient fleet); most m³; fewest trips; fewest vehicles. The number of orders served is proven optimal; trips and vehicles are the best plan found. | `src/task2b.py` |
| Trip numbering and timeline | A vehicle's Fresh trip is trip 1. An indicative clock counts the drive back to the depot; a stop that would be late on a first trip or an ambient vehicle is forbidden on that vehicle and the plan is solved again. A final reefer stage enumerates the 20 reefer plans tied on every earlier goal and keeps the one with the fewest late stops (3). | `src/task2b.py` |
| Rule checker | The 7 feasibility rules of the Challenge Booklet, derived from the raw files. The organisers' `check_allocation.py` was also run on the submitted plan: `FEASIBILITY: PASSED - every rule satisfied.` | `src/task2b_checker.py` |

The saved files are described in `models/README.md`.

## 2. Proposed deployment

![Proposed deployment](architecture_2.png)

The three tasks run as batch jobs from one container built from `requirements.txt`. No external API is called and no pre-trained model is used.

| Job | Trigger | Input | Output and user |
|---|---|---|---|
| Task 1 scoring | Daily, after orders close at 16:00 | The next day's planned routes; the road condition feed on the morning of dispatch | P(late) and service minutes per stop. Dispatcher: late risk list. Loader: stop sequence and time at each dock. Driver: expected service time per stop. Store manager: expected arrival window. |
| Model choice | Same job | Availability of the disruption index for the date | Available: final blend. Not available: fallback model (`inference.predict_task1(..., use_fallback=True)`). |
| Task 2A forecast | Weekly | Order history and the calendar of the next 10 weeks | Total and chilled m³ per depot, brand and week. Dispatcher: vehicle, driver and refrigerated capacity plan. |
| Task 2B allocation | Peak or short-fleet day | Closed orders and fleet status | Trip sheet and deferral list with reasons, after the rule checker passes. Dispatcher: review and deferral record. Store manager: deferral notice. |
| Monitoring and retraining | Weekly | Recorded actual times of completed routes; new orders | Late log loss, service MAE and demand WAPE against actuals. Task 1 is retrained monthly or when the error drifts; Task 2A is refitted weekly. |

The simulator produces a mean and a 90th-percentile arrival time per stop; presenting them as an expected arrival window is part of the proposal, not of the submitted predictions. Inference entry points: `load_models()`, `predict_task1(orders, legs)`, `predict_task2a(rows)` in `src/inference.py`.

## 3. Route simulator

![Route simulator](architecture_3.png)

The simulator (`src/simulator.py`) is the core of the lateness model. Each planned route is run 1,000 times at prediction:

1. **Leave depot:** planned departure plus a start delay drawn from the delays observed in training.
2. **Travel:** planned travel × 100/speed index × 100/disruption index × weekday factor × noise drawn from the district's residuals.
3. **Arrive:** the vehicle waits if it arrives before the window opens.
4. **Serve:** service time from a log-linear outlet model; longer if the arrival is after window close.
5. **Depart:** when service ends, and the next stop begins from that time.

P(late) for a stop is the share of runs that arrive after its window closes. The simulator outputs also become features of the LightGBM models. On the two validation folds the simulator alone reaches a lateness AUC of 0.978 and 0.976 and a log loss of 0.1518 and 0.1302 (base rate 0.5229 and 0.4076); the final blend reaches 0.1512 and 0.1283 (`models/validation_task1.csv`). A LightGBM model without the simulator reaches 0.1607 and 0.1369 (`models/validation_task1_plain_gbm.csv`; final notebook, section 8.5).
