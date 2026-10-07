# Architecture

Two diagrams: (1) the models and the preprocessing pipeline, (2) the proposed deployment. The PNG files are rendered from the content described on this page.

## 1. Models and preprocessing pipeline

![Models and preprocessing pipeline](architecture_1.png)

**Task 1: service time and P(late)**

| Stage | What happens | Code |
|---|---|---|
| Join | Each dispatched order is matched to exactly one route leg on `(route_id, seq)`. | `src/data.py` |
| Labels | `service_min = leave_outlet_time − max(arrival_time, window_open_time)`; `late = arrival_time > window_close_time`. | `src/data.py` |
| Features | Two feature frames built from planned times only. Frame B holds mechanism terms (expected travel from speed and disruption, cumulative waits, per-festival ramps). Frame A holds route structure, slack, load and traffic. Both carry the payday flag and `pay12`, the flag for the two calendar days after a payday. | `src/features_b.py`, `src/features_a.py` |
| Pipeline B | Monte-Carlo route simulator, then LightGBM: service = mean of an L1 and an L2 model with simulator features; late = mean of the simulator probability, a direct classifier and a classifier with simulator features. | `src/simulator.py`, `src/task1_b.py` |
| Pipeline A | Stage-1 LightGBM on log service, a route simulator, then LightGBM + XGBoost + CatBoost ensembles for service and for late. | `src/task1_a.py` |
| Blend | late = 0.4·A + 0.6·B, service = 0.3·A + 0.7·B. | `src/config.py`, `train.py` |
| Fallback | Pipeline B trained without `road_conditions`, for days on which the disruption index is not known in advance. | `train.py` |

**Task 2A: weekly depot × brand demand**

| Stage | What happens | Code |
|---|---|---|
| History | Every order once, in the ISO week of its `order_date`: `deliveries_train` + `task1_test_inputs` + the never-run orders of the test period, recovered from gaps in the `delivery_id` sequence. | `src/task2a_demand.py` (`build_history`) |
| Calendar features | One ramp per festival, payday day and the two days after, annual cycle, trend, monsoon. All come from `calendar.csv`, so they are known for the forecast weeks. | `calendar_features` |
| Order schedule | Deterministic, from `calendar.is_operating`: Fresh ambient every operating day, Fresh chilled and Style on fixed weekdays per outlet, Tech at an outlet × weekday rate. | `DemandModel.schedule` |
| Volume per order | One log-linear regression per segment (Fresh ambient, Fresh chilled, Style, Tech), with Duan's smearing factor to return to m³. | `DemandModel.fit` |
| Forecast | Sum over scheduled orders of expected count × expected volume. Chilled volume is the Fresh chilled segment. | `DemandModel.weekly`, `predict_rows` |
| Benchmark | The earlier model, kept only so `validate.py` can score both on the same hold-outs. It produces no submission. | `src/task2a_benchmark.py` |

**Task 2B: peak-day allocation** (no trained model)

| Stage | What happens | Code |
|---|---|---|
| Feasibility | Per order and vehicle: refrigeration, van-only access, home depot, capacity, trip time. | `src/task2b.py` |
| Optimiser | Lexicographic CP-SAT, solved separately for chilled orders on reefers and ambient orders on the ambient fleet. The number of orders served is proven maximal; the last two goals (trips, vehicles) are the best plan found (`docs/task2b_appendix.md`, section A). Goals in order: serve every order deferred yesterday and every van-only chilled order; most orders; urgency (ambient only); most m³; fewest trips; fewest vehicles. At most 5 Fresh stops per trip. An ambient vehicle runs at most one Fresh trip; reefers may run two. | `src/task2b.py` |
| Trip numbering | Set in code after the solve: a vehicle's Fresh trip is trip 1 and its Style/Tech trip is trip 2; a reefer's two Fresh trips are numbered in the order with the fewest late stops. | `src/task2b.py` (`order_trips`) |
| Timeline and repair | An indicative clock that counts the drive back to the depot before a second trip. A stop on an ambient vehicle, or on any first trip, that would arrive after its window closes is forbidden on that vehicle and the sub-problem is solved again. Late stops on a reefer's second trip are not repaired (that would defer chilled orders); instead a final stage enumerates every reefer plan tied on all earlier goals (20 plans) and keeps the one with the fewest late stops, then late minutes: 3 remain. | `src/task2b.py` (`indicative_timeline`, `timeline_best`, `solve`) |
| Checker | All 7 booklet rules, re-derived from the raw files. This is the team's own checker. The organisers' `check_allocation.py` was also run on the submitted plan: `FEASIBILITY: PASSED - every rule satisfied.` | `src/task2b_checker.py` |

**Saved files** (`models/`)

| File | Content |
|---|---|
| `task1_A.joblib`, `task1_B.joblib` | The fitted Task 1 pipelines |
| `task1_B_no_road_conditions.joblib` | The Task 1 fallback |
| `task1_blend.json` | Blend weights |
| `task2a_demand.joblib` | The Task 2A model: regression coefficients and schedule tables only, no raw data |
| `task2b_trips.csv`, `task2b_timeline.csv`, `task2b_solution_info.json`, `task2b_bounds.json` | The 2B trip table, stop-by-stop indicative timeline, solve record and supporting bounds (`python -m src.task2b_analysis`) |
| `validation_*.csv`, `*_log.txt` | Validation outputs and run logs. `validation_task1_before_pay12.csv` and `validation_task1_rows_before_pay12.csv` are the same Task 1 validation without the `pay12` feature. |

## 2. Proposed deployment

![Proposed deployment](architecture_2.png)

The three parts run as batch jobs from one container built from `requirements.txt`. Nothing calls an external API and no pre-trained model is used.

| Job | When | Input | Output |
|---|---|---|---|
| Task 1 predictions | Every night, after dispatch planning | Tomorrow's planned routes, plus the road-condition feed if one exists | P(late) and service minutes per stop for the planner: flag risky stops, re-sequence or depart earlier |
| Task 1 model choice | Same job | Is the disruption index known for the date? | Yes: the blend. No: the fallback without `road_conditions` (`inference.predict_task1(..., use_fallback=True)`) |
| Task 2A forecast | Every Monday | Order history and the calendar of the next 10 weeks | Total and chilled m³ per depot × brand × week, for vehicle, driver and refrigerated capacity planning |
| Task 2B allocation | On a peak or short-fleet day | Closed orders and fleet status | Trip sheet and a deferral list with reasons, after the rule checker passes, for dispatcher review |
| Monitoring | Weekly | Predictions against actuals | Late log-loss, service MAE and demand WAPE; retrain Task 1 monthly or when the error drifts |

Inference entry points are in `src/inference.py`: `load_models()`, `predict_task1(orders, legs)`, `predict_task2a(rows)`. Measured run times on the build machine are in the README.
