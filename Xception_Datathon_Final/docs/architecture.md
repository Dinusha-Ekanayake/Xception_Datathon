# Architecture

Three parts, one per task. Each has a diagram of the model, the preprocessing that feeds it, and how it would be used. Document and image names are given from this `docs/` folder; code and notebook paths are given from the top of the submission folder.

## 1. Task 1: service time and lateness (Hybrid Monte Carlo and LightGBM ensemble)

![Task 1 architecture](architecture_diagrams/task1_architecture.png)

Two models look at the same planned delivery in different ways and their answers are blended. A route simulator replays every route 500 times and carries delays from stop to stop; a LightGBM model learns the same two targets directly from 47 features that are known before the truck leaves.

- Model, preprocessing, labels, split and blend: `task1_model_architecture.md`
- Deployment: `deployment.md`
- Walkthrough of the notebook part in plain words: `task1_notebook_walkthrough.md`

## 2. Task 2A: weekly demand (bottom-up order regression)

Plain view and technical view of the same model:

![Task 2A, plain view](architecture_diagrams/task2a_highlevel_architecture.png)

![Task 2A, technical view](architecture_diagrams/task2a_technical_flow_diagram.png)

| Stage | What happens | Code |
|---|---|---|
| History | Every order once, in the ISO week of its order date: both order files plus the never-run orders of the test period, recovered from gaps in the order numbers | `task2a_demand.build_history`, `task2a_candidates.clean_history` |
| Calendar features | Trend, weekday, payday and the two days after it, monsoon, time of year, one ramp per festival; all from `calendar.csv`, which is known for the whole horizon | `task2a_demand.calendar_features` |
| Order schedule | Fresh ambient on every operating day; Fresh chilled on each outlet's fixed weekdays; Style on each outlet's weekday; Tech as an order rate per outlet and weekday | `task2a_demand.DemandModel.fit`, `.schedule` |
| Order size | One linear regression on the log of order volume per segment (Fresh ambient, Fresh chilled, Style, Tech); recent chilled orders weighted more (half-life half a year) | `task2a_demand.DemandModel.fit` |
| Forecast | Expected orders x expected size, summed per depot, brand and ISO week; chilled volume is the Fresh chilled part | `task2a_demand.predict_rows` |
| Model selection | Eleven approaches compared on the same weeks, with tests of the differences | `notebooks/Xception_Task2A_ModelSelection.ipynb` |

**Deployment.** A weekly batch job: add the new orders to the history, refit the model (a few seconds), forecast the next 10 weeks from the calendar. The saved file holds coefficients and schedule tables only. Monitor the weekly error against the 3% measured in the backtest; refit when an outlet changes its ordering days.

## 3. Task 2B: busy day plan (exact optimisation, no trained model)

Plain view and technical view of the same method:

![Task 2B, plain view](architecture_diagrams/task2b_highlevel_architecture.png)

![Task 2B, technical view](architecture_diagrams/task2b_technical_flow_diagram.png)

| Stage | What happens | Code |
|---|---|---|
| Feasibility | Which vehicle may carry which order: refrigeration, van-only access, home depot, capacity, trip time | `src/task2b.py` |
| Optimiser | CP-SAT model with the seven rules as hard constraints; goals solved in order: orders postponed yesterday and van-only chilled orders, most orders, urgency, most volume, fewest trips, fewest vehicles | `src/task2b.py` |
| Timeline check | The plan on a clock from 03:30 with the drive back counted; a stop that would be late and can be fixed is blocked and the plan solved again | `src/task2b.py` |
| Rule checks | The seven rules re-derived from the raw files; the organisers' checker also passes | `src/task2b_checker.py` |

**Deployment.** Run on a peak or short-fleet day after orders close: the dispatcher receives the trip sheet and the list of postponed orders with reasons (`task2b_trip_sheet.md`, `task2b_policy.md`).

## 4. Proposed deployment, all three tasks

All three run as batch jobs on a normal CPU from the packages in `requirements.txt`. No external service is called and no pre-trained model is used.

| Job | When | Input | Output and who uses it |
|---|---|---|---|
| Task 1 scoring | Each afternoon when the routes of the next day are planned; again in the morning when the road feed arrives | The planned orders and route legs | A service time and a probability of lateness per stop. The dispatcher reviews the risky stops and edits the plan before trucks leave |
| Task 1 fallback | The same job, when the road-condition feed is not yet available | The same, without road conditions | The fallback model saved in the same file |
| Task 2A forecast | Weekly | The order history and the calendar of the next 10 weeks | Total and chilled volume per depot, brand and week. Used to plan vehicles, drivers and refrigerated capacity |
| Task 2B allocation | On a peak or short-fleet day, after orders close | The orders of the day and the fleet status | A trip sheet and the list of postponed orders with reasons, after the rule checker passes |
| Monitoring | Weekly | Recorded actual times and new orders | Task 1 error against the holdout figures; Task 2A error against the 3% of the backtest. A model is retrained when its error drifts |

## 5. Diagram files

The diagrams shown above are these image files, with their paths from the `docs/` folder:

| Diagram | File |
|---|---|
| Task 1, high-level activity diagram | `architecture_diagrams/task1_architecture.png` |
| Task 2A, plain view | `architecture_diagrams/task2a_highlevel_architecture.png` |
| Task 2A, technical view | `architecture_diagrams/task2a_technical_flow_diagram.png` |
| Task 2B, plain view | `architecture_diagrams/task2b_highlevel_architecture.png` |
| Task 2B, technical view | `architecture_diagrams/task2b_technical_flow_diagram.png` |
| Task 1, comparison of the models (shown in `task1_model_architecture.md`) | `Task1_model_comparison_table.png` |

The deployment of the Task 1 model, in brief and in detail, is in `deployment.md`.
