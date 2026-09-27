# Datathon — Presentation UI Plan

Goal: one small app, **Waypoint Planning Intelligence**, that we use to present the Datathon in the
3–5 minute demo video and that a judge can run locally. It maps directly onto the judging criteria:

| Judging criterion (weight) | Where the UI proves it |
|---|---|
| Data wrangling & label construction (20%) | Screen 2 "Label Lab" |
| Model & architecture (25%) | Screen 1 "Pipeline", Screen 3 "Model Card" |
| Performance (20%) | Screen 3 validation panels, Screen 4 forecast backtest |
| 2B feasibility & policy (15%) | Screen 5 "Peak-Day Board" |
| Creativity (10%) | Route risk timeline, what-if policy sliders, live feasibility checker |
| Demo video (10%) | The screens are ordered as the video storyboard (below) |

## Tech choice
- **Streamlit + Plotly** in `datathon/app/` (pure Python, reads the same saved model files and CSV
  outputs as the notebook, so there is no second implementation of the logic). Run it with `streamlit run datathon/app/Home.py`.
- It reads only local files. Nothing is uploaded anywhere (the data is confidential).
- Dispatcher-style visual language to stay consistent with the Designathon/Hackathon: a large-screen,
  dense layout, with traffic-light colour used **only** for risk (late probability) and capacity fill.

## Screens

### 1. Pipeline overview (landing)
- Architecture diagram: raw CSVs → joins → label construction → features → models (Task 1 service
  regressor, Task 1 lateness classifier, Task 2A forecaster) → submissions; plus 2B optimizer.
- Headline KPI tiles: Task 1 service MAE vs the allowance baseline, lateness log-loss/AUC vs the
  base rate, Task 2A backtest WAPE, and 2B orders served / volume served / deferrals.
- A "How we decided" panel: the two-agent debate log (proposal → critique → final decision table).

### 2. Label Lab (label construction, made visible)
- Pick any training leg. A **stop timeline** shows the planned arrival, the actual arrival, the window
  open/close band, the waiting segment (arrived early), the service segment, and the leave time.
  It demonstrates `service_min` and `late` exactly as defined.
- Distribution plots of the chosen label against the rejected alternatives (e.g. with and without
  window-wait removal), which is the evidence for the definition.
- Data-quality table: rows dropped/fixed and why (midnight wrap, joins, outliers).

### 3. Task 1: Delivery Risk Board
- Filters: date (test period), depot, district, brand, vehicle.
- **Route Gantt**: one row per route, with stops as blocks sized by predicted service minutes and
  coloured by `pred_late_prob`, overlaid on each outlet's delivery window. This is the dispatcher view
  of "which stop will be late before the truck leaves".
- Stop detail drawer: predicted service time, late probability, and the top feature contributions
  (LightGBM `pred_contrib`, which is built in rather than a pre-trained tool).
- **Simulator view** (our signature visual): for a selected route, show the Monte-Carlo fan of simulated
  arrival times at each stop against the window-close line. The shaded area past the line *is* the
  simulator's late probability. Show it next to the blended final probability (0.4·A + 0.6·B).
- **road_conditions toggle**: switch between the main model and the no-road-conditions fallback, so the
  judge sees the disclosed dependency and its cost (log-loss 0.151 → ~0.24).
- Model card tab: validation metrics vs baselines, calibration (reliability) curve, residuals by
  brand/dock type, and feature importance.

### 4. Task 2A: Capacity Forecast
- Per depot × brand, the weekly history plus the 10-week forecast with backtest-based intervals. The
  chilled portion is stacked for Fresh. Festival, payday and monsoon weeks are marked on the axis.
- **Decomposition panel**: forecast = scheduled order count × volume per order (with the festival ramp).
  This makes the model's structure visible and shows why New Year, Vesak and Poson weeks move.
- **Model comparison**: backtest WAPE for A v1, B GLM and the final recipe (4.94 / 4.64 / 4.15% total).
  This is the debate outcome in one chart.
- Optional translation to **refrigerated-truck-equivalents** (chilled m³ ÷ reefer capacity) to show
  why the forecast matters. This is labelled as illustrative because the task does not ask for it.
- Backtest panel: rolling-origin errors per horizon week and per series.

### 5. Task 2B: Peak-Day Board (S1, Peliyagoda)
- **Demand vs capacity** bars for each resource: reefer volume, van-only access, Fresh 270-min budget,
  and weight vs volume. The binding constraint is highlighted: the 4-reefer fleet, where per-trip
  capacity and the 270-min window bind together.
- **Relaxation table** (why the bottleneck is what it is): max chilled orders with all rules / capacity
  relaxed / time relaxed = 21 / 22 / 23 of 26, plus the upper-bound proof (79 max; we serve 77).
- **Vehicle × trip board**: one card per vehicle with trip 1 and trip 2, gauges for weight, volume and
  time budget, and the orders listed with district/brand chips.
- **Deferred list** with the reason code for each order and the priority score: 1 oversize (unavoidable),
  5 reefer shortfall (unavoidable), and 2 chosen to serve S1-083 (Puttalam, 5 days unserved).
- **Live feasibility checker**: all 7 rules shown as a green-tick checklist, computed by the same
  checker used for the submission.
- What-if: sliders for the priority weights (deferred_yesterday, days_since_last_served, chilled
  urgency) re-run the optimizer and show the change in served volume and deferrals. This is the
  policy trade-off made tangible.

## Demo video storyboard (3–5 min)
1. 0:00–0:30 Problem and the pipeline (Screen 1)
2. 0:30–1:20 Label construction (Screen 2), the key judging item
3. 1:20–2:20 Task 1 models and the risk board (Screen 3)
4. 2:20–3:10 Task 2A forecast (Screen 4)
5. 3:10–4:20 Task 2B allocation and policy (Screen 5)
6. 4:20–5:00 Challenges and what the agent debate changed

## Figma design (high fidelity)
**File:** [Waypoint GO · Datathon Intelligence](https://www.figma.com/design/aScHe6zDJNCWhCQkQmUvZ7) (personal team, so move it into the Tech-Triathlon folder if needed). The file has two sections.

### 1. Dispatcher · prediction features (top section, the product UI)
These are the Datathon predictions as a dispatcher (Priya, Peliyagoda) would use them, inside the existing Dispatcher app shell. It uses the same sidebar, and the new *Late risk* and *Unloading* items sit alongside the existing Orders, Plan, Live trips, Issues and Forecast. The screens use no model jargon: each one says what will happen and what to do.

| # | Screen | Prediction used | What the dispatcher does with it |
|---|---|---|---|
| 11 | Overview · tomorrow | Task 1 + 2A | Sees the 7 routes with likely-late stops and 3 suggested actions after the 4 PM cutoff |
| 12 | Late risk | Task 1 late probability | Opens a route, sees each stop's window, planned arrival, expected unloading and chance of being late, then notifies the store, moves the stop or leaves earlier |
| 13 | Unloading times | Task 1 service time | Finds outlets whose unloading regularly beats the allowance, and re-times them in planning |
| 14 | Capacity forecast | Task 2A | Sees the 10-week volume and the 4 weeks that need action (New Year run-up, holiday closure, Vesak, Poson), and books reefers and shifts |
| 15 | Plan · festival peak day | Task 2B | Reviews 77 served / 8 deferred, the reefer fleet limit and what would help, then publishes and notifies stores |

### 2. v1 · Model presentation (lower section, for the judges' demo video)
The earlier screens explain the models: pipeline, label construction, evidence, back-tests and the relaxation proof. Use them in the Datathon video. They are not the product UI.

Both sections reuse the Dispatcher design language (Google Sans Flex, mint #E7F3F2 canvas, white cards with 28 px corners, 22 px KPI cards, pill chips, #031B08 call-to-action button, red and amber only for risk). Every number comes from the final submissions and the validation outputs.

## Build notes
- Every number the app shows comes from `datathon/models` and `datathon/submissions` (the saved outputs
  of `train.py`). The app never retrains.
- Five pages map one-to-one to the storyboard. Build order by value per hour: 5 (2B board), 3 (risk
  board), 2 (label lab), 4 (forecast), 1 (landing).
- The final model choices are in `docs/DECISIONS.md`.
