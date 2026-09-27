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
- Model card tab: validation metrics vs baselines, calibration (reliability) curve, residuals by
  brand/dock type, and feature importance.

### 4. Task 2A: Capacity Forecast
- Per depot × brand, the weekly history plus the 10-week forecast with backtest-based intervals. The
  chilled portion is stacked for Fresh. Festival, payday and monsoon weeks are marked on the axis.
- Optional translation to **refrigerated-truck-equivalents** (chilled m³ ÷ reefer capacity) to show
  why the forecast matters. This is labelled as illustrative because the task does not ask for it.
- Backtest panel: rolling-origin errors per horizon week and per series.

### 5. Task 2B: Peak-Day Board (S1, Peliyagoda)
- **Demand vs capacity** bars for each resource: reefer volume, van-only access, Fresh 270-min budget,
  and weight vs volume. The binding constraint is highlighted.
- **Vehicle × trip board**: one card per vehicle with trip 1 and trip 2, gauges for weight, volume and
  time budget, and the orders listed with district/brand chips.
- **Deferred list** with the reason code for each order (unavoidable: access/reefer/capacity; chosen:
  lower priority) and the priority score.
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

_Model-specific details are finalised after the two-agent review (see `docs/DECISIONS.md`)._
