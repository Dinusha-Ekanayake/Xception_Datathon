# Task 1: deployment

This document has two parts. Part A gives the deployment approach in brief. Part B is the production deployment and monthly retraining plan in detail. The deployment of Task 2A and Task 2B is in `architecture.md`, section 4.

# Part A: the approach in brief

**Purpose.** Each afternoon, dispatchers plan tomorrow's routes. The model checks every stop on that plan and flags the ones likely to arrive late, so dispatchers can fix the plan before trucks leave.

---

## A1. How it fits the daily workflow

```
 ~16:00  Routes planned ──► Model scores every stop ──► Dispatcher reviews risky stops
                                     ▲                            │
                                     │                            ▼
                            re-score edited trips  ◄──  Edit trips / defer orders
                                                                  │
 Morning  Road-condition feed arrives ──► Re-score the day ──► Final check before departure
```

| Step | When | What happens |
|---|---|---|
| 1. Score the plan | When routes are ready (about 16:00) | Every stop gets a service-time estimate and a chance of being late |
| 2. Review | Right after | Stops with a high chance of lateness are highlighted for the dispatcher |
| 3. Edit and re-check | During planning | Only the edited trips are re-scored, and results come back almost instantly |
| 4. Morning update | When the road feed arrives | The whole day is re-scored with the latest road conditions |

## A2. How it runs
- **One small service.** The saved model (`task1_parallel_model.joblib`, 9.7 MB) is loaded once when the service starts and kept in memory. Loading it again for every request would add about a second each time.
- **Simple input and output:**
  - **Input:** the planned orders and route legs, in the same columns as the supplied files.
  - **Output:** `delivery_id`, `pred_service_min`, `pred_late_prob`.
- **Hardware:** a normal CPU is enough. No GPU is needed and no external services are called.
- **Packaging:** the service runs in one Docker container with Python, LightGBM, pandas and scikit-learn.

## A3. Speed (measured on a laptop CPU)
| Task | Time |
|---|---|
| A full day's plan (about 40 routes, 150 stops) | about 0.5 s |
| Re-scoring 1–5 edited trips | 0.1–0.2 s |
| Six weeks of orders (5,014 stops) | about 11 s |
| Retraining from scratch | about 2 minutes (both models) |

## A4. When road data is missing
- **The road-disruption feed may not be ready at planning time.** The saved file contains a **backup model** trained without it. Call it with `use_fallback=True`.
- **What the backup costs:** it is almost as good for service time (3.73 vs 3.72 min), but catches fewer late deliveries (416 vs 488 of 678).
- **Rule:** use the backup at 16:00, then re-score with the main model when the road feed arrives.

## A5. Practical rules
- **Same input, same answer.** The simulation uses a fixed random seed, so dispatchers never see numbers change unless the plan changes.
- **Re-score linked trips together.** If a vehicle's first trip changes, re-score its second trip too, because a later finish pushes the second trip back.
- **Choosing the alert threshold:**
  - The default flag is at a 50% chance of being late.
  - **Lower it** (for example to 40%) to catch more late deliveries.
  - **Raise it** (for example to 60%) to reduce false alarms.
  - This is a business setting; no retraining is needed.

## A6. Monitoring and retraining
| What we check | How often | Action if it slips |
|---|---|---|
| Service-time error (minutes) vs actual | Weekly | Investigate if it rises above about 4.5 min |
| Predicted vs actual late rate | Weekly | Investigate if they differ by more than 3 points |
| New outlets or vehicles | On arrival | Predictions still work from the outlet's details; retrain to learn its own pace |
| Full retraining | Monthly, or after a big change (new depot, new routes) | Retrain on the latest data, check on the most recent weeks, then replace the model file |

**Before a new model goes live:**
1. Test it on the most recent weeks it was not trained on.
2. Compare it with the current model.
3. Switch to it only if it is at least as good.
4. Keep the previous model file so you can switch back quickly.

# Part B: production deployment and monthly retraining in detail

Section numbers mentioned in this part refer to the sections of part B.

**Purpose.** Each afternoon, dispatchers plan tomorrow's routes. The model checks every stop on that plan and flags the ones likely to arrive late, so dispatchers can fix the plan before the trucks leave. It is retrained every month on all deliveries to date, and a new version goes live only if it scores at least as well as the current one on the most recent month (§8).

**What goes live:** the parallel model, `models/task1_parallel_model.joblib` (9.7 MB). It loads into one `ParallelModel` object, defined in `parallel_model.py`, which holds two complete models:

| Part | Used when | Holdout late log-loss | Late caught (of 678) | Holdout service MAE |
|---|---|---|---|---|
| `primary` | the road-condition feed is available for the date | 0.131 | 488 | 3.72 min |
| `fallback` (`use_fallback=True`) | the road-condition feed is not ready yet | 0.166 | 416 | 3.73 min |

**For every planned stop, it returns:**
- `pred_service_min`: the expected handling time at the outlet, in minutes;
- `pred_late_prob`: the probability that the vehicle arrives after the outlet's delivery window closes.

---

## 1. How it fits the daily workflow

```
 ~16:00  Routes planned ──► Model scores every stop ──► Dispatcher reviews risky stops
                                     ▲                            │
                                     │                            ▼
                            re-score edited trips  ◄──  Edit trips / defer orders
                                                                  │
 Morning  Road-condition feed arrives ──► Re-score the day ──► Final check before departure
```

| Step | When | What happens | Model part |
|---|---|---|---|
| 1. Score the plan | When routes are ready (about 16:00) | Every stop gets a service-time estimate and a chance of being late | `fallback` (road feed not ready yet) |
| 2. Review | Right after | Stops with a high chance of lateness are highlighted for the dispatcher | — |
| 3. Edit and re-check | During planning | Only the edited trips are re-scored, and the results come back almost instantly | `fallback` |
| 4. Morning update | When the road feed arrives | The whole day is re-scored with the latest road conditions | `primary` |

Every scoring pass is written to a prediction log with its model version, its part (`primary` / `fallback`) and a timestamp. The weekly monitoring (§10) compares that log with the actual times.

### System overview

```
                         ┌──────────────────────── DAILY (serving) ────────────────────────┐
 dispatch planner ──►    │  [1] Ingest       orders + route legs (planned values only)      │
   tomorrow's routes     │                   + today's calendar, road feed, outlet list     │
 road-condition feed ──► │  [2] Refresh      date-dependent tables inside the model (§5)    │
 reference tables ────►  │  [3] Validate     schema, 1:1 join, coverage, unknown IDs (§6)   │
                         │  [4] Score        model.predict(orders, legs, use_fallback=?)    │
                         │                   500 Monte Carlo draws per route + LightGBM     │
                         │  [5] Publish      risk list ─► dispatcher screen; prediction log │
                         └──────────────────────────────────────────────────────────────────┘
                                         │ actual times arrive after delivery
                                         ▼
                         ┌──────────────────────── WEEKLY (monitoring) ─────────────────────┐
                         │  join predictions ↔ actuals ─► log-loss, MAE, calibration, drift  │
                         │  alert if thresholds are crossed ─► investigate / early retrain   │
                         └──────────────────────────────────────────────────────────────────┘
                                         │
                                         ▼
                         ┌──────────────────────── MONTHLY (retraining) ────────────────────┐
                         │  all actuals to date ─► fit challenger ─► gate vs champion        │
                         │  ─► refit on everything ─► registry (versioned) ─► shadow ─► live │
                         └──────────────────────────────────────────────────────────────────┘
```

| Block | Generic choice | Purpose |
|---|---|---|
| Container | Docker image (Python + pinned libraries + model code) | The same image runs the scoring service and the retrain job |
| Scheduler | cron, or Airflow / Prefect for retries and history | Morning re-score, weekly monitoring, monthly retrain |
| Object storage | any S3-compatible bucket | Data snapshots, model files, prediction logs |
| Model registry | a folder per version in the bucket, plus a `champion.txt` pointer | Versioning, promotion and rollback |
| Database | Postgres (or the existing warehouse) | Predictions, actuals and monitoring metrics |
| Dashboard | Grafana / Metabase on the database | Monitoring and the monthly scorecard |

---

## 2. How it runs

- **One small service.** The model file is loaded once when the service starts and kept in memory. Loading it again for every request would add about a second each time.
- **Simple input and output:**
  - **Input:** the planned orders and route legs, in the same columns as the supplied files.
  - **Output:** `delivery_id`, `pred_service_min`, `pred_late_prob`.
- **Hardware:** a normal CPU is enough (2 vCPU / 4 GB). No GPU is needed and no external services are called.

```python
# api.py  (sketch)
import os, joblib, pandas as pd
from fastapi import FastAPI
app = FastAPI()
DATA_DIR = os.environ["DATA_DIR"]                                     # folder that holds "General Data/"
MODEL = joblib.load("/models/champion/task1_parallel_model.joblib")   # trusted registry only, see §7
refresh_tables(MODEL, DATA_DIR)                                       # §5; again whenever new tables land

@app.post("/predict")
def predict(payload: dict):
    orders = pd.DataFrame(payload["orders"]); legs = pd.DataFrame(payload["legs"])
    pred = MODEL.predict(orders, legs, use_fallback=payload.get("use_fallback", False))
    return pred.to_dict("records")       # delivery_id, pred_service_min, pred_late_prob
```

### Speed (measured on a laptop CPU)

| Task | Time |
|---|---|
| One route (4 stops) | about 0.13 s |
| Re-scoring 1–5 edited trips | 0.1–0.2 s |
| A full day's plan (about 40 routes, 150 stops) | about 0.5 s |
| Six weeks of orders (5,014 stops, 1,381 routes) | about 11 s |
| Final refit of both models (primary + fallback) | about 2 min |
| Full monthly retrain pipeline (weight search, calibration check, gate, refit) | about 22–25 min |

### Practical rules
- **Same input, same answer.** The simulation uses a fixed random seed (`seed=123`), so re-scoring the same plan gives the same numbers. Draws are taken in sequence across all routes in one call, so a route's numbers can move slightly depending on which other routes are scored with it. This is Monte Carlo noise: with 500 draws the simulator's P(late) varies by up to about 0.02 (one standard deviation), and less after blending with LightGBM. To keep a route's numbers fully stable, score each route in its own call; a whole day still takes only a few seconds.
- **Re-score linked trips together.** If a vehicle's first trip changes, re-score its second trip too, because a later finish pushes the second trip back.
- **Choosing the alert threshold:**
  - The default flag is at a 50% chance of being late.
  - **Lower it** (for example to 40%) to catch more late deliveries.
  - **Raise it** (for example to 60%) to reduce false alarms.
  - This is a business setting; no retraining is needed. The probabilities are calibrated, so "0.7" really means about 7 in 10 such stops arrive late.
- **Better time plans:** `pred_service_min` can replace the fixed dispatcher allowance. On the holdout the allowance is off by 7.05 min on average, against 3.72 min for the model.

---

## 3. When road data is missing

- **The road-disruption feed is usually not ready at planning time.** The model file contains a **backup model** trained without it. Call it with `use_fallback=True`.
- **What the backup costs:** it is almost as good for service time (3.73 vs 3.72 min), but catches fewer late deliveries (416 vs 488 of 678; log-loss 0.166 vs 0.131).
- **Rule:** use the backup at 16:00, then re-score with the main model when the road feed arrives.
- **Never** run the main model on a date or district without a road-feed row. `build_frame` fills a missing `disruption_index` with 100 ("clear roads"), so the main model would quietly underestimate lateness. The check in §6 enforces this.

---

## 4. Retraining in one paragraph
Retraining happens **monthly**, and also early after a big change (a new depot, new routes) or when monitoring shows the errors drifting. The new model is trained on the latest data and tested on the most recent month it never saw. It replaces the current model only if it is at least as good, and the previous file is kept so you can switch back quickly. The details are in §8, and the reasons it improves over time are in §9.

---

## 5. Keeping the reference tables current

**Important:** the model file contains its own copy of the reference tables from training time. `ParallelModel` and its simulators hold one shared `Context` object (`ctx`), and `prepare` / `build_frame` read the road conditions, calendar and outlet details from `ctx`, not from disk.

- The copy saved with the current model covers dates up to **2026-06-28**. For any later date the main model would treat every road as clear, and the calendar features (payday, festival, holiday) would be missing.
- So **whenever new tables land** (at least before the 16:00 pass and again when the morning road feed arrives), the service swaps in the latest date-dependent tables. Do this between scoring passes, not inside a running request, because the model object is shared.

```python
from mc_task1 import Context
import pandas as pd

def refresh_tables(model, data_dir):
    """Swap in the latest road feed, calendar and outlet details. Never rebuild ctx.vocab."""
    ctx, fresh = model.ctx, Context(data_dir)          # Context reads data_dir + "General Data/"
    ctx.rc = fresh.rc                                  # road conditions (disruption_index)
    ctx.cal, ctx.calf = fresh.cal, fresh.calf          # calendar + derived pay_lag / pay_lead
    new = fresh.outlets[~fresh.outlets.outlet_id.isin(ctx.outlets.outlet_id)]
    ctx.outlets = pd.concat([ctx.outlets, new], ignore_index=True)   # append new outlets only
```

- **Do not rebuild `ctx.vocab`.** The outlet codes come from a sorted list of outlet IDs. Re-sorting with a new outlet would shift the code of every outlet after it, and the trees would read the wrong outlet.
- `traffic_speed` and `service_allowance` stay as they were at training time; they are refreshed by the monthly retrain.
- At startup, check that both simulators share the same object: `model.parts["primary"]["sim"].ctx is model.ctx` and `model.parts["fallback"]["sim"].ctx is model.ctx`.
- The road feed has one row for every district on every day (12 districts × 910 days in the supplied file, including 100 = clear). A missing row therefore means the feed has not arrived, not that roads are clear.

---

## 6. Data checks before scoring

The service runs these first and **fails loudly** rather than producing quietly wrong numbers.

| Check | Why | Action if it fails |
|---|---|---|
| Required columns present, correct types, times in `HH:MM` | `build_frame` converts them to minutes | Reject the request and alert |
| `(route_id, seq_in_route)` ↔ `(route_id, seq)` is exactly 1:1 | The merge uses `validate="1:1"` and raises an error otherwise | Reject the request and alert |
| Calendar covers the scoring date | Otherwise payday, festival and holiday features are missing (§5) | Refresh tables; stop if still missing |
| Road feed has a row for every `(district, date)` | See §3 | Use the fallback for those routes |
| Every `outlet_id` is in `ctx.outlets` | The outlet join is an **inner** join, so a missing outlet drops out and its prediction comes back blank | Add the outlet's details (dock type, parking, mall window) via `refresh_tables` |
| `outlet_id` / `vehicle_id` known to the model's vocabulary | The vocabulary is fixed at training time (`vehicle_id` is VEH001–VEH060). An unknown ID is treated as "missing", so the prediction falls back on the outlet's details (dock, parking, brand, order size) | Score as usual, log the ID. The next retrain learns a new outlet's pace automatically; a new vehicle needs the vocabulary fix in §8.2 first |
| `district` known to the model's vocabulary | A new district is not handled safely by the simulator's speed lookup | Do not score; retrain first |
| No blank predictions in the output | Final safety net | Alert; do not publish blank rows |

---

## 7. Packaging and security

- **One Docker container** with:
  - Python, plus `lightgbm`, `scikit-learn`, `pandas`, `numpy` and `joblib` pinned to the **exact versions used for training**. A joblib file is a pickle, and loading it with different library versions can fail or change results.
  - the model code: `parallel_model.py` and `mc_task1.py`;
  - entry points: `api.py`, `score_day.py` (morning re-score) and `retrain.py`.
- **The model file is not baked into the image.** The container downloads it at startup from the registry, using the tag in `champion.txt`. Promoting or rolling back a model therefore needs no rebuild.
- **Load models only from the trusted registry.** `joblib.load` unpickles the file, and unpickling can run arbitrary code. Write access to the registry bucket is limited to the retrain job, and the API never accepts a model file or path from a request.
- **Configuration through environment variables:** `DATA_DIR`, `MODEL_URI`, `N_DRAWS=500`, `SEED=123`.
- **Version identity:** each model version stores the git commit, the library versions, a hash of the training data snapshot, and its `results.json` (weights, isotonic flag, holdout scores).

---

## 8. Monthly retraining

### 8.1 When
- **Regular:** on the 2nd of each month, a scheduled job retrains on all deliveries up to the end of the previous month. The extra day lets late-arriving actuals land.
- **Early:** after a big change (new depot, new routes, new districts), or when monitoring alerts persist (§10).

### 8.2 Pipeline
The steps match notebook sections 6–9 of part 1 of `Xception_FinalNotebook.ipynb`. For production they are moved from the notebook into a `retrain.py` script that calls the same functions.

```
 all actuals to date  +  latest reference tables (outlets, calendar, road feed, traffic, allowance)
        │
        ▼
 [1] build labels + features          build_frame / prepare (same label rules as label_construction.md)
        │                             new outlets / districts enter the vocabulary here (see note)
        ├──► newest full month ──────────────────────────────► HOLDOUT (used only for the gate)
        ▼
 [2] development = everything before the holdout month
        │
        ▼
 [3] out-of-fold branches             oof_branches(dev, ctx, k=5, n_draws=500)
     choose blend weights             search_weights(...)
     calibration check                calibration_check(...) → use isotonic only if it helps
     (run twice: primary with road features, fallback without)
        │
        ▼
 [4] challenger = Simulator + LGBBranch fitted on dev, with the weights from [3]
        │
        ▼
 [5] GATE: challenger vs current champion, both scored on the same holdout month
        │  fail ─► keep champion, open a ticket, attach the report
        ▼  pass
 [6] refit on ALL data (dev + holdout month)      ParallelModel.add("primary", …), .add("fallback", …)
     save  task1_parallel_model_YYYY-MM.joblib  + results.json + data hash + lib versions
        │
        ▼
 [7] shadow run (3–7 days): score with the new and old models side by side; dispatchers see only the old one
        │  sanity checks pass
        ▼
 [8] promote: update champion.txt → the service picks it up on its next start
```

**Vocabulary note:** the outlet and district lists are rebuilt from `outlets.csv` and `district_travel.csv` at every retrain, so new outlets and districts are learned automatically. The vehicle list is **hard-coded** to VEH001–VEH060 (`mc_task1.py:135`). Before the first production retrain, change it to come from the vehicles in the training data, or a new vehicle will never get its own learned pattern.

**Cost:** the notebook ran end to end in **22.1 min** on a CPU, including the out-of-fold runs for both the primary and fallback models. The final refit of both models alone takes about 2 min.

### 8.3 The promotion gate
A new model must earn its place. Both models are scored on the newest month, which neither has seen: the champion was trained before that month, and the challenger is trained without it. The tests are the paired day-resampled bootstrap already used in this project (final notebook, part 1, section 8.2). Days are resampled, not single deliveries, because stops on the same day and route are correlated.

| Measure | Rule to promote |
|---|---|
| Late log-loss (primary) | Challenger is not worse: the upper end of the 95% CI of (challenger − champion) is below +0.005 |
| Service MAE | Challenger is not worse: the upper end of the 95% CI of (challenger − champion) is below +0.1 min |
| Calibration | Every probability bin with ≥ 100 stops is within 0.05 of the observed late rate |
| Per brand (Fresh / Style / Tech) | No brand is significantly worse on log-loss or MAE (same day bootstrap). A fixed % rule would fail too often on Tech, which has very few late stops |
| Fallback model | The same checks, run on the fallback part |
| Sanity | No blank predictions; mean P(late) and mean service time within a plausible range of the month's actuals |

The +0.005 and +0.1 min margins are business choices: small enough that a promoted model is never noticeably worse, large enough that normal month-to-month noise doesn't block every retrain. If an early retrain happened inside the holdout month, score the champion only on the days after its training cutoff.

If the challenger fails, the champion stays live and nothing is lost. The report records which rule failed, so a person can look into it, for example a data problem or a real change in operations.

### 8.4 Rollback
Every promoted version stays in the registry. Rolling back means pointing `champion.txt` at the previous tag. The service loads the old file on its next start, and no retrain or rebuild is needed.

---

## 9. Why the model gets better with monthly retraining

Each monthly retrain feeds the model new information that it did not have before. The concrete mechanisms in *this* model are:

| What retraining adds | Why it helps here |
|---|---|
| **More seasons of history** | Festivals (Vesak, Poson, Esala, Deepavali, Christmas) and monsoon periods happen only once or twice a year. The training data (January 2024 – February 2026) covers about two of each. Time-blocked CV, whose blocks include these festival peaks, gives a late log-loss of 0.148, against 0.131 on the quieter January holdout. Each extra year gives the model more examples of these rare, high-risk weeks. |
| **New outlets and vehicles** | Between retrains, a new outlet or vehicle is predicted from its details only (§6). The retrain adds it to the vocabulary, and from then on it gets its own learned pace. For vehicles this needs the one-line fix in §8.2. |
| **Sharper outlet habits** | Typical unloading time varies from 8 to 29 min between Fresh outlets that have the same dock type, so the outlet itself is a strong signal. Each outlet now has about 770 deliveries of history. More rows per outlet mean more reliable estimates, especially for rarely visited outlets and for Style and Tech, whose service times vary the most. |
| **Fresh noise model** | The simulator samples its errors from out-of-fold residual pools, with a per-route random effect σ. Re-estimating these each month keeps the spread of simulated arrivals, and therefore P(late), in line with current road and operating conditions. |
| **Re-tuned blend and calibration** | The simulator / LightGBM weights (`search_weights`) and the isotonic calibration are re-fitted on recent out-of-fold data, so the mix adapts if one branch becomes more reliable than the other. |
| **Adapting to change** | New road layouts, new staff routines at outlets and changes to dispatcher plans all shift the patterns. A model that is never retrained slowly drifts out of date; a monthly retrain keeps it close to current behaviour. |

**Improvement is measured, not assumed.** More data usually helps, but not every month will be better: a quiet month adds less than a festival month. The gate (§8.3) guarantees that the live model **never gets worse**, and a monthly scorecard shows the trend over time:

| Month | Training rows | Holdout late log-loss | Holdout service MAE | Late AUC | Promoted? | Notes |
|---|---|---|---|---|---|---|
| baseline (current) | 86,721 (to 2 Jan 2026) | 0.131 | 3.72 min | 0.975 | live | holdout 3 Jan – 14 Feb 2026 |
| YYYY-MM | … | … | … | … | Y / N | e.g. "first Vesak with three years of history" |

The scorecard lives in the monitoring dashboard. It is the evidence that the system is improving.

---

## 10. Monitoring

### 10.1 Model quality (weekly, once actuals arrive)
Join the logged predictions (the final, morning `primary` pass) to the actual arrival and leave times, build the labels with the same rules, and track:

| What we check | Reference (holdout) | Action if it slips |
|---|---|---|
| Service-time error (MAE) vs actual | 3.72 min | Investigate if it stays above about 4.5 min for 2 weeks |
| Predicted vs actual late rate | about equal | Investigate if they differ by more than 3 points |
| Late log-loss | 0.131 | Investigate if it stays above 0.16 for 2 weeks |
| Late AUC | 0.975 | Investigate if it falls below 0.95 |
| Service within ±5 min | 76.9% | Investigate if it falls below 70% |

All metrics are tracked overall and per brand. Fresh has the most late stops, while Style and Tech have the most variable service times. Festival weeks are expected to score worse than quiet weeks (see §9), and the dashboard marks them so they don't cause false alarms.

The 16:00 `fallback` pass is tracked too. It shows how much the dispatchers' first view differs from the morning view.

### 10.2 Inputs and operations (daily)

| Signal | Alert if |
|---|---|
| Feature drift (PSI) on `plan_slack`, `disruption_index`, `order_units`, `planned_travel_duration_min`, `n_stops` | PSI > 0.2 |
| New outlets or vehicles (unknown to the vocabulary) | any; logged and counted toward the next retrain |
| Road feed missing at the morning re-score | any district or date |
| Blank predictions | any |
| Re-score latency | > 1 s for a day's plan |

An alert that persists triggers an **early retrain** using the same pipeline and the same gate.

---

## 11. Rollout plan

| Stage | Duration | What happens | Move on when |
|---|---|---|---|
| 1. Shadow | 2–4 weeks | Scored at 16:00 and in the morning, and logged, but not shown to dispatchers | Live metrics match the holdout (§10.1) and there are no data-check failures |
| 2. Pilot | 4 weeks | Shown to dispatchers at one depot (for example Peliyagoda), with feedback collected | Dispatchers find it useful; the late rate at the pilot depot is not worse |
| 3. Full | ongoing | All depots; the monthly retrain is switched on | — |

---

## 12. Risks and limitations

| Risk | Mitigation |
|---|---|
| Reference tables inside the model go stale | `refresh_tables` whenever new tables land (§5); coverage check (§6) |
| Road-condition feed missing or late | Fallback at 16:00, primary in the morning (§3) |
| **Feedback loop:** once dispatchers act on high-risk stops, those stops become late less often, and future training data looks "safer" than it really is | Log every dispatcher action (re-sequence, earlier departure, deferral) with the prediction; use it when judging the model and as a possible feature |
| Rare extreme service times (up to 428 min) | MAE-based scoring is robust to them; keep them in training as real events |
| New outlets, vehicles or districts | Data checks (§6); picked up at the next monthly retrain (vehicles after the vocabulary fix in §8.2), or an early retrain for a new district |
| Library upgrades break the pickled model | Pinned versions; upgrade only together with a retrain |
| A bad retrain | Promotion gate + shadow run + one-step rollback |

---

## 13. Go-live checklist

- [ ] `retrain.py` and `score_day.py` extracted from notebook §§6–9, giving the same holdout numbers as the notebook
- [ ] Docker image built with pinned library versions; the model loads and reproduces `submissions/submission_task1.csv`
- [ ] `refresh_tables` in place and tested on a date after 2026-06-28
- [ ] Vehicle vocabulary built from the data instead of hard-coded VEH001–VEH060 (§8.2)
- [ ] Data checks (§6) in place, each with a test case
- [ ] 16:00 fallback pass and morning primary pass scheduled
- [ ] Prediction log stores model version, model part (`primary` / `fallback`) and dispatcher actions
- [ ] Model registry with `champion.txt`; rollback tested
- [ ] Weekly monitoring job and dashboard live; thresholds set
- [ ] Monthly retrain scheduled; gate report sent to the owner
- [ ] Shadow stage complete and signed off
