# Task 1 · Model Architecture

**Goal.** For every planned delivery, predict:
- `pred_service_min`: how long unloading at the outlet will take, in minutes.
- `pred_late_prob`: the chance the truck arrives after the outlet's delivery window closes.

**Model.** A Hybrid Monte Carlo–LightGBM Ensemble. Two models look at the same delivery in different ways, and their answers are blended.

![Architecture](architecture_diagrams/task1_architecture.png)

---

## 1. Data
| Source | What we use it for |
|---|---|
| `deliveries_train.csv` | One row per order: outlet, size, delivery window, route position |
| `route_legs_train.csv` | Planned times, plus actual departure, arrival and leave times (used for labels) |
| `outlets.csv` | Dock type, parking constraint, mall window |
| `calendar.csv` | Payday, festival build-up, holidays, weekends |
| `traffic_speed.csv` | Typical congestion by district, hour and season |
| `road_conditions.csv` | Road disruption by district and date |
| `service_allowance.csv` | The dispatcher's planned handling time per brand and dock type |

## 2. Preprocessing
- **Cleaning:** 413 orders that were never dispatched are removed. They have no route or times. No duplicates were found and no times cross midnight.
- **Label construction:**
  - `service_min = leave_outlet_time − max(arrival_time, window_open_time)`. Early trucks wait for the window to open, and waiting is not unloading.
  - `late = 1 if arrival_time > window_close_time`.
- **Feature engineering:** 47 features, all known before the truck leaves:
  - the route plan: stop position, slack before the window closes, travel planned so far;
  - the outlet and order size;
  - traffic and road disruption;
  - calendar effects.
- **Categories:** IDs such as `outlet_id` are treated as names, not numbers. Day of year is not used, because festival dates move each year.
- **Time-based split:**

  | Part | Dates | Deliveries | Used for |
  |---|---|---|---|
  | Development | 2024-01-01 → 2026-01-02 | 86,721 | Training and all choices |
  | Holdout | 2026-01-03 → 2026-02-14 | 5,173 | Testing only |

## 3. Models (run in parallel)
**Monte Carlo simulator.** The data shows that each drive starts when the previous unloading ends, so delays carry from stop to stop. The simulator copies this:
- **Three small LightGBM models** learn departure delay, travel time and unloading time.
- **Each route is replayed 500 times.** Every replay adds realistic random variation, taken from the models' real errors, plus a shared "bad day" effect per route.
- **Outputs:**
  - **P(late)** = the share of replays where the truck arrived after the window closed;
  - **service time** = the average across replays.

**LightGBM.** A standard gradient-boosted model that learns the same two targets directly from the 47 features:
- **P(late):** one classifier.
- **Service time:** two regressors, one aiming at the average and one at the typical value, averaged.

## 4. Ensemble
| Output | Blend | How it is combined |
|---|---|---|
| P(late) | 50% simulator / 50% LightGBM | Averaged in log-odds, the standard way to average probabilities |
| Service time | 55% simulator / 45% LightGBM | Weighted average |

- **How the weights were chosen:** on predictions for time periods each model never trained on (5 time blocks).
- **Calibration:** isotonic calibration was tested and did not improve results, so it is not used.

## 5. Evaluation (holdout, 6 unseen weeks)
| Measure | Result |
|---|---|
| Service error (MAE) | **3.72 min** |
| Late log-loss | **0.131** |
| Late AUC | **0.976** |
| Late/on-time calls correct | 94.5% |
| Late deliveries caught | 488 of 678 |
| False alarms | 95 |

![Comparison](Task1_model_comparison_table.png)

**No overfitting.** Results on unseen data are close to results on training data:

| | Training | Cross-validation | Holdout |
|---|---|---|---|
| Service MAE (min) | 3.55 | 3.99 | 3.72 |
| Late log-loss | 0.125 | 0.148 | 0.131 |

## 6. Output
One row per order: `delivery_id`, `pred_service_min`, `pred_late_prob`, in the order of the submission template.

## Backup model
A second copy of the model is trained **without road-condition data**, for times when that data isn't available yet. Use it with `predict(..., use_fallback=True)`.

| | Main model | Backup model |
|---|---|---|
| Service MAE (min) | 3.72 | 3.73 |
| Late log-loss | 0.131 | 0.166 |
| Late deliveries caught | 488 | 416 |
