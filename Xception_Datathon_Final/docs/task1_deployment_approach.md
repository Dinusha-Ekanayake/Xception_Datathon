# Task 1 · Deployment Approach

**Purpose.** Each afternoon, dispatchers plan tomorrow's routes. The model checks every stop on that plan and flags the ones likely to arrive late, so dispatchers can fix the plan before trucks leave.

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

| Step | When | What happens |
|---|---|---|
| 1. Score the plan | When routes are ready (about 16:00) | Every stop gets a service-time estimate and a chance of being late |
| 2. Review | Right after | Stops with a high chance of lateness are highlighted for the dispatcher |
| 3. Edit and re-check | During planning | Only the edited trips are re-scored, and results come back almost instantly |
| 4. Morning update | When the road feed arrives | The whole day is re-scored with the latest road conditions |

## 2. How it runs
- **One small service.** The saved model (`task1_parallel_model.joblib`, 9.7 MB) is loaded once when the service starts and kept in memory. Loading it again for every request would add about a second each time.
- **Simple input and output:**
  - **Input:** the planned orders and route legs, in the same columns as the supplied files.
  - **Output:** `delivery_id`, `pred_service_min`, `pred_late_prob`.
- **Hardware:** a normal CPU is enough. No GPU is needed and no external services are called.
- **Packaging:** the service runs in one Docker container with Python, LightGBM, pandas and scikit-learn.

## 3. Speed (measured on a laptop CPU)
| Task | Time |
|---|---|
| A full day's plan (about 40 routes, 150 stops) | about 0.5 s |
| Re-scoring 1–5 edited trips | 0.1–0.2 s |
| Six weeks of orders (5,014 stops) | about 11 s |
| Retraining from scratch | about 2 minutes (both models) |

## 4. When road data is missing
- **The road-disruption feed may not be ready at planning time.** The saved file contains a **backup model** trained without it. Call it with `use_fallback=True`.
- **What the backup costs:** it is almost as good for service time (3.73 vs 3.72 min), but catches fewer late deliveries (416 vs 488 of 678).
- **Rule:** use the backup at 16:00, then re-score with the main model when the road feed arrives.

## 5. Practical rules
- **Same input, same answer.** The simulation uses a fixed random seed, so dispatchers never see numbers change unless the plan changes.
- **Re-score linked trips together.** If a vehicle's first trip changes, re-score its second trip too, because a later finish pushes the second trip back.
- **Choosing the alert threshold:**
  - The default flag is at a 50% chance of being late.
  - **Lower it** (for example to 40%) to catch more late deliveries.
  - **Raise it** (for example to 60%) to reduce false alarms.
  - This is a business setting; no retraining is needed.

## 6. Monitoring and retraining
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
