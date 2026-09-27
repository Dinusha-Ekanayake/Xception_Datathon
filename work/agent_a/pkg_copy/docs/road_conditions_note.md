# Use of `road_conditions.csv` in Task 1, and the fallback model

**What it is.** `road_conditions.csv` gives a date-specific disruption index for every district and day from 2024-01-01 to 2026-06-28, so it covers the whole test window. It is supplied as General Data, and the booklet tells teams to use the General Data tables.

**Why it matters.** Actual travel time is planned travel × 100/speed × 100/disruption; the fitted log-coefficient on disruption is −1.004. The index is the single largest driver of lateness after the plan itself.

**Why it is sensitive.** The index cannot be forecast from its own history: lag-1 autocorrelation is 0.125, and 43% of days are exactly 100. So it records the day's *realised* disruption, such as an incident, flooding or roadworks. A real planner would only know it on the morning of dispatch, or from a roadworks feed.

**Decision.** Use it for the submission, because it is supplied, date-specific data that the test labels were generated with, and disclose it. Also ship a **fallback model without it** (`models/task1_B_no_road_conditions.joblib`, predictions in `submissions/fallback_task1_no_road_conditions.csv`) for deployment where disruption is unknown in advance.

**Measured cost of the fallback** (B pipeline with vs without `road_conditions`, identical time folds; `python validate.py --task 1` regenerates the table):

| Fold | Lateness log-loss with / without | AUC with / without | Service MAE with / without |
|---|---|---|---|
| Same season 2025 (Feb 17 – Mar 29) | 0.153 / **0.239** | 0.979 / 0.943 | 3.58 / 3.61 |
| Last 6 weeks (2026 Jan – Feb 14) | 0.130 / **0.166** | 0.977 / 0.959 | 3.75 / 3.76 |

The fallback trains the travel-noise model on residuals computed with disruption = 100. The disruption variance is absorbed into the noise, so the fallback's probabilities stay calibrated, only less sharp. Service time is almost unaffected.
