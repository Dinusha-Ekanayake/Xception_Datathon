# Defending the Architecture: Monte-Carlo Simulator + ML Correction (Task 1)

Every claim below is backed by a measured result in `checks/` or by the team's data analysis. Numbers refer to the held-out test period 2026-01-01 to 2026-02-14 (5,461 stops, 1,509 routes) unless stated otherwise. A negative **difference** means our model is better.

---

## Part A: The core argument in 60 seconds

> Lateness is not a property of one stop. It is the result of a **chain**: a late start, slow roads and a long unload at stop 2 all push stop 5 past its window. So we **simulate the chain**: every planned route is replayed 1,000 times with delays, travel noise and service times learned from the data. Then a small **ML layer corrects** what the physics misses. The result:
> - **68% lower lateness log-loss** than the planner's base rate
> - **47% lower service-time error** than the planner's allowance
> - **significantly better than pure machine learning** (LightGBM without the simulator)
> - it **does not break on outlets it has never seen**, where pure ML loses 2.2 minutes of accuracy.

---

## Part B: Ten defence points

### 1. The design follows how lateness actually happens

- **Claim:** delays carry along the route, so the model must carry them too.
- **Evidence:**
  - Next departure = previous service end (the label construction and the data show this).
  - A late arrival makes service **28.5% longer** (fitted coefficient 0.251).
  - An early vehicle **waits** for the window: raw dwell time rises with the wait at a slope of 0.93.
  - The simulator reproduces all three; a model that looks at one stop at a time cannot.
- **Result:** adding the simulator to LightGBM improves lateness log-loss by **0.0082** (95% interval −0.0113 to −0.0053, p = 2e-7) and service MAE by **0.052 min** (p = 0.016) on the held-out test period.

### 2. The physics is measured, not assumed

- **Claim:** the travel model is a law found in the data, not a guess.
- **Evidence:** regressing actual travel on planned travel × speed × disruption gives exponents of **−0.995 and −1.003**: almost exactly 100/speed × 100/disruption. The planner's times ignore traffic and disruption; the simulator adds them back.

### 3. It is accurate on unseen data, and it is better than the alternatives

| Model (same test period) | Log-loss | AUC | Service MAE |
|---|---|---|---|
| Planner allowance / base rate | 0.4076 | 0.500 | 7.09 |
| Each outlet's own history | 0.3062 | 0.862 | 5.28 |
| LightGBM without simulator | 0.1368 | 0.974 | 3.79 |
| Simulator alone | 0.1285 | 0.977 | 3.80 |
| **Simulator + ML correction** | **0.1287** | **0.977** | **3.74** |

- Every comparison is a **paired, route-clustered test.** Stops on the same route share delays, so we resample routes, not stops, which avoids overstating significance.
- **Calibration:** the mean predicted P(late) is 0.1327 against an actual 0.1331. Every probability band matches its observed rate. For example, predictions of 0.18–0.60 average 0.355 and 35.0% of those stops were actually late.

### 4. The ML layer earns its place, and we measured exactly how much

- **Service time:** the ML correction beats the simulator alone by **0.062 min** (p = 1e-4). It does so in **7 of 7** rolling origins as well.
- **Lateness:** the ML correction is **statistically equivalent** to the simulator (TOST p = 0.01). The simulator already captures lateness; the trees refine service time.
- We do not claim more than the data shows. This honesty is part of the defence.

### 5. We checked for overfitting, and it is contained

- **The tree layer does overfit:** the lateness trees score log-loss 0.111–0.118 on training data but 0.130–0.137 on unseen data.
- **The final model is protected.** Its unseen score (0.1287) equals the simulator's (0.1285), because the P(late) average keeps one third of its weight on the physics. That part generalises cleanly: training 0.136, unseen 0.129.
- **Stability:** over 7 rolling origins covering festivals, monsoon and dry periods, log-loss stays between 0.129 and 0.168 (sd 0.015) and AUC between 0.970 and 0.984. No window collapses.
- **Every reported score is out-of-sample,** from time-based splits that train only on the past and never use random splits.

### 6. It generalises to new outlets, where pure ML fails

- **Claim:** a delivery business keeps adding outlets, and the model must handle them on day one.
- **Evidence:** with 24 of 120 outlets never seen in training:

| Model | Log-loss | Service MAE |
|---|---|---|
| **Simulator + ML** | **0.133** | **5.90** |
| LightGBM without simulator | 0.163 | **8.11** |

- **Why:** the simulator's service model is a **mixed-effects model with empirical-Bayes shrinkage**. A new outlet starts from its brand × dock-type average, not from nothing.
- **Supporting experiment:** we tested mixed-effects and Bayesian hierarchical models on their own against LightGBM.
  - **On normal data, LightGBM wins:** lateness log-loss 0.161 vs 0.190.
  - **On unseen outlets, the hierarchical models win:** service MAE 5.72 vs 9.40.
  - **Our architecture combines both strengths:** hierarchical structure inside the simulator, and boosting on top.
  - Source: `checks/supporting/mixed_vs_gbm_*.csv`.

### 7. It fails safely

| Real-world problem | What the model does |
|---|---|
| Road-disruption feed missing for a day | Switches automatically to a fallback model trained without it |
| One district's road data missing | District average + `flag_disruption_imputed` |
| New outlet / new district | Brand × dock average / all-district speed, plus a flag |
| Outlet missing from master data | Takes the delivery window from the order row |

- **We found these failure modes ourselves by stress-testing** an earlier version (which crashed or silently predicted P = 0), and we fixed them.
- **We also found that yesterday's road feed is worse than no feed** (log-loss 0.31 vs 0.22), so a stale feed is never used.

### 8. It is small, fast and cheap

- **4 boosted models + 1 simulator.** The team's alternative blend uses 11 boosted models and 3 libraries for **statistically equivalent** accuracy (TOST p < 0.001 on both targets in both validation folds).
- **Speed:** **1.2 s** for all 5,014 test stops; about 0.1 s for one day; about 30 ms per route.
- **Training:** under a minute, so retraining monthly or after drift is cheap.
- **Size and dependencies:** a 9.55 MB model file, built from numpy, pandas and lightgbm, with no pre-trained models and no external APIs (as the competition rules require).

### 9. It is explainable

- Every simulator parameter has a business meaning:
  - Saturday travel ×1.108
  - hill districts 2.5× noisier
  - late arrival makes service ×1.285
  - an outlet's own effect, shrunk toward its type
- **A dispatcher can be told *why* a stop is at risk:** "the truck leaves about 7 minutes late, Kandy roads are disrupted today, and stop 2 is a long Style unload".
- In the three trees that see the simulator, the simulator's own outputs carry **84–90% of the gain**; the single top feature alone carries 65–78%. The ML layer is a **correction**, not a black box.
- The model's per-stop component predictions (simulator vs trees) are saved in `checks/submission_details_components.csv`.

### 10. It matches how industry solves this problem

- **Uber's DeepETA** keeps a physics/routing estimate and uses ML only to predict the remaining error. Uber's stated reason: this makes it "easier to assimilate new data sources and accommodate fast-changing business requirements".
- Our architecture is the same pattern, at the scale of this data: physics simulation + ML correction.

---

## Part C: Likely judge questions and answers

| Question | Answer |
|---|---|
| **Why not just XGBoost or LightGBM?** | We tested it on the same test period: log-loss 0.1368 vs our 0.1287 (p = 2e-7). On new outlets its MAE is 8.11 vs our 5.90. A tree that looks at one stop at a time does not see the delay chain. |
| **Why not deep learning?** | We have 92k stops on 120 outlets. Tree and structural models are the evidence-backed choice at this size, and Uber's deep model adds only about 3% over XGBoost even with Uber-scale data. |
| **Is the simulator just a feature generator?** | No. It is also one third of the final probability, which keeps the prediction anchored to the physics and protects it from tree overfitting. Its unseen-data log-loss on its own is 0.1285. |
| **How do you know it is not overfitting?** | Training vs unseen comparison, 7 rolling origins, a held-out set of outlets, and time-based splits only. The trees overfit by about 0.019 log-loss, and the averaging neutralises it: the final model's unseen score equals the simulator's. |
| **Your test score comes from 2026 data, not the competition test set. Why?** | The competition test file has no labels. We hold out the latest labelled period (2026-01-01 to 02-14), which sits right next to the test window, and train only on data before it. |
| **Why 1,000 simulations?** | 1,000 runs gives probability steps of 0.001 and runs in about 1 second for the whole test set. Training features use 150 runs; an ablation found 1,000 instead of 150 made no measurable difference. |
| **How did you construct the labels?** | Service = leave − max(arrival, window open), because waiting is not service (slope 0.93 before the correction, −0.07 after). Late = arrival strictly after close (residual jump of +0.166). |
| **Why average models instead of stacking?** | Learned stacking weights add variance and would have to be fitted on the validation data. Equal averaging of complementary views (physics, trees on planned features only, trees with simulator features) is robust and leaves no extra parameters to overfit. |
| **What happens if the road-disruption feed fails?** | An automatic fallback model takes over (+0.08 log-loss). A stale feed is never used, because it scores worse than none. |
| **What would you improve next?** | A correlated day × district noise term; a festival start-delay distribution (service is underestimated by up to 1.7 min in peaks); replacing outlet and vehicle IDs with shrunk encodings; conformal arrival-time intervals for customers. |

---

## Part D: Weaknesses to state openly before a judge does

1. **Lateness:** the ML layer adds nothing measurable over the simulator. It helps service time only.
2. **Service time is slightly underestimated** in festival and peak periods (bias up to about +1.7 min).
3. **New outlets:** the hybrid is marginally behind the simulator alone (0.133 vs 0.129), because the trees use outlet IDs.
4. **The held-out test period has a 13.3% late rate,** against about 20% long-run, so absolute log-loss looks better there than in busier periods. The rolling origins (mean 0.148) give the fuller picture.
5. **Inference timings are from a single run on a busy laptop.**

Stating these first shows the evaluation was done honestly. Each one has a measured number and a planned fix.
