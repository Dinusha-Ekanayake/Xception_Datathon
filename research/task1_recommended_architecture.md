# Task 1: Recommended Architecture and Model Selection

**Scope:** the Task 1 prediction system, which predicts **service time** and **P(late)** for every planned delivery stop before departure.
**Question answered:** which model should run in production, and what system should be built around it?
**Method:** a decision rule fixed *before* any results were seen; accuracy tests across 9 time periods; stress tests that simulate real-world failures; and published research from industry and the academic literature.
**Date:** 2026-10-08. All evidence files are in [`evidence/`](evidence/).

> This document sits **outside** the submission package on purpose. `make_zip.py` packages everything under `datathon_final_v3/docs/`. The submitted predictions are not affected by anything here (see section 8.4).

---

## 1. Summary

| Question | Answer |
|---|---|
| **Which model goes to production?** | **The route simulator alone, with three small fixes (M2fix).** It predicts both service time and P(late). |
| Why not the current final blend (11 boosted models)? | It is **not significantly better** on lateness and only **0.08 min** better on service time, far below the 0.10-min minimum worth paying for. It costs **about 39 min** to train against **2 s**, needs **3 extra libraries**, and crashes on new districts, missing vehicles and missing outlets. |
| Why not pipeline B (simulator + 4 LightGBM)? | It is **statistically equivalent** to the simulator alone on lateness (log-loss 0.1482 vs 0.1474 over 7 periods). On service time it is better in 7 of 7 periods but by only **0.05 min**, below the margin. It trains **16× slower** and adds a library. It stays as the **challenger**: it is scored every night but not published, so it can replace the simulator if live data shows a larger gain. |
| Does the simple model fail in real conditions? | **Unfixed, yes.** A new outlet gets service time underestimated by 13.6 min and a new district crashes the job. **With 3 small fixes it passes every stress test.** It then beats every other model on new outlets and new districts, and it has the smallest degradation in festival periods. Its accuracy on normal data does not change. |
| Do we need an advanced model to solve a real-world failure? | **No.** No stress test was passed by an advanced model and failed by the fixed simulator. The advanced pipeline (A) itself crashes on 3 edge cases. |
| What surrounds the model? | Input checks, automatic fallback when road data is missing, a business-rules layer, a model registry with one-step rollback, weekly monitoring and monthly retraining. Compute cost is under **$10 a month**. |

---

## 2. Requirements

| # | Requirement | How it is measured here |
|---|---|---|
| R1 | Accurate service time and **calibrated** P(late) | Service MAE (mean absolute error, minutes), lateness log-loss, AUC, calibration |
| R2 | **Statistically demonstrated** improvement before adding complexity | Pre-registered rule (section 3) |
| R3 | Fast inference, low resource use | Seconds per day of stops, memory, size on disk |
| R4 | **Low downtime**: no crashes, safe behaviour when inputs are missing | Stress tests (section 6) |
| R5 | **Cheap retraining** when requirements change | Training time, number of libraries and models |
| R6 | Works in a **changing environment** (new outlets, festivals, monsoon, road disruption) | Stress tests (section 6) |
| R7 | Balance between business rules and ML | Architecture layer 3 (section 7) |

**Workload size:** about **139 stops a day** (119–158) on about 38 routes, with at most 10 stops per route. Predictions run once each evening after orders close at 16:00, then again in the morning when the road-disruption feed arrives.

---

## 3. Decision framework

### 3.1 The rule, fixed before any results were seen

Candidates are ordered from simplest to most complex. Going from a simpler model to a more complex one is allowed **only if all three** conditions hold for the complex model:

1. **It is statistically significantly better.**
   - Losses are compared in pairs, grouped by route, because stops on the same route share delays.
   - Significance uses a cluster-robust t-test with Holm correction for multiple comparisons, at p < 0.05.
   - As a sensitivity check, the test is repeated with grouping by day.
2. **The gain matters in practice.**
   - Lateness log-loss must improve by more than **0.003**, or service MAE by more than **0.10 min**.
   - If an equivalence test (TOST) shows the difference lies inside these margins, or the difference is not significant, **the simpler model wins**.
3. **It passes every robustness gate** (section 6).

A failed robustness gate works the other way too. If the simpler model fails a gate and a more complex model passes it, that alone can justify the complex model.

### 3.2 Why these margins

| Margin | Business reasoning | Statistical reasoning |
|---|---|---|
| Service MAE 0.10 min | 0.10 min × 139 stops ≈ **14 min of planning error per day across the whole fleet**, which is below what a dispatcher can act on | About 3% of the current MAE; smaller than the variation between test periods (about ±0.13 min) |
| Log-loss 0.003 | About 2% of the current log-loss. The late-risk list barely changes. | Smaller than the variation between test periods (about ±0.013) |

### 3.3 Support from the literature

| Principle | Source | How it applies |
|---|---|---|
| Choose the simplest model within noise of the best | One-standard-error rule (Breiman et al. 1984; Hastie, Tibshirani & Friedman, *ESL* §7.10) | Equivalent models resolve to the simpler one |
| Test equivalence against a pre-set smallest meaningful effect | TOST (Lakens et al. 2018) https://cran.r-project.org/web/packages/TOSTER/vignettes/IntroductionToTOSTER.html | Our 0.003 / 0.10 margins |
| Among models statistically tied for best, keep the cheapest | Model Confidence Set (Hansen, Lunde & Nason 2011) https://www.econometricsociety.org/publications/econometrica/2011/03/01/model-confidence-set | Simulator, B and the blend tie; the simulator is cheapest |
| Bayesian test with a "region of practical equivalence" | Benavoli et al. 2017, JMLR https://www.jmlr.org/papers/v18/16-305.html | Possible cross-check |
| Small accuracy gains carry a heavy maintenance cost | Sculley et al. 2015, "Hidden Technical Debt in ML Systems" https://proceedings.neurips.cc/paper/2015/file/86df7dcfd896fcaf2674f757a2463eba-Paper.pdf | Against the 11-model blend |
| "Keep the first model simple and get the infrastructure right" | Google Rules of ML, Rule #4 https://developers.google.com/machine-learning/guides/rules-of-ml/ | The architecture is the priority |
| The prize-winning ensemble was not deployed because the "accuracy gains … did not seem to justify the engineering effort" | Netflix Prize (Netflix tech blog, via secondary sources) https://flowingdata.com/2012/04/17/why-1m-netflix-algorithm-never-went-to-production | Same situation as our blend |
| Models that score equally on held-out data can behave differently under stress | D'Amour et al. 2020, "Underspecification" https://arxiv.org/abs/2011.03395 | Why we stress-test, not only score |
| Random cross-validation underestimates error on structured data; use grouped or blocked splits | Roberts et al. 2017 | Time-based splits, held-out outlets, held-out district |

---

## 4. Candidates (simplest to most complex)

| ID | Model | What it is | Fitted parts | Libraries |
|---|---|---|---|---|
| M0a | Planning allowance / overall late rate | Lookup | 0 | pandas |
| M0b | Each outlet's median service / each outlet's late rate, shrunk toward the overall rate | Lookup tables | 2 tables | pandas |
| M1 | Statistical | Log-linear regression for service time; logistic regression for lateness, using planned slack, expected travel and calendar features. No simulation. | 2 | + scikit-learn |
| **M2** | **Route simulator alone** | Log-linear service model with outlet effects, plus travel = planned × 100/speed × 100/disruption × district noise. Delays carry from stop to stop. 1,000 simulated runs per route. | 1 | numpy, pandas |
| M3 | LightGBM without the simulator | Gradient-boosted trees on the planned features | 3 | + lightgbm |
| M4 | Pipeline B | M2 + LightGBM correction (2 service regressors, 2 lateness classifiers) | 1 + 4 | + lightgbm |
| M5 | Final blend (the current submission) | 0.4/0.3 × pipeline A (stage-1 LightGBM, its own simulator, LightGBM + XGBoost + CatBoost) + 0.6/0.7 × B | 2 simulators + 11 | + xgboost, catboost |
| **M2fix / M4fix** | M2 / M4 with the 3 robustness fixes from section 6.3 | | same | same |

The simulator (M2) is ranked as simpler than LightGBM (M3). It has 1 fitted part instead of 3, needs no ML library, trains in 2 s instead of 20 s, and every parameter has a physical meaning. Section 8.3 discusses what changes if this ordering is reversed.

---

## 5. Evidence A: accuracy and statistical significance

### 5.1 Design

- **2 original folds**, the same as in the submission's validation:
  - same season 2025: 2025-02-17 to 03-29, 4,986 stops
  - last 6 weeks before the test period: 2026-01-01 to 02-14, 5,461 stops
- **7 rolling origins**, each training on everything before the origin and testing on the next 4 weeks:
  - origins: 2024-10-01, 2025-01-01, 2025-04-07, 2025-06-02, 2025-08-04, 2025-10-06, 2025-12-01
  - **22,848 stops on 6,334 routes over 164 days**, covering monsoon, festival and dry periods
- **What was checked:** M4 reproduces the submission's own validation file exactly (log-loss 0.1518 / 0.1291, MAE 3.570 / 3.747).
- **Limits:**
  - M5 can only be scored on the 2 original folds, from saved predictions. Pipeline A needs CatBoost, which could not be installed on the evaluation machine.
  - M5's blend weights were chosen on those same 2 folds, so its scores are optimistic.

### 5.2 Accuracy

| Model | Service MAE, pooled 7 origins | MAE, fold 2025 | MAE, fold 2026 | Lateness log-loss, pooled 7 origins | Log-loss, fold 2025 | Log-loss, fold 2026 |
|---|---|---|---|---|---|---|
| M0a allowance / overall rate | 8.450 | 6.471 | 7.087 | 0.5295 | 0.5229 | 0.4076 |
| M0b outlet median / rate | 6.785 | 4.554 | 5.281 | 0.4050 | 0.3926 | 0.3062 |
| M1 statistical | 4.706 | 3.842 | 3.931 | 0.2031 | 0.2140 | 0.1728 |
| **M2 simulator** | 4.418 | 3.607 | 3.817 | **0.1474** | 0.1518 | 0.1302 |
| M3 LightGBM without simulator | 4.486 | 3.603 | 3.795 | 0.1607 | 0.1606 | 0.1368 |
| M4 pipeline B | **4.366** | 3.570 | 3.747 | 0.1482 | 0.1518 | 0.1291 |
| M5 final blend | – | **3.555** | **3.717** | – | **0.1512** | **0.1283** |

The pooled-origin MAE is higher than the fold MAE because the origins include festival and monsoon periods.

### 5.3 Key comparisons

**How to read the table:**
- **Difference** = loss of the more complex model minus loss of the simpler one. A **negative** value means the complex model is better.
- The 95% interval comes from resampling whole routes (route-cluster bootstrap).
- **p (Holm)** tests whether there is any difference. **p (TOST)** tests whether the difference is inside the practical margin; a small TOST p means "equivalent".

| Step up | Target | Data | Difference [95% interval] | p (Holm) | p (TOST) | Origins where complex is better | Decision |
|---|---|---|---|---|---|---|---|
| M1 → M2 | late | 7 origins | −0.0558 [−0.062, −0.050] | <1e-80 | 1 | 7/7 | **Accept**: the simulator earns its place |
| M2 → M3 | late | 7 origins | +0.0133 [+0.010, +0.016] | <1e-16 | 1 | 0/7 | Reject: LightGBM alone is **worse** |
| M2 → M4 | late | 7 origins | +0.0008 [−0.0008, +0.0023] | 0.32 | **0.004** | 2/7 | Reject: **equivalent** |
| M2 → M5 | late | 2 folds | −0.0013 [−0.0041, +0.0013] | 0.73 | 0.10 | – | Reject: not significant |
| M4 → M5 | late | 2 folds | −0.0007 [−0.0015, +0.0001] | 0.35 | <1e-4 | – | Reject: **equivalent** |
| M1 → M2 | service | 7 origins | −0.288 [−0.320, −0.255] | <1e-60 | 1 | 7/7 | **Accept** |
| M2 → M3 | service | 7 origins | +0.068 [+0.025, +0.111] | 0.002 | 0.07 | 1/7 | Reject: LightGBM alone is worse |
| M2 → M4 | service | 7 origins | −0.052 [−0.076, −0.026] | <1e-4 | **<1e-4** | **7/7** | Reject: significant but **below the 0.10 margin** |
| M2 → M5 | service | 2 folds | −0.077 [−0.103, −0.052] | <1e-4 | 0.04 | – | Reject: below the margin |
| M4 → M5 | service | 2 folds | −0.023 [−0.033, −0.014] | <1e-4 | <1e-4 | – | Reject: equivalent |

All 366 tests are in [`evidence/accuracy/results/pairwise_tests.csv`](evidence/accuracy/results/pairwise_tests.csv). The step-by-step model choices are in [`ladder_decisions.csv`](evidence/accuracy/results/ladder_decisions.csv).

### 5.4 What the accuracy evidence says

- **Lateness:** the simulator wins in **all 11 analyses**: every single origin, both original folds, and both pooled sets. The LightGBM correction and the blend add nothing measurable. LightGBM without the simulator is clearly worse.
- **Service time:** the simulator wins in 9 of 11 analyses. Pipeline B is **consistently** better, by 0.05 min, in 7 of 7 origins. The gain is real but too small to matter under the agreed margin.
- **The simulator's physics is the main source of accuracy.** Going from the statistical model to the simulator improves log-loss by 0.056. No model after it improves log-loss by more than 0.002, and LightGBM without the simulator is 0.013 worse.

### 5.5 Calibration and bias (earlier tests on the final blend)

These tests are in [`evidence/hypothesis_tests/`](evidence/hypothesis_tests/).

- **Calibration is good.**
  - Recalibration slope: 0.999 and 1.073.
  - Calibration intercept: p = 0.31 and 0.23 (no significant offset).
  - Spiegelhalter test: p = 0.06 and 0.47 (no significant miscalibration).
  - The one Hosmer–Lemeshow rejection (p = 0.005) is likely an artefact of how that test bins large samples.
- **Fresh service time is 0.4 min short on average.** The median-targeting (L1) objective sits below the mean when service times are skewed to the right. Report the median if the scoring metric is MAE, and the mean if it is RMSE.

---

## 6. Evidence B: real-world stress tests

**Setup:** train before 2025-10-01, test from 2025-10-01 to 2026-02-14 (16,306 stops), unless stated otherwise. Outlet and district lists come from the training data only, as they would in deployment.

**"A-lite"** stands in for the advanced pipeline A: it is pipeline A with CatBoost removed. On this split, M4 scores log-loss 0.1400 and MAE 4.06, and A-lite scores 0.1410 and 4.13.

### 6.1 Gates

**How to read the table:**
- **Δ** means degradation against the same stops scored under normal conditions. For cold start, the comparison is with the same stops scored by a model that had seen those outlets.
- A cell like "+0.045 / −13.6" shows the log-loss Δ, then the service bias in minutes.

| Gate | Threshold | M0b | M2 | M3 | M4 (B) | A-lite | **M2fix** | **M4fix** |
|---|---|---|---|---|---|---|---|---|
| **New outlets** (24 of 120 outlets held out, 3 draws): log-loss Δ / service bias | Δ ≤ 0.02 and \|bias\| ≤ 2 min | ❌ +0.12 / −4.8 | ❌ +0.045 / **−13.6** | ❌ +0.054 / +5.5 | ❌ +0.029 / **−11.8** | ✅ +0.004 / +0.2 | ✅ **+0.005 / −1.1** | ✅ +0.012 / −0.6 |
| **New district** (Kurunegala held out) | No crash, Δ ≤ 0.02 | ✅ runs | ❌ **crash** | ✅ runs (+0.035) | ❌ **crash** | ❌ **crash** (+0.136 if forced to run) | ✅ **+0.002** | ✅ +0.007 |
| **Edge cases** (outlet or district missing from master tables, missing road row, unknown vehicle, single stop, midnight) | No crash, no silent collapse | – | ❌ silent errors | – | ❌ 1 crash, 2 silent | ❌ **3 crashes**, 1 silent | ✅ with feature guards | ✅ with feature guards |
| **Road feed missing** (fallback model) | Δ ≤ 0.10 | – | ✅ +0.084 | ✅ +0.073 | ✅ +0.076 | ✅ +0.077 | ✅* | ✅ +0.076 |
| **Festival shift** (log-loss on ramp days ÷ normal; Avurudu / Dec–Jan) | ≤ 1.25 | ❌ 1.35 | ✅ **1.08 / 1.13** | ✅ 1.24 / 1.19 | ✅ 1.12 / 1.13 | ✅ 1.13 / 1.18 | ✅* | ✅ 1.12 |
| **Input noise** (speed ±10%, disruption ±5) | Δ log-loss ≤ 0.02 | – | ✅ | ✅ | ✅ +0.008 | ✅ +0.008 | ✅* | ✅* |

\* Inferred, not re-run on the fixed version. The fixes only change behaviour for unseen outlets and districts and for missing inputs. On normal data the fixed and unfixed models give practically identical results (section 6.3), so the unfixed result carries over.

### 6.2 Key numbers

**New outlets (stops at outlets the model never saw):**

| Model | Log-loss | Service MAE (min) | Service bias (min) |
|---|---|---|---|
| M4 (B), unfixed | 0.1934 | **11.9** | −11.8 |
| A-lite | 0.1705 | 6.73 | +0.2 |
| M4fix | 0.1768 | 6.07 | −0.6 |
| **M2fix** | **0.1697** (best) | **5.92** (best) | −1.1 |

The unfixed simulator has no intercept, so a new outlet gets about **1–3 minutes** of simulated service. That understated delay then carries down the route: seen stops after an unseen outlet degrade by +0.100 log-loss with M2, falling to +0.014 with M2fix.

**New district:**
- The original B crashes with a `KeyError`: there is no travel-noise data for that district.
- A-lite crashes with an `IndexError`. When forced to run, it degrades by **+0.136**.
- M2fix: 0.1374, a degradation of only +0.002.

**Road feed (M4 log-loss; full feed 0.1400):**

| What happens to the feed | Log-loss |
|---|---|
| Fallback model trained without the feed | **0.2159** (best option) |
| District historical average used instead | 0.2388 |
| Feed silently missing, treated as clear roads | 0.2662 (predictions biased low) |
| **Stale feed (yesterday's values)** | **0.3083** (worst) |

The day-to-day correlation of the disruption index is only about 0.1, so yesterday's values carry almost no information. **Never reuse yesterday's feed.**

**Festival periods:** the simulator alone degrades least on Avurudu ramp days (log-loss 0.1607, against 0.1693 for M4, 0.1733 for A-lite and 0.2027 for M3). Physical structure holds up better under change than the learned correction does.

**Monsoon:** log-loss is about 1.20× the dry-season value for every model. This follows the late rate (28% vs 14%), not any one model.

### 6.3 The three fixes

The code is in [`evidence/robustness/code/`](evidence/robustness/code/). All three fixes are cheap.

1. **Service model** (`simulator_fix.py`):
   - Add an intercept.
   - Add brand × dock-type effects.
   - Shrink each outlet's effect toward its group (empirical-Bayes ridge). An outlet with little history moves toward its brand × dock average.
   - A **new outlet gets the average for its brand × dock type**.
2. **New district** (`simulator_fix.py`): use the all-district hourly speed and the pooled travel-noise residuals, and log a warning.
3. **Missing inputs** (`features_b_fix.py`):
   - Whole feed down: use the **fallback model**.
   - Single district-date missing: use that district's training average and flag the row.
   - Outlet missing from `outlets.csv`: take the delivery window from the order row.
   - District missing from the speed table: use the all-district hourly speed.

**Cost on normal data (fold 2026):**

| Model | Log-loss | Service MAE |
|---|---|---|
| M2 | 0.1283 | 3.803 |
| M2fix | 0.1284 | 3.804 |
| M4 | 0.1291 | 3.7425 |
| M4fix | 0.1287 | 3.7428 |

The fixes make **no difference** to normal accuracy.

### 6.4 What the stress tests say

- **Before the fixes:** both the simple and the advanced pipelines fail, in *different* places. The simulator-based models underestimate new outlets and crash on a new district. Pipeline A crashes on missing master data and on a new district.
- **After the fixes:** the fixed simulator passes every gate. **It is the best model on new outlets and new districts**, and the least degraded in festival periods.
- **So the answer to "does this need an advanced model?" is no.** No real-world failure was found that an advanced model solves and the fixed simple model does not.

---

## 7. Evidence C: speed and cost

Measured on the full training set and the 5,014 test stops. The machine was shared with another job at the time, so treat the numbers as orders of magnitude.

| Model | Training | Inference, 1 day (≈135 stops) | Inference, 5,014 stops | Memory | Size on disk | Fitted parts | Libraries |
|---|---|---|---|---|---|---|---|
| M1 | 3.0 s | 0.07 s | 0.21 s | 12 MB | ~0 | 2 | numpy, pandas, scikit-learn |
| **M2 / M2fix** | **2.0 s** | **0.08 s** | 0.49 s (1.6 s at 1,000 runs) | 60–165 MB | 2.3 MB | **1** | **numpy, pandas** |
| M3 | 20 s | 0.08 s | 0.77 s | 7 MB | 5.2 MB | 3 | + lightgbm |
| M4 / M4fix | 33 s (1.3 min documented on a 4-thread laptop) | 0.13 s | 1.7–2.0 s | 69–172 MB | 9.6 MB | 5 | + lightgbm |
| A | 16.7 min (documented) | – | – | – | 23.8 MB | ~8 | + xgboost, catboost, scikit-learn |
| M5 blend | about 39 min in total (`train.py`, documented) | – | – | – | ~33 MB | 13 | all of the above |

Every model scores a full day in well under 1 second, so inference speed does not separate them. **What separates them is training time and maintenance burden:** 2 s with 2 libraries, against 39 minutes with 5 libraries.

---

## 8. Decision

### 8.1 Production setup

| Role | Model | Why |
|---|---|---|
| **Champion** (published to users) | **M2fix: the route simulator with the 3 fixes**, for both service time and P(late) | Wins under the pre-registered rule on both targets. Most robust on new outlets, new districts and festivals. Fastest and simplest. Every parameter is interpretable (speed, disruption, outlet effect, late penalty). |
| **Challenger** (scored every night, not published) | **M4fix: simulator + LightGBM correction** | Consistently 0.05 min better on service time. It is promoted only if (a) live data shows a gain above the margin for 4 or more weeks, or (b) the business lowers the service-time margin, for example because MAE is the contract metric. |
| **Fallback** | M2fix trained without road conditions | Used automatically when the road feed is missing |
| **Retired** | Pipeline A and the 11-model blend | No significant gain; 3 crash modes; 39-minute training; 3 extra libraries |

### 8.2 Production details for the simulator

- **Never output exactly 0 or 1.** With 1,000 runs, a stop can show 0 late runs. Use a smoothed estimate, P = (late runs + 0.5) / (runs + 1), and then clip it to [0.0005, 0.9995]. This keeps the probabilities calibrated.
- **Service-time output:** publish the simulated **median** for an MAE-type objective (what a dispatcher plans with) and the **mean** for cost or RMSE-type planning. The simulator produces both at no extra cost.
- **Fix the random seed** of the simulation for each run date, so the same inputs always give the same outputs, which makes audits possible.

### 8.3 How sensitive the decision is

| If… | Then… |
|---|---|
| LightGBM (M3) is treated as *simpler* than the simulator | **Lateness:** unchanged, simulator. **Service:** M4 beats M3 by 0.119 min (above the margin), so **M4 would win service time**. With grouping by day, that M4-vs-M3 result is no longer significant (p = 0.07). |
| The service margin is lowered to 0.05 min | M4's service gain (−0.052; interval −0.076 to −0.026) is at the boundary. Promote the challenger for service time only. |
| The stricter rule from the literature is used (the whole lower confidence bound must clear the margin) | The decision is the same, but more clearly: no step beyond M2 clears its margin. |
| Pipeline A could be retrained with CatBoost | A-lite already crashes on missing master data and degrades +0.136 on a new district. Adding CatBoost would not fix data-handling crashes. |

### 8.4 Datathon submission

**Do not change the submitted predictions.**
- The blend is not worse than any other model on any metric.
- The organisers have not disclosed the scoring metric.
- The submission has already been validated, and changing it a day before the deadline adds risk without expected gain.

This document is the **deployment** recommendation. The submission's README already says that pipeline B alone is the simpler deployment choice. This analysis goes one step further, to the fixed simulator, with statistical evidence for it.

---

## 9. Recommended architecture

### 9.1 Overview

```
                ┌────────────────────────────────────────────────────────────────────┐
  16:00 orders  │ 0. INGEST            planned routes, orders, master tables,        │
  close         │                      calendar, traffic table, road-disruption feed │
                └──────────────┬─────────────────────────────────────────────────────┘
                               ▼
                ┌────────────────────────────────────────────────────────────────────┐
                │ 1. DATA CONTRACT (Pandera schemas)                                 │
                │   • column types, time formats, 1:1 order↔leg join, no duplicates  │
                │   • unknown outlet / district / vehicle → flag + warn (not crash)  │
                │   • road feed: present & fresh for date? else feed_status=missing  │
                │   • stale feed is NEVER used (worse than none: 0.308 vs 0.216)     │
                └──────────────┬─────────────────────────────────────────────────────┘
                               ▼
                ┌────────────────────────────────────────────────────────────────────┐
                │ 2. FEATURE LAYER (features_b + guards)                             │
                │   • expected travel = planned × 100/speed × 100/disruption         │
                │   • missing district-date → district mean + flag                   │
                │   • outlet missing in master → window from the order row           │
                └──────────────┬─────────────────────────────────────────────────────┘
                               ▼
                ┌────────────────────────────────────────────────────────────────────┐
                │ 3. MODEL LAYER                                                     │
                │   CHAMPION  M2fix route simulator (1,000 runs, fixed seed)         │
                │     service: intercept + brand×dock + shrunk outlet effect + late  │
                │              penalty + route effect; new outlet → brand×dock mean  │
                │     travel:  physics × district noise; new district → pooled       │
                │     outputs: P(late), median/mean service, arrival mean & q10–q90  │
                │   FALLBACK  same, trained without road feed (auto when missing)    │
                │   CHALLENGER M4fix (sim + LightGBM), scored in shadow, not shown   │
                └──────────────┬─────────────────────────────────────────────────────┘
                               ▼
                ┌────────────────────────────────────────────────────────────────────┐
                │ 4. DECISION / BUSINESS-RULES LAYER  (owned by operations)          │
                │   • risk list: P(late) ≥ threshold (configurable, e.g. 0.30)       │
                │   • loader allowance: 80th-percentile service time                 │
                │   • store manager: arrival window = simulated q10–q90              │
                │   • hard bounds: service ∈ [1, 480] min; P ∈ [0.0005, 0.9995]      │
                │   • flags shown: new outlet, feed missing, imputed values          │
                │   • dispatcher override + reason code                              │
                └──────────────┬─────────────────────────────────────────────────────┘
                               ▼
                ┌────────────────────────────────────────────────────────────────────┐
                │ 5. OUTPUT + AUDIT LOG                                              │
                │   per stop: model version, input hash, feed status, raw            │
                │   prediction, rule adjustments, override, final value              │
                └────────────────────────────────────────────────────────────────────┘

   MLOps around it:
   ┌──────────────┐   ┌──────────────────┐   ┌────────────────────┐   ┌─────────────────┐
   │ Docker image │──►│ MLflow registry  │──►│ Scheduler          │──►│ Monitoring      │
   │ pinned deps  │   │ @champion        │   │ 16:00 score        │   │ nightly: drift  │
   │ + lock file  │   │ @challenger      │   │ 06:00 re-score     │   │ weekly: actuals │
   │ native model │   │ @fallback        │   │ (road feed)        │   │ → retrain/alert │
   │ files + JSON │   │ 1-step rollback  │   │ weekly/monthly     │   └─────────────────┘
   └──────────────┘   └──────────────────┘   │ retrain            │
                                             └────────────────────┘
```

### 9.2 Components

| Layer | Component | Recommended tool | Why | Cost |
|---|---|---|---|---|
| Packaging | One container per release | Docker, `python:3.12-slim`, lock file (uv or pip-tools) | The current pickles already fail to load on other Python versions | $0 |
| Model format | Simulator parameters as **plain arrays and JSON** (coefficients, speed table, residual pools); challenger LightGBM as **native text** | numpy `.npz` + JSON manifest | No pickle: portable, safe to load, easy to diff | $0 |
| Registry | Versions, `@champion` / `@challenger` / `@fallback` aliases, record of which data trained each model | MLflow, with SQLite or Postgres and file storage | Rollback by moving an alias | $0–5/month |
| Scheduling | Nightly scoring, morning re-score with the feed, retraining | Cloud Run jobs, Azure Container Apps jobs, AWS Batch, or cron on an existing server | Small batch work | $0–3/month |
| Validation | Input schemas and freshness checks | Pandera | Fail safe and route to the fallback, instead of crashing | $0 |
| Monitoring | Input and prediction drift; error estimates before actuals arrive; actual log-loss, Brier, MAE and on-time % weekly | Evidently; NannyML (CBPE for P(late), DLE for service time); a weekly script | Early warning plus ground truth | $0 |
| Alerts | Feed missing, new entities, drift, job failure | Email or Teams webhook | A person looks at the problem | $0 |
| CI | Unit tests, a reload-and-score test in a clean container, and the stress tests from section 6 as **regression tests** | GitHub Actions | Stops a broken model from being released | Free tier |

**Total running cost:** under **$10 a month**. For comparison, commercial route-planning products cost about $500–1,400 a month at this volume (third-party pricing). They are trained on other companies' data, so they would not know this company's outlets, chilled handling or payday and festival effects.

**Not recommended:** Kubeflow, SageMaker Pipelines or Vertex Pipelines; real-time serving; deep learning, graph neural networks or transformers. A nightly batch of about 139 stops does not need them, and models of that kind need millions of trips.

### 9.3 Operating policies

| Situation | Automatic behaviour | Who is told |
|---|---|---|
| Road feed missing for the whole day | Score with the fallback model and set `feed_status=missing` | Dispatcher (banner), ML owner |
| Road feed missing for some district-dates | Use the district training average and flag those stops | Shown as a flag on the stop |
| Road feed stale (yesterday's values) | **Treat as missing**: never use it | ML owner |
| New outlet | Brand × dock-type average plus a "new outlet" flag. The outlet's own effect builds up automatically at the next retraining. | Dispatcher (flag) |
| New district | All-district speed and pooled noise, plus a flag and an alert | ML owner: add it to the traffic table |
| Outlet missing from master data | Use the delivery window from the order row, plus a flag and an alert | Master-data owner |
| Model job fails | Re-run. If it fails again, publish the previous day's model output with planning allowances, and alert. | ML owner |
| Weekly log-loss above 1.25× the baseline, or service bias above 1 min for any brand | Retrain now and compare against the champion on the last 4 weeks | ML owner |

### 9.4 Retraining and promotion

| Item | Policy |
|---|---|
| **Schedule** | Retrain the champion **monthly** (2 seconds), plus **after any drift alert** |
| **When requirements change** (new KPI, new depot, new brand) | Only the simulator's service regression and tables are refitted. There are no hyperparameters to tune. |
| **Promotion gate, any new model** | Must pass the section 3 rule against the current champion on the **last 8 weeks**, and the section 6 stress tests in CI. Then 2–4 weeks of shadow scoring before switching the alias. |
| **Rollback** | Move `@champion` back to the previous version: one step, no redeployment |

### 9.5 Where rules and ML meet

| What | Owned by | Changes how often | Reason |
|---|---|---|---|
| Physical structure (travel = planned × speed × disruption, delays carrying forward, waiting for the window) | The simulator: **rules learned from data** | Rarely | Stable physics; it is what holds up under festival shift |
| Outlet, brand and calendar effects, noise distributions | **ML / statistics** (fitted monthly) | Monthly | They drift |
| Risk thresholds, allowances, promised arrival windows, overrides | **Business rules** (operations) | Whenever the business decides | Policy decisions, not predictions. DoorDash, Uber and Instacart keep prediction and decision separate in the same way. |

---

## 10. Alignment with industry practice

| Industry practice | Source | Our design |
|---|---|---|
| Uber's ETA system: a physics or routing base, with ML correcting the residual. A deep model added only about 3% over XGBoost. | https://www.uber.com/en-CA/blog/deepeta-how-uber-predicts-arrival-times/ ; https://arxiv.org/abs/2206.02127 | Simulator as the base; ML correction kept as the challenger because it added only 0.05 min |
| Tesco predicted store unloading time with "a simple regression" on top of a bought route planner | https://fastdatascience.com/vehicle-unloading-times/ | Log-linear service model inside the simulator |
| DoorDash and Instacart: probabilistic predictions, with a separate decision layer or quantiles choosing the buffer | DoorDash and Instacart engineering blogs (from search snippets) | P(late) and quantiles, with thresholds owned by operations |
| UPS ORION: field rules from drivers were essential; 10 years of development | https://pubsonline.informs.org/do/10.1287/orms.2016.03.10/full/ | Business-rules layer, dispatcher overrides, "beat the model" pilot |
| Google MLOps level 1 and Microsoft level 2–3 are the right maturity for small batch jobs | https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning ; https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/mlops-maturity-model | Container, registry, scheduler, monitoring. No platform. |
| Champion/challenger with shadow scoring; rollback and fallback paths | https://docs.aws.amazon.com/prescriptive-guidance/latest/mlops-checklist/continuous-deployment.html | Section 9.4 |

---

## 11. Limitations

1. **Pipeline A was not retrained.** CatBoost could not be installed on the evaluation machine, so the blend (M5) was judged only from saved predictions on 2 folds, using weights chosen on those same folds. Its robustness was judged with "A-lite", which has no CatBoost.
2. **The order of complexity matters for service time** (section 8.3). The lateness decision does not depend on it.
3. **The margins are a business judgement.** If service MAE is a contract KPI with a cost per minute, the margin should be recomputed from that cost.
4. **Timings were measured once on a shared machine.** Treat them as orders of magnitude.
5. **The fixes are prototypes** in [`evidence/robustness/code/`](evidence/robustness/code/), not merged into the package. The evaluation scripts contain absolute scratchpad paths, so adjust them before re-running.
6. **Not yet tested:**
   - a shared day-and-district noise term (correlated delays on bad-traffic days)
   - more weight on the simulator at new outlets inside M4fix
   - conformal arrival-time intervals
   - GPBoost or LightGBMLSS
7. **Third-party claims:** vendor prices, DoorDash and Instacart figures, and the exact Netflix quote come from secondary sources.

---

## 12. Roadmap

| Step | Work | Effort | Result |
|---|---|---|---|
| 1 | Merge the 3 fixes (`simulator_fix.py`, `features_b_fix.py`) into `src/`; add P smoothing | 0.5 day | No crashes, correct handling of new outlets |
| 2 | Export the simulator to npz + JSON; Docker image; reload test in CI | 1 day | Portable, safe models |
| 3 | Pandera contract and automatic fallback; stale feed treated as missing | 0.5 day | Low downtime |
| 4 | MLflow registry with champion, challenger and fallback; nightly shadow scoring of M4fix | 1 day | One-step rollback; live evidence for promotion |
| 5 | Weekly actuals report plus Evidently drift alerts; monthly retraining job | 1 day | Drift is caught |
| 6 | Business-rules layer: thresholds, P80 allowance, q10–q90 window, overrides, audit log | 2 days, with operations | Dispatchers and store managers can act on it |
| 7 | Experiments: day×district noise term, conformal intervals, GPBoost | Optional | Possible further gains, evaluated under the same rule |

---

## 13. Reproducing the evidence

| Evidence | Files |
|---|---|
| Earlier hypothesis tests on the submitted blend | [`evidence/hypothesis_tests/`](evidence/hypothesis_tests/) (`t1_hypothesis.py`, results CSVs) |
| Accuracy ladder, significance tests, speed | [`evidence/accuracy/code/`](evidence/accuracy/code/) → [`evidence/accuracy/results/`](evidence/accuracy/results/) |
| Stress tests and fixes | [`evidence/robustness/code/`](evidence/robustness/code/) → [`evidence/robustness/results/`](evidence/robustness/results/) |
| Environment | Python 3.13: pandas 2.3, numpy 2.2, lightgbm 4.7, xgboost 3.0, scikit-learn 1.7, statsmodels 0.14. Data read from `Xception_Datathon/data`; the package is imported read-only. |
