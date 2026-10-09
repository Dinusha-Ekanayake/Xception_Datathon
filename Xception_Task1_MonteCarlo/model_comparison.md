# Task 1: How Our Model Compares

We compared our model (`task1_mc_model.joblib`) with three alternatives:

1. **Statistical baseline.** For each outlet, predict its historical late rate and its median service time. No machine learning.
2. **Single LightGBM.** One LightGBM model for lateness and one for service time, using the same input features as our model.
3. **Monte Carlo + ML (ours).** A route simulator that replays each route 100 times, followed by a LightGBM model that corrects the simulator's answers.
4. **2-pipeline blend.** Our earlier, more complex model: two full pipelines blended together, built with LightGBM, XGBoost and CatBoost.

## How the test was done

- **The same deliveries for every model:** 5,173 deliveries from 3 January to 14 February 2026, of which 678 were actually late.
- **No model saw these deliveries during training.** Models 1–3 learned from data up to 2 January 2026. Model 4 learned from data up to 31 December 2025.
- **This is the last period before the real test set** (16 February to 28 March 2026), so it is the closest check we have.
- **All measures are in plain units:** minutes, percentages and counts of deliveries.
- **"Flagged as late" means** the predicted probability is 50% or more.

## 1. Service time: how close are the predictions?

| Model | Average error | Within ±5 min | Within ±10 min |
|---|---|---|---|
| Statistical baseline | 5.2 min | 69% | 90% |
| Single LightGBM | 3.9 min | 76% | 94% |
| **Monte Carlo + ML (ours)** | **3.8 min** | **77%** | **94%** |
| 2-pipeline blend | 3.7 min | 78% | 94% |

**Average error by brand, in minutes:**

| Model | Fresh | Style | Tech |
|---|---|---|---|
| Statistical baseline | 4.7 | 13.6 | 21.5 |
| Single LightGBM | 3.4 | 10.7 | 16.3 |
| **Monte Carlo + ML (ours)** | **3.4** | **10.3** | **15.5** |
| 2-pipeline blend | 3.3 | 9.9 | 13.4 |

## 2. Lateness: does it catch the late deliveries?

There were 678 late deliveries in the test period.

| Model | Correct late/on-time call | Late deliveries caught | Late deliveries missed | False alarms | Predicted number of late deliveries |
|---|---|---|---|---|---|
| Statistical baseline | 85.8% | 312 of 678 (46%) | 366 | 368 of 680 flags (54%) | 1,033 |
| Single LightGBM | 94.4% | 493 of 678 (73%) | 185 | 104 of 597 flags (17%) | 655 |
| **Monte Carlo + ML (ours)** | **94.4%** | **481 of 678 (71%)** | **197** | **91 of 572 flags (16%)** | **649** |
| 2-pipeline blend | 94.6% | 489 of 678 (72%) | 189 | 89 of 578 flags (15%) | 667 |

"Predicted number of late deliveries" is the sum of the predicted probabilities. It shows whether a model's overall level is right; the true number is 678.

## 3. Practical cost: what does it take to run?

| Model | Trained models | Libraries | File size | Time to predict all 5,014 test orders | Time to train |
|---|---|---|---|---|---|
| Statistical baseline | 0 (2 lookup tables) | pandas | < 0.1 MB | < 0.1 s | < 1 s |
| Single LightGBM | 2 | LightGBM | 3.7 MB | 0.1 s | 0.3 min |
| **Monte Carlo + ML (ours)** | **6** | **LightGBM** | **2.9 MB** | **2.7 s** | **3–4 min** |
| 2-pipeline blend | 11 or more | LightGBM + XGBoost + CatBoost | 33.4 MB | 5.9–8.4 s | 21–43 min |

How these were measured:
- Prediction time for the blend was measured twice on the same machine; the range shows both runs.
- The blend's training time is the range reported in its own README.
- Both of our models' file sizes use the same joblib compression.

## 4. What the results say

- **The baseline is clearly not enough.** Its service error is 5.2 min. It catches fewer than half of the late deliveries, and more than half of its late flags are false alarms. Predicting from history alone ignores the day's plan, traffic and road conditions.
- **Our model beats the single LightGBM on most measures:**
  - Lower service error overall and for every brand (Tech 15.5 vs 16.3 min).
  - More predictions within ±5 min.
  - **13 fewer false alarms** (91 vs 104).
  - It catches 12 fewer late deliveries (481 vs 493). Its late flags are more selective: fewer flags in total, and more of them correct.
- **The 2-pipeline blend is the most accurate model, by a small margin:**
  - Service time: 0.14 min better on average, about 8 seconds per delivery.
  - Lateness: 0.2 percentage points better at the late/on-time call, about 10 deliveries out of 5,173.
  - Late deliveries: it catches 8 more, with 2 fewer false alarms.

## 5. Why we chose our model, even though the blend scores slightly higher

**1. The accuracy gap is very small.**
- The blend is about 8 seconds per delivery more accurate on service time and makes about 10 more correct late/on-time calls out of 5,173.
- A dispatcher would not plan any differently because of an 8-second difference in unloading time.
- Both models flag about the same set of risky stops (572 vs 578 flags) with almost the same false-alarm rate (16% vs 15%).
- **Hypothesis tests confirm this** (see `significance_test.md`, paired tests resampled by day):
  - On lateness, the blend's advantage is **not statistically significant** (late/on-time correct p = 0.24; late deliveries caught p = 0.18).
  - On service time, the 0.14-min advantage is statistically detectable but **practically equivalent**: the 90% CI of 0.08–0.20 min lies entirely inside a ±1-min margin, which is the resolution the data is recorded at.

**2. Our model is much simpler and cheaper.**

| Our model compared with the blend | Ours | Blend | Difference |
|---|---|---|---|
| Trained models | 6 | 11 or more | about half as many |
| Libraries | 1 | 3 | two fewer dependencies |
| File size | 2.9 MB | 33.4 MB | 11× smaller |
| Prediction time | 2.7 s | 5.9–8.4 s | 2–3× faster |
| Training time | 3–4 min | 21–43 min | about 7–10× faster |

Faster training makes the monthly retraining in our deployment plan cheap. It also makes it practical to retrain again whenever accuracy starts to drift.

**3. Our model is easier to deploy and maintain. We saw this directly while running this comparison.**
- The blend would not load in our standard Python environment.
- It needs Python 3.12 with one exact XGBoost version (3.2.0) plus CatBoost. Its saved XGBoost models failed with a format error under XGBoost 2.1.
- We had to build a separate environment just to run it.
- Our model needs only LightGBM and loads anywhere in under 0.1 s.
- In production, every extra library is one more thing that can break during an upgrade.

**4. Our model explains itself and supports "what-if" planning.**
- Our model is a single simulator that follows the real sequence of events on a route: the vehicle leaves the depot, drives, waits for the window, unloads, and drives to the next stop.
- A planner can therefore ask, for example:
  - "What if this route left 15 minutes earlier?"
  - "What if we swap stops 3 and 4?"
  - "What if a road in Gampaha is disrupted?"
- Each answer comes from re-running the simulation, which takes under 0.1 s for one route.
- The single LightGBM cannot answer these questions; it can only score a plan.
- In the blend, the same questions pass through two pipelines and a weighted average, which makes the reasons behind a prediction much harder to explain to a dispatcher.

**5. It beats the plain machine-learning option on the measures that matter to a dispatcher.**
- Compared with the single LightGBM, our model has lower service error for every brand and 13 fewer false alarms.
- A false alarm means a dispatcher re-plans a route that did not need it, so fewer false alarms means less wasted effort and more trust in the warnings.

**6. Its probabilities can be trusted.**
- Our model predicts 649 late deliveries in total against 678 actual, with no extra calibration step.
- Within each probability range, the actual late rate matches the prediction. For example, predictions of about 0.5 were late 55% of the time, and predictions of about 0.99 were late 99% of the time (see `calibration_holdout.csv`).
- A planner can read "70% chance of being late" literally.

### Summary
The blend is the most accurate model, but only by seconds and a handful of deliveries. Our Monte Carlo + ML model gives nearly the same accuracy with:
- half the trained models;
- one library instead of three;
- an 11× smaller file;
- 2–3× faster predictions;
- 7–10× faster training.

It is also the only option here that can explain its predictions step by step and test "what-if" plans. For a system that dispatchers use every night, we judged that trade-off worth making.

---

Files: `compare_models.py` reproduces every number in this document. Results are saved in `comparison_accuracy.csv`, `comparison_by_brand.csv`, `comparison_practical.csv` and `comparison_results.json`.
