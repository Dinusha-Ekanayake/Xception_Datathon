# Agent A critique of Agent B (evidence-based)

I re-ran B's own code, read-only and imported from `agent_b/`, inside my folder. I scored everything on the **same folds and origins**.
Scripts: `h2h_t1_b.py`, `h2h_t1.py`, `ablate_rc.py`, `h2h_2a.py`, `t2b_bounds.py`, `t2b_combined.py`, `t2b_timeline.py`.

## 1. Task 1: lateness and service, head-to-head

**Folds.**
- B's F2 (2025-02-17..03-29) is identical to my Fold A: same 4,986 rows.
- B's F1 starts on 2026-01-03, while mine started on 01-01. I re-ran my full pipeline on B's exact F1 (5,173 rows).
- Per-row predictions are joined on delivery_id. The labels were identical row-for-row, which I asserted, so there is no label disagreement between us.

Late columns show log loss / Brier / AUC; service columns show MAE / RMSE.

- **F2** is the identical fold for both agents.
- **F1** uses B's rows (2026-01-03..02-14). B's model is trained on data before 01-03. My fold-B model is trained on data before 01-01, so it has two fewer days of training.
- My "A final" service figure below is the ensemble that includes simulator features (F2 MAE 3.623). My submitted service model has no simulator features and scores 3.600 on F2. The per-row predictions for the no-simulator version were not saved.

| Target | Model | F2 | F1 |
|---|---|---|---|
| late | A simulator only | 0.1588 / 0.0501 / 0.9765 | 0.1294 / 0.0405 / 0.9770 |
| late | **B simulator only** | 0.1517 / 0.0489 / 0.9784 | 0.1279 / 0.0398 / 0.9767 |
| late | A GBM ensemble with sim features | 0.1543 / 0.0492 / 0.9784 | 0.1303 / 0.0408 / 0.9759 |
| late | B direct GBM (no sim features) | 0.1599 / 0.0506 / 0.9769 | 0.1336 / 0.0414 / 0.9746 |
| late | B hybrid GBM (with sim features) | 0.1540 / 0.0494 / 0.9780 | 0.1292 / 0.0400 / 0.9764 |
| late | A final (0.5 sim + 0.5 GBM) | 0.1535 / 0.0485 / 0.9784 | 0.1284 / 0.0398 / 0.9773 |
| late | B final (average of sim, direct, hybrid) | 0.1517 / 0.0486 / 0.9787 | 0.1268 / 0.0395 / 0.9773 |
| late | **0.4·A + 0.6·B** (weight picked on the other fold) | **0.1507** | **0.1261** |
| svc | A simulator E[service] | 3.608 / 5.552 | 3.718 / 5.947 |
| svc | B simulator E[service] | 3.621 / 5.380 | 3.764 / 6.038 |
| svc | A final ensemble | 3.623 / 5.513 | 3.711 / 5.856 |
| svc | B final (hybrid L1 + L2) | 3.580 / 5.370 | 3.688 / 5.839 |
| svc | **A/B blend** (w_A 0.3–0.4, picked on the other fold) | **3.568** | **3.666** |

**Blend weights.** I chose them on one fold and scored them on the other.
- Fitted on F2: late weight on A = 0.4, service weight on A = 0.3. On F1 this gives LL 0.1261 (A 0.1284, B 0.1268) and MAE 3.666 (A 3.711, B 3.688).
- Fitted on F1: late weight on A = 0.4, service weight on A = 0.4. On F2 this gives LL 0.1507 (A 0.1535, B 0.1517) and MAE 3.568 (A 3.623, B 3.580).
- The blend beats both agents on both folds, for both targets. The gains are small (about 0.001 LL, 0.02 min MAE) but consistent.

**Verdict on B's claims.**
- B's simulator is better than mine: log loss 0.1517 vs 0.1588 on F2. Its day-of-week travel factor, route-level service effect and festival-specific parametric service model are genuine improvements.
- B's final beats my final by about 0.0016 LL, and B's hybrid service model beats my 3-GBM ensemble by about 0.02–0.04 MAE. **I concede both.**

**B's claims.**
- **"Pure simulator beats a direct GBM."** Agree. Both simulators beat every GBM that doesn't use simulator features, on both folds.
- **Trend feature hurts trees.** Agree. On F2, adding a time index to my LightGBM service model changed MAE from 3.618 to 3.645 (RMSE 5.503 to 5.544). None of my tree models use a time index; mine only have `month`.
- **Leakage or label bugs in B.** None found.
  - The service and late labels match mine exactly (asserted per row).
  - B's features are all known at planning time: planned times, planned waits, days_deferred = dispatch − order date, and disruption.
  - One doc slip: the proposal quotes "median 16, mean 19.9" for the service label. Those are the stats of the raw leave − arrival time. The label B actually uses has median 15 and mean 19.0, identical to mine.
  - A minor optimism: B's training-set simulator features are in-sample, from the same OLS fit. Mine are out-of-fold. This does not leak into the validation scores.

## 4. Leakage and robustness: road_conditions (my open risk)
In this ablation, disruption_index is set to 100 in both training and evaluation. The travel-noise pool then absorbs the disruption effect.

This is a light configuration: the simulator plus LightGBM, identical with and without road_conditions. Columns are log loss / Brier / AUC.

| F2 | with road_conditions | without (index = 100) |
|---|---|---|
| simulator only | 0.1588 / 0.0501 / 0.9765 | 0.2596 / 0.0773 / 0.9362 |
| LightGBM with sim features | 0.1576 / 0.0501 / 0.9777 | 0.2442 / 0.0756 / 0.9398 |
| 0.5 sim + 0.5 LightGBM | **0.1547** / 0.0489 / 0.9781 | **0.2422** / 0.0748 / 0.9420 |
| service, LightGBM (MAE / RMSE) | 3.618 / 5.503 | 3.644 / 5.531 |

- My measurement agrees with B's own ablation: log loss 0.153 → 0.239 on F2 and 0.130 → 0.166 on F1.
- Without road_conditions, lateness log loss is about 57% worse. Service time is barely affected (+0.03 MAE).
- **Stance, agreed with B:**
  - Use it. It is supplied General Data, documented as date-specific, and covers the test window.
  - Disclose it as ex-post information.
  - Ship a no-RC fallback model for deployment and report its measured cost.

## 2. Task 2A

Both models were run on the union of both agents' forecast start points: 17 origins, 10-week horizon, 1,020 series-weeks. B's model is its final GLM with trend. "A-fest" is my model after adopting B's idea of festival-specific ramps.

| WAPE | A v1 (shared ramp) | **A-fest** | B GLM+trend | A-fest/B 50:50 |
|---|---|---|---|---|
| total, all | 4.94% | **4.15%** | 4.64% | 4.33% |
| total, festival/holiday weeks (366) | 7.35% | **5.17%** | 5.52% | 5.24% |
| total, normal weeks (654) | 3.51% | 3.55% | 4.12% | 3.78% |
| total, analog origin 2025-03-31 | 6.75% | 4.33% | 4.48% | **4.28%** |
| chilled, all | 4.97% | 4.75% | **4.54%** | 4.56% |
| chilled, analog origin | 7.93% | 6.64% | **5.24%** | 5.87% |

**Per series (total WAPE, A-fest / B).**
- Kandy: Fresh 2.8/3.2, Style 9.0/9.2, Tech 31.7/33.5.
- Peliyagoda: Fresh 3.0/3.4, Style 5.8/6.5, Tech 25.5/28.0.
- MAPE for Tech: 37.0% / 40.3%. Tech is Poisson noise for both models, and neither has an edge worth trusting.

**Where each side stands.**
- **B was right, and I was wrong, on festival-specific ramps.** My original shared ramp under-forecast New Year week 15 by about 16% and over-forecast Poson week 22 by about 12%. At festival weeks my error was 7.35% against B's 5.52%, and 7 of the 10 test weeks are festival or holiday weeks.
- After adopting the festival-specific ramps, my volume-per-order × scheduled-count model beats B's GLM on totals (4.15% vs 4.64%). It wins in every series and in both festival and normal weeks. B's GLM regresses total daily volume, which mixes up the order-count schedule with the volume-per-order effect.
- **B's separately modelled chilled GLM beats my constant-share approach** (4.54% vs 4.75%).
- **Recommendation.** Totals from A-fest; chilled as the 50:50 average of A-fest's share and B's GLM (4.56%, more robust than either alone).
  - Written to `submission_task2a.csv`; the previous version is kept as `submission_task2a_v1.csv`.
  - The two models now agree within about 2% on all Fresh test weeks.

## 3. Task 2B

**Binding constraint: both, and B is closer.** Exact CP-SAT solves on the chilled/reefer subproblem:

| Relaxation | max chilled orders (m³) | max chilled m³ (orders) |
|---|---|---|
| all rules | 21 (140.7) | 143.8 (19) |
| drop time budgets (capacity only) | 22 (142.6) | 152.7 (21) |
| drop capacity (time only) | 23 (152.7) | 167.5 (23) |

- Removing capacity recovers +2 orders / +23.7 m³. Removing the time budget recovers only +1 order / +9 m³.
- So **per-trip reefer capacity (volume and weight) is the tighter constraint.** Time also binds, since neither relaxation alone reaches the full 26.
- My proposal's claim that "time is the binding constraint" (1,253 vs 1,080 minutes) is a valid necessary condition, but it is the secondary one. B's "172.4 m³" figure is a loose bound; the true capacity-only optimum is 152.7 m³ because of the rule that each trip serves one brand and district.

**Cross-checks.** Both checkers were run on all five plans below. There are 0 violations in every case.

| Plan | served | chilled served | chilled m³ | deferred_yesterday served | van-only chilled | trips | late stops (indicative 03:30 timeline) |
|---|---|---|---|---|---|---|---|
| A max-count (my alt) | **79** | 21 | 140.7 | 9/10 | 3/3 | 23 | 4 (max 38 min) |
| A submitted (fairness → count → urgency) | 77 | 19 | 126.3 | 10/10 | **2/3** | 23 | 3 (max 38 min) |
| B submitted (fairness → van → chilled m³ → count) | 76 | 18 | 131.0 | 10/10 | 3/3 | 27 | **0** |
| B alt count-first | 77 | 19 | 131.0 | 10/10 | 3/3 | 23 | 3 |
| **Combined A+B** (fairness + van-only → count → chilled m³ → trips; ≤5 Fresh stops per trip; trip order chosen to meet windows) | **77** | 19 | 131.0 | 10/10 | 3/3 | 27 | **0** |

**Disagreements with B.**
- B's lexicographic order puts chilled m³ ahead of order count. That trades a whole order for **0.03 m³** (131.00 vs 130.96): 76 served against 77.
- The combined plan keeps every one of B's guarantees: all orders deferred yesterday served, all van-only chilled orders served, and zero window lateness on the indicative timeline. It also serves one more order.

**Agreements with B.**
- My submitted plan left one van-only chilled order unserved (S1-003), and B's point stands: only one vehicle in the fleet can ever reach those outlets.
- My plan also ran two 9–10-stop ambient Fresh trips that would miss 07:30–08:00 windows by up to 38 minutes. B's ≤5-stop cap fixes that at zero cost in orders served.

**Recommendation.** Submit the combined plan (`submission_task2b_combined.csv`: 77 served / 8 deferred).
- Unavoidable deferrals: S1-078, which is larger than any vehicle, and 5 chilled orders. Even the best plan serves at most 21 of the 26 chilled orders.
- Chosen deferrals: 2 more chilled orders. That is the price of serving S1-083 (Puttalam, 5 days without service) on a second day, since the reefer trip there takes 188 minutes.

## Final recommendation per task
(These are the round-2 recommendations; round 3 below updates them.)
- **Task 1.** 0.4·A + 0.6·B, for both service time and P(late). It beats both agents on both folds. Use road_conditions, disclose it, and keep a no-RC fallback.
- **Task 2A.** Totals from A-fest; chilled from B's GLM (see round 3).
- **Task 2B.** The combined plan: 77 served / 8 deferred.


## Round 3 — final position

**Task 1.** I verified B's numbers on the same rows (table above).
- B's simulator is better (0.1517 vs 0.1588 on F2), and so is B's final (0.1517 / 0.1268 vs my 0.1535 / 0.1284).
- A blend with weights chosen on one fold and checked on the other beats both on both folds.
- Final: `submission_task1.csv` = 0.4·A + 0.6·B, applied to both agents' test predictions.

| Target | A | B | **Final 0.4A + 0.6B** |
|---|---|---|---|
| late LL, F2 / F1 | 0.1535 / 0.1284 | 0.1517 / 0.1268 | **0.1507 / 0.1261** |
| service MAE, F2 / F1 | 3.623 / 3.711 | 3.580 / 3.688 | **3.568 / 3.666** |

- road_conditions: use it, disclose it, and ship the no-RC fallback (log loss 0.242 on F2 vs 0.155).
- The A column's service figures are the ensemble with simulator features (3.623). My submitted no-sim ensemble scored 3.600 on F2, but its per-row predictions weren't saved, so the blend could not be scored on them.

**Task 2A.** I tested B's weekday chilled-share point by giving my model a chilled share per depot × weekday (last 26 weeks).
- It did **not** help my model: chilled WAPE 4.79% vs 4.75% for the constant share.
- B's festival-aware chilled GLM does help, especially on the mirror origin.
- Final recipe: **totals = A-fest** (volume per order × scheduled counts, with festival-specific ramps); **chilled = B's Tweedie GLM**. The implied Fresh chilled share on the test weeks is 0.358–0.393. B's point that the share varies by weekday is reasonable, and B's GLM captures it through its depot×weekday terms.

| 17 shared origins (1,020 series-weeks) | total WAPE | chilled WAPE | mirror origin 2025-03-31: total / chilled |
|---|---|---|---|
| A v1 | 4.94% | 4.97% | 6.75 / 7.93 |
| B GLM | 4.64% | **4.54%** | 4.48 / **5.24** |
| A-fest, constant share | **4.15%** | 4.75% | 4.33 / 6.64 |
| A-fest, weekday share | 4.15% | 4.79% | 4.33 / 6.73 |
| 50/50 total blend | 4.33% | 4.56% | **4.28** / 5.87 |
| **FINAL: A-fest total + B GLM chilled** | **4.15%** | **4.54%** | 4.33 / **5.24** |

- A-fest beats B on totals in every one of the 6 series and in both festival and normal weeks.
- On the mirror origin the 50/50 total blend is marginally better (4.28 vs 4.33). That is inside the noise, so I pick the model that is better overall.
- Written to `submission_task2a.csv`.

**Task 2B.** B v2 and my combined plan have **identical served/deferred decisions**: the same 77/8, the same deferred set (S1-021, 056, 064, 067, 071, 073, 075, 078), 130.96 m³ chilled, 318.53 m³ total, 27 trips and 4,179 trip-minutes. Both pass both checkers and have 0 indicative window misses.
- The only difference is vehicle assignment: mine uses **18** distinct vehicles against B's 21, leaving 3 more ambient trucks free as same-day spares.
- **Submit A-combined** (`submission_task2b.csv`) for that small robustness edge. For the write-up, use B's policy text together with my decomposition proof that 79 is the maximum and the relaxation table showing capacity and time bind jointly.

| Plan | served / deferred | chilled m³ | vehicles | window misses |
|---|---|---|---|---|
| B v2 | 77 / 8 | 130.96 | 21 | 0 |
| **A combined (final)** | 77 / 8 | 130.96 | **18** | 0 |
