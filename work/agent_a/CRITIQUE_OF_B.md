# Agent A critique of Agent B (evidence-based)

I re-ran B's own code, read-only and imported from `agent_b/`, inside my folder. I scored everything on the **same folds and origins**.
Scripts: `h2h_t1_b.py`, `h2h_t1.py`, `ablate_rc.py`, `h2h_2a.py`, `t2b_bounds.py`, `t2b_combined.py`, `t2b_timeline.py`.

## 1. Task 1: lateness and service, head-to-head

**Folds.**
- B's F2 (2025-02-17..03-29) is identical to my Fold A: same 4,986 rows.
- B's F1 starts on 2026-01-03, while mine started on 01-01. I re-ran my full pipeline on B's exact F1 (5,173 rows).
- Per-row predictions are joined on delivery_id. The labels were identical row-for-row, which I asserted, so there is no label disagreement between us.

__T1_TABLE__

**B's claims.**
- **"Pure simulator beats a direct GBM."** Agree. Both simulators beat every GBM that doesn't use simulator features, on both folds.
- **Trend feature hurts trees.** Agree. On F2, adding a time index to my LightGBM service model changed MAE __TREND__. None of my tree models use a time index; mine only have `month`.
- **Leakage or label bugs in B.** None found.
  - The service and late labels match mine exactly (asserted per row).
  - B's features are all known at planning time: planned times, planned waits, days_deferred = dispatch − order date, and disruption.
  - One doc slip: the proposal quotes "median 16, mean 19.9" for the service label. Those are the stats of the raw leave − arrival time. The label B actually uses has median 15 and mean 19.0, identical to mine.
  - A minor optimism: B's training-set simulator features are in-sample, from the same OLS fit. Mine are out-of-fold. This does not leak into the validation scores.

## 4. Leakage and robustness: road_conditions (my open risk)
In this ablation, disruption_index is set to 100 in both training and evaluation. The travel-noise pool then absorbs the disruption effect.

__RC_TABLE__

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
__FINAL__
