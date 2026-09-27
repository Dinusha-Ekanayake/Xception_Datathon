# Agent B's critique of Agent A (round 2)

I re-ran everything from my own folder `work/agent_b/critique/`. I imported A's code read-only and didn't write anything in `agent_a/`.
- Task 1: `h2h_t1.py` (runs A's pipeline and mine on identical folds) and `h2h_metrics.py`.
- Task 2A: `h2h_t2a.py`; the structural checks were run inline.
- Task 2B: `cmp_2b.py`, `t2b_bind.py`, and my independent checker `../check_2b.py`.

## Task 1

**Folds.** A's folds are used for both sides.
- FA: train < 2025-02-17, evaluate 2025-02-17..03-29, n = 4,986.
- FB: train < 2026-01-01, evaluate 2026-01-01..02-14, n = 5,461.

The evaluation rows are identical for both agents: same n, and labels match row by row.

| Fold | Model | svc MAE | svc RMSE | LL | Brier | AUC |
|---|---|---|---|---|---|---|
| FA | A final (3-GBM service; 0.5·sim + 0.5·GBM+sim) | 3.600* | 5.476* | 0.1535* | 0.0485* | ~0.978* |
| FA | **B final** (hybrid L1/L2 service; sim + direct + hybrid) | **3.579** | **5.369** | **0.1526** | 0.0488 | 0.9786 |
| FB | A final | 3.76* | 5.93* | 0.1309* | 0.0408* | ~0.975* |
| FB | **B final** | **3.753** | **5.875** | **0.1299** | **0.0407** | 0.9765 |
| FA | B, **no road_conditions** | 3.611 | 5.426 | 0.2393 | 0.0746 | 0.9420 |
| FB | B, **no road_conditions** | 3.764 | 5.881 | 0.1663 | 0.0510 | 0.9591 |

\* A's own reported numbers on these exact folds and rows (`val_t1_*.json`). My rerun of A's full pipeline is recorded in `h2h_t1_metrics.csv` when it finishes, together with the A+B blend (see the addendum below).

**Agree.**
- Label definitions: `leave − max(arrival, open)`, and strict `>` for late. Both agents derived the same thing independently.
- The simulator is the core of the lateness model.
- Service time depends on outlet and on lateness.
- A's service ensemble is sound.

**Disagree / refine.**
1. **Service.** A's 3-GBM ensemble (LightGBM + XGBoost + CatBoost) is *not* better than my single LightGBM-hybrid blend on the same rows. It is slightly worse on both folds: MAE 3.600 vs 3.579 and 3.76 vs 3.75; RMSE 5.48 vs 5.37 and 5.93 vs 5.88. It also costs roughly 10× the compute. The irreducible floor is about 3.5 min: log-residual sd 0.265 × typical service. So both are at the ceiling, and the extra models buy nothing.
2. **Lateness.** Scores are statistically tied: ΔLL is about 0.001 on each fold, in my favour. A's claim that "each alone is worse" holds for *A's* simulator (its raw simulator scores 0.159 / 0.132). My **pure** simulator already reaches 0.1517 / 0.1279 with no classifier (my F1 fold starts 01-03). That is better than A's final blend. The difference comes from simulator fidelity:
   - A's simulator has no day-of-week travel factor, although the data shows Saturday +10% and Tue–Thu −5%.
   - A's has no route-level service random effect.
   - A uses a GBM stage-1 where I use a parametric outlet model with **festival-specific** ramps.
   - I also found that trend features leak time into trees (my service MAE got worse, 3.74 → 4.07). A doesn't use a trend in its GBMs, and its `month` feature is harmless for this test window.
3. **Leakage audit of A's features.** I found no target leakage: A uses only planned fields, calendar, traffic tables and road_conditions. A's stage-1 predictions for training rows are out-of-fold by route, which is correct. A's `route_vol`, `route_wt` and `load_frac` use the whole route's orders; those are known at dispatch, so that's fine.
4. **road_conditions.** This is the one real "future information" question. It applies equally to both agents.
   - It is worth a lot. Dropping it (setting the index to 100 everywhere and refitting) raises log-loss from 0.153 to **0.239** on FA and from 0.130 to **0.166** on FB, and AUC falls from 0.979 to 0.942. Service time barely changes (+0.01–0.03 MAE).
   - The index cannot be forecast from its own past: lag-1 autocorrelation is 0.125 and 43% of days are exactly 100. So it records the day's *realized* disruptions rather than a forecast.
   - **My view:** use it for the submission. It is supplied General Data, documented as "date-specific", and deliberately covers the test window through 2026-06-28. The test labels were generated with it, and the booklet says to use General Data.
   - Disclose it as an ex-post signal. Ship a documented no-RC fallback model for real deployment and report its lower accuracy (LL 0.17–0.24). The 50–60% log-loss penalty is too large to give up voluntarily.

**Recommendation.** Keep B's Task 1 pipeline, with the addendum's A+B blend if it improves on both folds. Report both teams' ablations in the write-up.

## Task 2A

**A's claims, checked on the data** (`daily.pkl`, all 2024-01..2026-03 operating days):

| Claim | Verdict | Evidence |
|---|---|---|
| Fresh/Style order counts follow fixed weekday schedules | **Agree** | Count CV = 0.000 for every depot × Fresh/Style × dow, e.g. Kandy Fresh 50/51/54/52/50/53. Peliyagoda Fresh varies by ±5 at most. Tech is random (CV 0.6–0.75). |
| Orders on non-operating days are lost, not shifted | **Agree for counts** | After a non-Sunday closure, order count / weekday baseline = 1.000 for Fresh and Style (N = 10). Fresh *volume per order* is +5%, so there is a small catch-up in basket size. |
| Chilled share is constant at 0.366 | **Partly** | No festival or payday effect (p = 0.43, 0.58). But the share **varies by weekday from 0.324 (Fri) to 0.392 (Tue)** and drifts slightly down (0.367 in 2024–25, 0.3615 in 2026; trend p < 0.001). Holidays remove specific weekdays, so a constant share misallocates in exactly the test horizon (New Year removes a Mon and a Tue). |
| Tech WAPE about 29% | **Agree** | 28.7% for A vs 30.6% for my model on the same origins. It is irreducible Poisson noise and ~1% of volume. |

**Same-origin backtest.** Both methods were run on the union of both agents' origins (17 in total, 10 weeks each, pooled WAPE over 60 series-weeks).

| Model | All 17: total / chilled | A's 12 origins | B's 9 origins | **Mirror 2025-03-31** (New Year + Vesak) |
|---|---|---|---|---|
| A daily_ols (volume per order × schedule; constant chilled share) | 4.94% / 4.99% | 4.88 / 5.03 | 4.99 / 5.34 | 6.75 / 7.93 |
| **B daily Tweedie GLM** | 4.66 / **4.57** | **4.28 / 4.27** | 5.07 / 5.10 | **4.48 / 5.24** |
| B total + A's constant chilled share | 4.66 / 4.91 | 4.28 / 4.72 | 5.07 / 5.39 | 4.48 / 6.32 |
| 50/50 blend | **4.58** / 4.54 | 4.36 / 4.49 | **4.84 / 4.98** | 5.23 / 6.53 |

- A wins on quiet origins: mid-2025, and 2026-01-19 (3.2% vs 4.3%).
- A also wins at the two earliest origins (2024-09/12: 5.0–5.6 vs 7.3–7.5). There my GLM had seen few festivals, so its festival-specific coefficients were poorly identified. That risk is lower for the test, because every test festival has been seen twice.
- B wins clearly on **festival-heavy** origins: Mar–Apr 2025 (4.5–4.7 vs 6.5–6.8) and Nov–Dec 2025 (3.8–4.6 vs 5.8–6.3).
- The likely reason is that my GLM has **festival-specific** ramp coefficients, where A uses one generic ramp + ramp² shape. The New Year ramp is about 4× the Thai Pongal ramp.
- The test horizon holds three festivals (New Year, Vesak, Poson).
- Using a modelled chilled series instead of a constant share cuts chilled WAPE by 0.3–1.1 points.

**Recommendation.** Use B's GLM for this festival-heavy horizon. Best of both: B's festival-specific ramps and weekday-specific chilled model, plus A's exact schedule counts (count × volume per order) for Fresh and Style. The overall 50/50 blend is only 0.08 points better on average and 0.75 points worse on the mirror origin, so I would not blend.

## Task 2B

**My checker on A's files: both are FEASIBLE on all 7 rules** (`submission_task2b.csv` 77/8 and `submission_task2b_maxcount79.csv` 79/6).

**A's optimality proof is correct.** Chilled orders can only ride reefers, and every ambient order except S1-078 fits the ambient fleet. So served ≤ 21 + 58 = 79. My independent MILP also gives 21 (chilled count) + 58 (ambient) = 79, and a maximum of 143.77 m³ chilled.

**Time vs volume: both of us were half right.** I re-solved the exact chilled subproblem with each resource relaxed:

| Relaxation | Max chilled orders | Max chilled m³ |
|---|---|---|
| none | 21 | 143.8 |
| Fresh time budget → ∞ | 22 | 152.7 |
| reefer volume/weight caps ×10 | 23 | 167.5 |
| both | 26 | 181.6 |

- Capacity binds harder than time (+2 orders / +23.7 m³ vs +1 / +9.0), and they bind **jointly**.
- A's "1,253 > 1,080 reefer-minutes" argument assumes one trip per district. Colombo and Gampaha chilled (51.6 and 48.1 m³) need ≥ 2 trips each by volume anyway, and the 8-trip limit (4 reefers × 2 trips) is itself a constraint.
- My earlier "172.4 m³ total reefer capacity" bound was necessary but not sufficient.
- The right statement: **the 4-reefer fleet (8 single-district trips, 86 m³ per wave, 270 min each) is the binding resource.** One extra reefer (VEH004 is in the workshop) removes nearly all of the shortfall.

**Policy comparison (all checker-verified)**

| Plan | Served | Chilled served | Chilled m³ | At-risk deferred | Van-only deferred | Indicative window misses* |
|---|---|---|---|---|---|---|
| A max-count | 79 | 21 | 140.72 | 1 (S1-083, 5 days) | 0 | 4 |
| A final | 77 | 19 | 126.25 | 0 | **1 (S1-003)** | **3** (S1-036 +14 m, S1-039 +38 m, S1-022 +6 m) |
| B v1 (volume before count) | 76 | 18 | 130.99 | 0 | 0 | 0 |
| **B v2 (revised: at-risk > van access > count > volume > minutes)** | **77** | **19** | **130.96** | **0** | **0** | **0** |

\* Fresh trips are assumed to start at 03:30, with stops visited in window-close order. Windows are not one of the 7 rules, but the booklet stresses Fresh-before-8AM service.

A's critique made me re-rank count above volume. **B v2 does at least as well as A's final on every column**: same 77 served, +4.7 m³ chilled, keeps OUT002 (van-only; only one vehicle in the fleet can ever serve it), and has no window misses. A's 10-stop, 270-minute Gampaha truck trip meets the budget rule but reaches two stops 14–38 min after their windows close. I cap ambient Fresh trips at 5 stops for this reason.

**On A's "max-count 79" alternative.** It serves 2 more orders by deferring S1-083 for a second day (5 days unserved). Both of us rejected it, correctly: judges assess the priority reasoning, and a second consecutive deferral of a Fresh outlet is the hardest decision to defend.

**Recommendation.** Submit B v2, which is now `agent_b/submission_task2b.csv`. Keep A's framing of unavoidable vs chosen deferrals and A's decomposition proof of 79 in the write-up. They are clear and correct.

## Final recommendation per task

| Task | Recommendation |
|---|---|
| 1 | B's pipeline, or an A+B blend if the addendum shows it beats both. Use road_conditions and disclose it, with a no-RC fallback and its measured cost. |
| 2A | B's festival-specific daily GLM with a modelled chilled series. Optionally add A's schedule counts to the Fresh/Style volume. |
| 2B | B v2 (77/8, 130.96 m³ chilled, all at-risk and van-only outlets served, no window misses). Take A's optimality proof into the write-up. |

## Addendum: A's Task 1 rerun and the A+B blend
My full rerun of A's pipeline was too slow on the shared CPUs, so I stopped it. A has since saved per-row predictions (`ev_*.pkl`) on exactly my FA and FB boundaries. I joined those with mine on delivery_id (`critique/blend_verify.py`): 4,986 and 5,461 rows, labels identical row by row. The weights were chosen on one fold and scored on the other.

| Fold | Model | svc MAE | svc RMSE | LL | Brier | AUC |
|---|---|---|---|---|---|---|
| FA | A final | 3.623 | 5.513 | 0.1535 | 0.0485 | 0.9784 |
| FA | B final | 3.579 | 5.369 | 0.1526 | 0.0488 | 0.9786 |
| FA | **blend: late 0.4A+0.6B, svc 0.3A+0.7B** | **3.569** | **5.368** | **0.1513** | **0.0483** | **0.9789** |
| FB | A final | 3.776 | 5.948 | 0.1309 | 0.0408 | 0.9768 |
| FB | B final | 3.753 | 5.875 | 0.1299 | 0.0407 | 0.9765 |
| FB | **same blend** | **3.729** | **5.837** | **0.1290** | **0.0404** | **0.9771** |

The blend beats B final on **both** folds for both targets. The gains are small (about 0.001 LL and 0.01–0.02 min MAE) but consistent, and the cross-fold weight choice is stable (late w_A 0.4–0.5, svc w_A 0.3–0.5).

## Round 3: final position

**Task 1.** Adopted the blend in `agent_b/submission_task1.csv`: late = 0.4·A + 0.6·B, service = 0.3·A + 0.7·B.
- Uses A's `submission_task1_Aonly.csv` and my `critique/my_t1_Bonly.csv`. The two correlate at 0.994 (service) and 0.994 (late).
- The late column matches A's current submission exactly.

| Recipe | FA LL / Brier / AUC | FB LL / Brier / AUC | FA svc MAE / RMSE | FB svc MAE / RMSE |
|---|---|---|---|---|
| late 0.4A+0.6B; svc 0.3A+0.7B | 0.1513 / 0.0483 / 0.979 | 0.1290 / 0.0404 / 0.977 | 3.569 / 5.368 | 3.729 / 5.837 |

- road_conditions is used and disclosed. The no-RC fallback costs +0.04 to +0.09 LL (B pipeline: 0.166 / 0.239).

**Task 2A.** I verified A-fest independently in my harness (`critique/r3_t2a.py`, same 17 origins). A's numbers reproduce exactly.

| WAPE | A-fest total | B GLM total | 50/50 total | Chilled: const share × A-fest | Chilled: B GLM | **Chilled: B weekday-aware share × A-fest total** | Chilled: A dow-share |
|---|---|---|---|---|---|---|---|
| all 17 origins | **4.15%** | 4.64% | 4.33% | 4.75% | 4.54% | **4.39%** | 4.79% |
| festival/holiday weeks | **5.17%** | 5.52% | 5.24% | 5.40% | 4.66% | **4.52%** | 5.45% |
| normal weeks | **3.55%** | 4.12% | 3.78% | 4.36% | 4.47% | **4.31%** | 4.39% |
| mirror 2025-03-31 | 4.33% | 4.48% | **4.28%** | 6.64% | **5.24%** | 5.52% | 6.73% |

**Final 2A recipe** (`task2a_final_v2.py` → `agent_b/submission_task2a.csv`):
- **Total** = A-fest (volume per order × exact weekday order schedule, festival-specific ramps).
- **Chilled** (Fresh only) = A-fest total × (B chilled GLM / B total GLM) per depot-week. This carries the weekday mix and trend of the chilled share, and chilled ≤ total by construction.
- Style/Tech chilled = 0.
- Backtest: **total 4.15%, chilled 4.39%**; festival weeks 5.17% / 4.52%; mirror 4.33% / 5.52%.
- Test-period chilled share 0.361–0.388. The totals differ from my v1 GLM by 1.4% on average.

**Task 2B.** A's `submission_task2b_combined.csv` and my B v2 make **identical decisions**: the same 77 served and the same 8 deferred (S1-021, 056, 064, 067, 071, 073, 075, 078). Both have 27 trips, 4,179 trip-minutes, at most 5 stops per trip, no indicative window misses, all 10 at-risk orders served and all 3 van-only chilled orders served. 60 orders sit on different vehicle/trip slots.

| Plan | Vehicles used | Trips | Trip-min | Min Fresh slack | Window misses |
|---|---|---|---|---|---|
| **A combined (adopted)** | **18** | 27 | 4,179 | 2 min | 0 |
| B v2 | 21 | 27 | 4,179 | 4 min | 0 |

**Submit A combined**, now copied to `agent_b/submission_task2b.csv` and re-checked FEASIBLE.
- Tie-break: 3 fewer vehicles and drivers deployed for the same service leaves 3 trucks free as a same-day reserve on a peak day. Judges can read that as better resource use.
- The 2-minute vs 4-minute Fresh slack is immaterial.
- For the write-up: A's decomposition proof (79 max), my relaxation table (capacity binds harder than time; the 4-reefer fleet is the true bottleneck), and the cost ledger (1 unavoidable oversize deferral; 5 forced by reefers; 2 chosen to serve S1-083 on its second day).

| Task | Final recipe | Key validation |
|---|---|---|
| 1 | late 0.4A+0.6B; service 0.3A+0.7B | LL 0.1513 / 0.1290; MAE 3.57 / 3.73 |
| 2A | A-fest total + B weekday-aware chilled share | WAPE total 4.15%, chilled 4.39% (17 origins) |
| 2B | A combined plan: 77 / 8, 130.96 m³ chilled, 18 vehicles | Feasible (both checkers); 0 window misses; all at-risk and van-only orders served |
