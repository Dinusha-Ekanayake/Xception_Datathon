# Datathon: final decisions from the two-agent review

Two agents worked the Datathon independently and then critiqued each other with evidence: they re-ran each other's code on identical folds and origins.

- **Agent A: accuracy-first ML.** Gradient-boosted trees, rich features, MILP/CP-SAT.
  Work in `work/agent_a/` (`PROPOSAL.md`, `CRITIQUE_OF_B.md`).
- **Agent B: mechanism-first skeptic.** Reverse-engineered the data generator, route simulation and statistical models.
  Work in `work/agent_b/` (`PROPOSAL.md`, `CRITIQUE_OF_A.md`).

Rounds: (1) independent proposals, then (2) cross-critique with head-to-head re-runs, then (3) convergence.
Both agents' final submission files agree: Task 2B is identical, Task 1 lateness and Task 2A totals match, and the
remaining differences are the blend weights below.

## Task 1: service time and lateness

### Labels (both agents derived these independently; they match row for row)
- Join `deliveries.(route_id, seq_in_route)` ↔ `route_legs.(route_id, seq)`. The join is 1:1, and `not_run` orders have no leg.
- The window on the order row equals the `outlets.csv` window and the mall window in 100% of rows.
- There is no midnight wrap and no missing or negative times.
- **`service_min = leave_outlet_time − max(arrival_time, window_open_time)`.** The rejected alternative, `leave − arrival`, rises almost minute for minute with the early-arrival wait (slope 0.95). That puts about 19 minutes of bias on early arrivals.
- **`late = arrival_time > window_close_time`** (strict). Base rate 19.6%. Service time jumps about 25% at the close time, which shows the generator uses the same boundary.

### Mechanism findings (Agent B), used as features and in the simulator
- The planner ignores waiting and traffic: planned departure = planned arrival + the service allowance.
- Actual travel = planned × traffic speed for the hour, district and monsoon × road disruption for the date and district × a day-of-week factor × noise. The noise is larger in hill districts.
- There is a fixed departure delay of about 7.7 minutes, and delays compound from stop to stop along a route.
- Service time depends on a per-outlet effect, units, payday, festival-specific ramps, monsoon and lateness.

### Model
| Component | Choice |
|---|---|
| Lateness | Monte-Carlo **route simulator** (delay propagation) + direct GBM + GBM with simulator features. Final = **0.4·A + 0.6·B** |
| Service | A: LightGBM/XGBoost/CatBoost ensemble; B: LightGBM hybrid with a parametric outlet model. Final = **0.3·A + 0.7·B** |

Blend weights were chosen on one fold and checked on the other. The same two folds also report the final score, so the small gain over B alone (about 0.001 log loss, 0.015 min MAE) is mildly optimistic.

| Validation (time folds) | Baseline | A | B | **Final** |
|---|---|---|---|---|
| Lateness log-loss, same season 2025 / last 6 weeks | 0.52 / 0.41 (base rate) | 0.1536 / 0.1302 | 0.1526 / 0.1299 | **0.1516 / 0.1290** (AUC ≈ 0.978; packaged re-run) |
| Service MAE (min) | 6.47 / 7.09 (allowance) | 3.60 / 3.76 | 3.58 / 3.75 | **3.56 / 3.73** |

What the debate changed:
- B's simulator won. It has a day-of-week factor, a route-level random effect and festival-specific ramps, and scores 0.1517 against A's 0.1588.
- A's extra GBMs still add a little through the blend.
- A time-trend feature hurts the tree models, so no tree model uses one.

**road_conditions:** both agents measured it as very valuable. Without it, log loss rises from 0.153 to 0.239 on the same-season fold. It is supplied General Data and is date-specific, but it cannot be forecast from its own past, so it acts as the day's realised disruption. **Decision: use it and disclose it. Also ship a no-road-conditions fallback model and report its cost** (log loss 0.239 / 0.166, same season / last 6 weeks).

## Task 2A: weekly depot × brand demand

- The history is every order counted once, including deferred and not_run orders. Each order goes to the `iso_year`/`iso_week` of its `order_date`, and the Task 1 test orders are included.
- Structure found and verified by both agents:
  - Fresh and Style order counts follow fixed weekday schedules.
  - Orders on closed days are lost, not moved to another day.
  - Tech is noise with a Poisson-like spread.
  - The Fresh chilled share varies by weekday (0.32–0.39) and drifts down slowly.
- **Final recipe:**
  - **Total = "A-fest"**: volume per order × the exact weekday order schedule, with festival-specific ramps. This combines B's festival ramps with A's volume-per-order × schedule model.
  - **Fresh chilled** = A-fest total × (B chilled GLM ÷ B total GLM), taken per depot-week, so chilled ≤ total by construction.
  - **Style/Tech chilled** = 0.

| Rolling-origin backtest (17 origins × 10 weeks) | total WAPE | chilled WAPE |
|---|---|---|
| A v1 (shared festival ramp) | 4.94% | 4.97% |
| B Tweedie GLM | 4.64% | 4.54% |
| **Final** | **4.15%** | **4.39%** |

On the mirror origin 2025-03-31, B's plain chilled GLM is slightly better (5.24% vs 5.52%), but the final recipe wins overall. The final recipe is also better in festival weeks (5.17% / 4.52%); 7 of the 10 test weeks are festival or holiday weeks. Tech WAPE stays at about 29%, but Tech is only about 1% of the volume.

## Task 2B: peak-day allocation (S1)

- **Binding resource:** the four available refrigerated vehicles. Their per-trip capacity and the 270-minute Fresh window bind together:
  - relaxing capacity recovers 2 orders;
  - relaxing time recovers 1 order.
- **Upper bound:** at most 21 of the 26 chilled orders and 58 ambient orders can be served, so 79 is the maximum.
- **Policy, in lexicographic order:**
  1. no order that was deferred yesterday or has gone 3+ days unserved is deferred again;
  2. protect van-only outlets (only one vehicle can serve them);
  3. maximise orders served;
  4. maximise chilled m³;
  5. use fewer trips and vehicles, found within the solver budget. Stages 1–4 are proven optimal.

  Ambient Fresh trips are capped at 5 stops so that they meet their delivery windows.
- **Result:** 77 served / 8 deferred, 130.96 m³ of chilled served, 27 trips, 14 vehicles (single-worker CP-SAT with a fixed seed and a final "fewest vehicles" stage, so the plan is reproducible). The plan passes two independent 7-rule checkers, and none of the 03:30 indicative timelines miss a window.
- **Deferrals:**

  | Deferral | Why | Orders |
  |---|---|---|
  | Unavoidable | Bigger than any vehicle | 1 (S1-078) |
  | Unavoidable | Refrigerated fleet shortfall | 5 |
  | **Chosen** | Cost of serving S1-083 (Puttalam, 5 days unserved) instead of the 79-order maximum | 2 |

## Deliverable package
The final package lives in `datathon/`: the notebook, the saved models, the preprocessing document, the architecture diagram, the 2B policy and the AI tool disclosure. It is built from these decisions. The presentation UI is specified in `docs/UI_PLAN.md`.
