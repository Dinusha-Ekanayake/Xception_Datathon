# Task 2B: supporting material for the policy

Referenced from `task2b_policy.md`; the trip sheet is `task2b_trip_sheet.md`. The allocation is checked again in the final notebook, part 3. Every figure is in a saved file: `docs/task2b_records/task2b_bounds.json` (written by `python -m src.task2b_analysis`), `docs/task2b_records/task2b_solution_info.json`, `docs/task2b_records/task2b_trips.csv` and `docs/task2b_records/task2b_timeline.csv` (written when the allocation was solved with `src/task2b.py`).

## A. Bounds on the chilled orders

Chilled orders require reefers. Peliyagoda has 9 refrigerated vehicles (7 trucks, 2 vans): 4 are available (trucks VEH003, VEH006, VEH007; van VEH036) and 5 are in the workshop (trucks VEH001, VEH002, VEH004, VEH005; van VEH035). Each row is a CP-SAT solve that ended with status OPTIMAL. The "no policy" and "only S1-083 forced" rows use the Challenge Booklet's 7 feasibility rules alone. The "policy" rows use the seven rules plus the policy's cap of 5 Fresh stops per trip.

| Case | Stop cap | Chilled orders served | Chilled m³ at that count |
|---|---|---|---|
| No policy: most orders, then most m³ | none | 21 of 26 | 140.72 |
| Only S1-083 forced | none | 19 of 26 | not computed |
| Policy rules 1 and 2 without S1-083 | 5 | 21 of 26 | 140.72 |
| Policy rules 1 and 2 (the submitted plan) | 5 | 19 of 26 | 130.96 |
| Policy, with workshop reefers VEH004 and VEH005 released | 5 | 26 of 26 | 181.63 |

Ambient orders on the ambient fleet, seven rules alone, no cap: 58 of 59 (S1-078 exceeds every vehicle).

**Proof status.**
- *Orders served.* 21 + 58 = 79 is the most any plan can serve, and 19 + 58 = 77 the most once S1-083 must be served. Solving chilled orders on reefers separately from ambient orders on ambient vehicles does not reduce this count: the ambient fleet alone already serves every ambient order that fits a vehicle, so reefer capacity given to ambient orders cannot add an order.
- *Later goals.* Keeping ambient orders off the reefers is a policy restriction for the goals that follow (volume, trips, vehicles), not a proven optimum of the joint problem. Within that restriction, chilled volume 130.96 m³ at 19 orders is proven.
- *Trips and vehicles.* The last two goals are the best plan found when the solver reached its work limit on the ambient sub-problem (table B). Fewer trips or vehicles may exist; they would not change which orders are served.

## B. Solve record

| Sub-problem | Orders | Priority score | m³ | Trips | Vehicles |
|---|---|---|---|---|---|
| Chilled on reefers | 19 (optimal) | not used | 130.96 (optimal) | 8 (optimal) | 4 (optimal) |
| Ambient on the ambient fleet | 58 (optimal) | 1052 (optimal) | 187.575 (optimal) | 19 (best found) | 13 (best found) |

A final reefer stage (`timeline_best` in `src/task2b.py`) keeps every value above fixed and enumerates all reefer plans that reach them: 20 plans (enumeration complete, status OPTIMAL). It keeps the plan with the fewest stops after window close on the indicative timeline of section D, then the fewest late minutes, then a sorted key, so the choice does not depend on the machine. The chosen plan has 3 late stops (127 minutes); the plan before this stage had 4 (156 minutes).

## C. Deferred orders

The reason for each of the 8 deferrals is in `task2b_policy.md`, section 3, and the decision for every order in `task2b_trip_sheet.md`, section 2.

Deferred sets recorded in `docs/task2b_records/task2b_bounds.json` (an optimal plan is not unique, so each is one optimal plan):

| Case | Chilled orders deferred |
|---|---|
| No policy (21 served) | S1-056, S1-058, S1-064, S1-067, S1-083 |
| The submitted plan (19 served) | S1-021, S1-056, S1-064, S1-067, S1-071, S1-073, S1-075 |

None of the eight deferred orders was deferred yesterday. All 10 orders with `deferred_yesterday = 1` are served; they include every order unserved for 3 days or more.

**Cost on the next run.** The 7 deferred chilled orders (50.67 m³, 29% of the two-round reefer capacity of 172.4 m³) return with `deferred_yesterday = 1`, against 3 such chilled orders (29.81 m³) today. Rule 1 loads them first, so the backlog grows as Fresh demand rises toward the festival unless reefers are added.

## D. Indicative timeline with the return drive on the clock

The plan meets the Challenge Booklet's time budgets, which already allow for the return journey to the depot. As an additional check of our own, an indicative timeline places the return drive explicitly on the clock before a vehicle's second trip. Assumptions:
- Fresh trips leave the depot at 03:30 and Style/Tech trips at 09:00.
- Stops are visited in window close order; an early vehicle waits for the window to open.
- A vehicle's second trip leaves after the free-flow drive back from its first district.
- No time is added for reloading at the depot, and travel is free-flow. The late minutes below are therefore lower bounds.

| Group of stops | Stops | After window close |
|---|---|---|
| Ambient vehicles, first trip (Fresh) | 49 | 0 |
| Ambient vehicles, second trip (Style/Tech) | 9 | 0 |
| Reefers, first trip | 11 | 0 |
| Reefers, second trip | 8 | 3 |

Late stops:

| Vehicle | Second trip | Order | Leaves depot | Arrives | Window closes | Minutes late |
|---|---|---|---|---|---|---|
| VEH003 | Puttalam | S1-083 | 05:23 | 08:16 | 08:00 | 16 |
| VEH006 | Gampaha | S1-035 | 06:34 | 08:24 | 08:00 | 24 |
| VEH007 | Galle | S1-058 | 07:14 | 08:57 | 07:30 | 87 |

For each reefer the two trips are numbered in the order that gives the fewest late stops, then the fewest late minutes. `docs/task2b_records/task2b_timeline.csv` lists every stop with its arrival and the time unloading can start.

**Consequence and choice.** On this stricter view, 3 stops on reefers' second trips arrive after their window closes, the fewest of the 20 equally good reefer plans; they remain feasible under the 7 rules. The alternative is to defer the 3 orders (32.60 m³), one of which, S1-083, was already deferred yesterday. The plan delivers them late and the outlets are notified. Treating a late arrival as delivered is an assumption taken from the Task 1 description; the Task 2B rules contain no window rule.

## E. Urgency score and other scenario columns

- **Urgency score (rule 4, ambient fleet only).** Defined in `urgency()` (`src/task2b.py`): 40 for `deferred_yesterday`, 10 per day unserved beyond the first, 8 for a Fresh order (15 for a chilled Fresh order, which does not occur on the ambient fleet). Orders deferred yesterday are already forced by rule 1, so the score ranks the remaining orders by days unserved and brand. Every ambient order that fits a vehicle is served today, so the score changed no decision.
- **Stop cap.** The cap of 5 Fresh stops per trip costs no order: the chilled bound is 21 with and without it (table A).
- **Mall windows.** Both mall orders have the window 10:00 to 12:00 and are inside it on the indicative timeline: S1-023 arrives 09:24 and waits until 10:00; S1-060 arrives 10:43.
- **Weight against volume.** Both limits are enforced on every trip. Weight is the fuller limit on 13 of 27 trips (VEH036 trip 2: 99% by weight, 82% by volume).
- **Fuel quota.** The weekly fuel quota is not a Task 2B feasibility rule and is not modelled.

## F. Recommendation to operations

- **Release reefer trucks VEH004 and VEH005** (33.4 m³ each). With both, the same rules serve all 26 chilled orders (table A).
- **Split or re-plan S1-078** at order entry: 40.66 m³ exceeds the largest vehicle.
- **Reserve:** 11 of the 24 available ambient vehicles are not used and can cover a breakdown or a late order.
