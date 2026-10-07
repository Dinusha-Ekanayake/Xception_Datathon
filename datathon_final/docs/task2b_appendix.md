# Task 2B: supporting material for the policy

Referenced from `task2b_policy.md`. Every figure here is in a shipped file: `models/task2b_bounds.json` (written by `python -m src.task2b_analysis`), `models/task2b_solution_info.json`, `models/task2b_trips.csv` and `models/task2b_timeline.csv` (written by `train.py`).

## A. Bounds on the chilled orders

Chilled orders can ride only reefers. Each row is a CP-SAT solve that ended with status OPTIMAL. The "no policy" and "only S1-083 forced" rows use the booklet's seven rules alone. The "policy" rows use the seven rules plus the policy's cap of 5 Fresh stops per trip.

| Case | Stop cap | Chilled orders served | Chilled m³ at that count |
|---|---|---|---|
| No policy: most orders, then most m³ | none | 21 of 26 | 140.72 |
| Only S1-083 forced | none | 19 of 26 | not computed |
| Policy rules 1 and 2 without S1-083 | 5 | 21 of 26 | 140.72 |
| Policy rules 1 and 2 (the shipped plan) | 5 | 19 of 26 | 130.96 |
| Policy, with workshop reefers VEH004 and VEH005 released | 5 | 26 of 26 | 181.63 |

Ambient orders on the ambient fleet, seven rules alone, no cap: 58 of 59 (S1-078 exceeds every vehicle).

**What is proven and what is not.**
- *Orders served.* 21 + 58 = 79 is the most any plan can serve, and 19 + 58 = 77 the most once S1-083 must be served. Solving chilled orders on reefers separately from ambient orders on ambient vehicles loses nothing for this count: the ambient fleet alone already serves every ambient order that fits a vehicle, so lending reefer space to ambient orders cannot add an order.
- *Later goals.* Keeping ambient orders off the reefers is a policy restriction for the goals that follow (volume, trips, vehicles), not a proven optimum of the joint problem. Within that restriction, chilled volume 130.96 m³ at 19 orders is proven.
- *Trips and vehicles.* The last two goals are the best plan found when the solver reached its work limit on the ambient sub-problem (table B). Fewer trips or vehicles may exist; they would not change which orders are served.

## B. The solve record

| Sub-problem | Orders | Priority score | m³ | Trips | Vehicles |
|---|---|---|---|---|---|
| Chilled on reefers | 19 (optimal) | not used | 130.96 (optimal) | 8 (optimal) | 4 (optimal) |
| Ambient on the ambient fleet | 58 (optimal) | 1052 (optimal) | 187.58 (optimal) | 19 (best found) | 13 (best found) |

## C. The deferred orders

| Order | District | m³ | Days unserved | Reason |
|---|---|---|---|---|
| S1-078 (Style) | Kurunegala | 40.66 | 2 | Larger than any vehicle (largest is 38.0 m³) |
| S1-021 (chilled) | Colombo | 9.90 | 1 | Reefer shortfall |
| S1-056 (chilled) | Galle | 3.75 | 2 | Reefer shortfall |
| S1-064, S1-067 (chilled) | Matara | 6.78, 5.19 | 1, 1 | Reefer shortfall |
| S1-071, S1-073, S1-075 (chilled) | Kurunegala | 12.04, 5.77, 7.24 | 1, 1, 2 | Reefer shortfall |

None of the eight was deferred yesterday. All 10 orders with `deferred_yesterday = 1` are served; they include every order unserved for 3 days or more.

## D. Indicative timeline with the drive back to the depot

This clock is not a booklet rule. Assumptions:
- Fresh trips leave the depot at 03:30 and Style/Tech trips at 09:00.
- Stops are visited in window-close order; an early vehicle waits for the window to open.
- A vehicle's second trip leaves after the free-flow drive back from its first district.
- No time is added for reloading at the depot, and travel is free-flow. The late minutes below are therefore lower bounds.

| Group of stops | Stops | After window close |
|---|---|---|
| Ambient vehicles, first trip (Fresh) | 49 | 0 |
| Ambient vehicles, second trip (Style/Tech) | 9 | 0 |
| Reefers, first trip | 11 | 0 |
| Reefers, second trip | 8 | 3 |

The three late stops (the fewest of all 20 reefer plans that serve the same orders with the same trips; the earlier plan had 4):

| Vehicle | Second trip | Order | Leaves depot | Arrives | Window closes | Minutes late |
|---|---|---|---|---|---|---|
| VEH003 | Puttalam | S1-083 | 05:23 | 08:16 | 08:00 | 16 |
| VEH006 | Gampaha | S1-035 | 06:34 | 08:24 | 08:00 | 24 |
| VEH007 | Galle | S1-058 | 07:14 | 08:57 | 07:30 | 87 |

For each reefer the two trips are numbered in the order that gives the fewest late stops, then the fewest late minutes. `models/task2b_timeline.csv` lists every stop with its arrival and the time unloading can start.

## E. Recommendation to operations

- **Release reefer trucks VEH004 and VEH005** (33.4 m³ each). With both, the same rules serve all 26 chilled orders (table A).
- **Split or re-plan S1-078** at order entry: 40.66 m³ exceeds the largest vehicle.
- **Reserve:** 11 of the 24 available ambient vehicles are not used and can cover a breakdown or a late order.
