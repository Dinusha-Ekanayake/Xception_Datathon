# Task 2B: peak-day allocation policy (Scenario S1, Peliyagoda)

**Result.** 77 of 85 orders served, 8 deferred; 130.96 of 181.63 m³ chilled delivered; 27 trips on 17 vehicles; the 7 feasibility rules hold in the team's rule checker and in the organisers' `check_allocation.py` ("FEASIBILITY: PASSED"). Detail: `task2b_appendix.md`.

## 1. Limiting resource

| Resource | Demand | Available | Status |
|---|---|---|---|
| Reefer volume | 26 chilled orders, 181.63 m³ | 4 of 9 reefers (3 trucks, 1 van; 5 in workshop): 86.2 m³ × 2 = 172.4 m³ | **Binding:** at least 9.2 m³ exceeds capacity |
| Reefer time | Puttalam, 1 order: 173 + 15 = 188 min | 270 Fresh min per vehicle | **Binding:** 82 min left |
| Ambient fleet | 59 orders, 228.2 m³ | 24 vehicles | Slack: 11 unused |

Trip time, VEH006 trip 2 (Gampaha, 3 rear-dock orders and 1 street order): outbound 37; between stops 9 × (4 − 1) = 27; handling 3 × 15 + 16 = 61; total **125 min**. With its Colombo trip (110) it uses 235 of 270.

## 2. Priority rules, in order

1. **Serve the 10 orders deferred yesterday:** no outlet is deferred on two consecutive days.
2. **Serve the 3 van-only chilled orders:** only reefer van VEH036 can carry them.
3. **Most orders served.**
4. **Tie-break:** most chilled m³ on reefers; an urgency score, then m³, on ambient vehicles.
5. **Fewest trips, then fewest vehicles:** retains reserve vehicles.
6. **Fewest late stops:** of the 20 reefer plans tied on rules 1 to 5, the one with the fewest stops after window close on the indicative timeline (section 4).

Added rules: chilled orders on reefers only; at most 5 Fresh stops per trip; 1 Fresh trip per ambient vehicle. Orders served: proven optimal; trips and vehicles: best found (appendix A, B, E).

## 3. Deferred orders

| Order | District | m³ | Reason |
|---|---|---|---|
| S1-078 (Style) | Kurunegala | 40.66 | Larger than the largest vehicle (38.0 m³) |
| S1-071, S1-073, S1-075 | Kurunegala | 12.04, 5.77, 7.24 | 1 reefer trip: 127 + 2 × 19 + 3 × 15 = 210 of 270 min |
| S1-064, S1-067 | Matara | 6.78, 5.19 | 1 reefer trip: 137 + 10 + 2 × 15 = 177 min, 2 orders |
| S1-056 | Galle | 3.75 | 2.9 m³ left on the 1 reefer trip to Galle |
| S1-021 | Colombo | 9.90 | At most 2.7 m³ left on any Colombo reefer trip |

All 8 were last served 1 or 2 days ago and none was deferred yesterday.

- **Unavoidable: 6.** S1-078 and 5 chilled orders: under the 7 rules alone no plan serves more than 21 of 26 chilled orders, so none serves more than 79.
- **Chosen: 2**, the cost of rule 1. Serving S1-083 (Puttalam, 5 days unserved) lowers the chilled maximum from 21 to 19. Against one optimal no-policy plan (not unique), this plan serves S1-083 and S1-058 and defers S1-021, S1-071, S1-073 and S1-075: 2 orders, 9.76 m³ (140.72 to 130.96).
- **Cost on the next day.** The 7 deferred chilled orders (50.67 m³) return flagged as deferred yesterday and are loaded first (appendix C).

## 4. Delivery windows

The plan meets the Challenge Booklet's time budgets, which already allow for the return journey. A stricter check of our own puts the return drive on the clock before second trips: 74 of 77 stops then arrive inside their window and 3 on reefers' second trips arrive at least 16 to 87 minutes late, the fewest of any plan that serves the same orders (rule 6; 4 before this rule). They are delivered late (Task 1 assumption: a late arrival is still delivered) rather than deferred (appendix D).

**Recommendation.** Refrigerated capacity at Peliyagoda is a standing constraint: in the order history, 1,911 of the 1,956 orders not dispatched on their order date are Peliyagoda chilled orders. Releasing reefer trucks VEH004 and VEH005 lets the same rules serve all 26 chilled orders. S1-078 should be split at order entry.
