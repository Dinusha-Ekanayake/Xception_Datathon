# Task 2B: peak day allocation policy (Scenario S1, Peliyagoda)

**Result.** 77 of 85 orders served, 8 deferred; 124.34 of 181.63 m³ chilled delivered; 27 trips on 17 vehicles; all 7 feasibility rules pass in the organisers' `check_allocation.py` and in the team's rule checker; no stop arrives after window close (section 4). Detail: `task2b_appendix.md`.

## 1. Limiting resource

| Resource | Demand | Available | Status |
|---|---|---|---|
| Reefer volume | 26 chilled orders, 181.63 m³ | 4 of 9 reefers (3 trucks, 1 van; 5 in workshop): 86.2 m³ x 2 = 172.4 m³ | **Binding:** at least 9.2 m³ exceeds capacity |
| Reefer time in the windows | Windows close 07:30 to 08:00; 4 districts are 103 to 173 min away | 270 Fresh min per vehicle, from 03:30 | **Binding:** a truck going there delivers 3 to 5 orders on time, up to 8 near the depot |
| Ambient fleet | 59 orders, 228.2 m³ | 24 vehicles | Slack: 11 unused |

Trip time, VEH006 trip 1 (Gampaha, 3 rear-dock orders and 1 street order): outbound 37; between stops 9 x (4 - 1) = 27; handling 3 x 15 + 16 = 61; total **125 min**. With its Colombo trip (109) it uses 234 of 270.

## 2. Priority rules, in order

1. **Serve the 10 orders deferred yesterday:** no outlet is deferred on two consecutive days.
2. **Serve the 3 van-only chilled orders:** only reefer van VEH036 can carry them.
3. **Most orders served.**
4. **No arrival after window close:** fewest late stops, then fewest late minutes (section 4).
5. **Tie-break:** most chilled m³ on reefers; an urgency score, then m³, on ambient vehicles.
6. **Fewest trips, then fewest vehicles:** retains reserve vehicles.

Added rules: reefers carry chilled orders only; at most 5 Fresh stops per trip; 1 Fresh trip per ambient vehicle. None costs an order. Every goal is proven optimal (appendix A, B, E).

## 3. Deferred orders

| Order | District | m³ | Reason |
|---|---|---|---|
| S1-078 (Style) | Kurunegala | 40.66 | Larger than the largest vehicle (38.0 m³) |
| S1-071, S1-073, S1-075 | Kurunegala | 12.04, 5.77, 7.24 | 127 min away: 1 reefer trip of 210 of 270 min |
| S1-064, S1-067 | Matara | 6.78, 5.19 | 137 min away: 1 reefer trip of 177 min |
| S1-056, S1-058 | Galle | 3.75, 16.52 | 103 min away: 1 reefer trip of 143 min |

All 8 were last served 1 or 2 days ago and none was deferred yesterday.

- **Unavoidable: 6.** S1-078 and 5 chilled orders: under the 7 rules alone no plan serves more than 21 of 26 chilled orders, so none serves more than 79.
- **Chosen: 2**, the cost of rule 1. Serving S1-083 (Puttalam, 5 days unserved) lowers the chilled maximum from 21 to 19: it takes the place of the three Kurunegala orders. Rule 4 costs no order but 6.62 m³ (S1-021 in place of S1-058, which could only arrive 61 min late or more). Total against the 21-order plan: 2 orders, 16.38 m³ (140.72 to 124.34).
- **Next day.** The 7 deferred chilled orders (57.29 m³) return flagged as deferred yesterday (appendix C).

## 4. Delivery windows

The plan meets the Challenge Booklet's time budgets, which already allow for the return journey. A stricter check of our own puts the return drive on the clock (Fresh trips leave at 03:30; early vehicles wait for the window). All 77 stops then arrive inside their windows, the tightest by 8 minutes. With 15 minutes of reloading one stop would be 4 minutes late; with 30 minutes, three (appendix D).

**Recommendation.** Peliyagoda refrigerated capacity is a standing constraint: 1,911 of the 1,956 orders not dispatched on their order date are Peliyagoda chilled orders. Releasing reefer trucks VEH004 and VEH005 lets the same rules serve all 26 chilled orders, 24 of them on time. S1-078 should be split at order entry.
