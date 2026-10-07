# Task 2B: peak-day allocation policy (Scenario S1, Peliyagoda)

**Result.** 77 of 85 orders served, 8 deferred; 318.5 of 409.9 m³ delivered, including 130.96 of 181.6 m³ chilled; 27 trips on 17 vehicles. All 7 booklet rules pass. Supporting calculations: `task2b_appendix.md`.

## 1. What limited service

| Resource | Demand | Available | Verdict |
|---|---|---|---|
| Reefers | 26 chilled orders, 181.6 m³ | 4 vehicles, 86.2 m³ per round, 2 trips and 270 Fresh minutes each | **Binding** |
| Ambient fleet | 59 orders, 228.2 m³ | 24 vehicles | Slack: 11 idle |
| S1-078 (Style) | 40.66 m³, cannot be split | Largest vehicle 38.0 m³ | **Cannot be served** |

Trip time = outbound + inter-stop × (n − 1) + handling. Reefer VEH003: Gampaha, 2 orders = 37 + 9 + 15 + 15 = **76 min**; Puttalam, 1 order = 173 + 15 = **188 min**; together 264 of 270. Fresh minutes used by the four reefers: VEH003 264, VEH006 235, VEH007 252, VEH036 127 (of 270 each).

## 2. Priority rules, in order

1. **No outlet fails twice:** serve all 10 orders with `deferred_yesterday = 1`.
2. **Protect orders only one vehicle can reach:** the 3 van-only chilled orders ride the reefer van VEH036.
3. **Most orders served.**
4. **Most chilled m³** on the reefers; on the ambient fleet, urgency (deferred yesterday, days unserved, Fresh), then m³.
5. **Fewest trips, then vehicles**, except that an ambient vehicle runs only one Fresh trip: a second would leave after the drive back to the depot and arrive after the windows close, and idle ambient vehicles exist.

Applied strictly in this order (`src/task2b.py`). The number of orders served is proven to be the maximum under rules 1 and 2. Trips and vehicles are the best plan found, not proven minimal.

## 3. Deferrals and their cost

| Orders | Reason |
|---|---|
| S1-078 (Style, 40.66 m³) | Larger than any vehicle |
| S1-021, S1-056, S1-064, S1-067, S1-071, S1-073, S1-075 (chilled, 3.75 to 12.04 m³) | Reefer shortfall |

- **Unavoidable: 6.** S1-078, plus 5 chilled orders: with no policy at all the reefers carry at most 21 of 26 chilled orders and the ambient fleet 58 of 59, so no plan serves more than 79.
- **Chosen: 2 chilled orders**, the price of rule 1. S1-083 (Puttalam, 5 days unserved) takes 188 of a reefer's 270 minutes and lowers the chilled maximum from 21 orders to 19.
- **Cost:** 2 orders and 9.76 m³ of chilled goods (140.72 m³ without S1-083, 130.96 with it). We accept it: a second missed day at one outlet a week before a festival is worse than a one-day deferral at two outlets served within the last two days. Every outlet with a deferred chilled order still gets its ambient order today.

## 4. Delivery windows

The booklet's time budgets leave out the drive back to the depot. On a clock that counts it, 74 of 77 stops arrive inside their window, including every first-trip and every ambient-vehicle stop. Among all 20 reefer plans that serve the same orders with the same trips, the plan was chosen for the fewest late stops on this clock (`timeline_best` in `src/task2b.py`; the earlier plan had 4). 3 stops, all on a reefer's second trip, would arrive at least 16, 24 and 87 minutes after close (S1-083, S1-035, S1-058). No reefer plan with these orders does better. That is the price of running the four reefers twice; the alternative is deferring those orders, and the booklet says a late arrival is still delivered. Warn those outlets.

**Recommendation.** Release reefer trucks VEH004 and VEH005 from the workshop: the same rules then serve all 26 chilled orders.
