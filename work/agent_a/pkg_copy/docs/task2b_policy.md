# Task 2B: peak-day allocation policy (Scenario S1, Peliyagoda)

**Result:** 77 of 85 orders served and 8 deferred. 318.5 of 409.9 m³ delivered, including 130.96 of 181.6 m³ of chilled. 27 trips on 14 vehicles.
- The plan passes `check_allocation.py`, which checks all 7 booklet rules.
- With Fresh trips starting at 03:30, no stop arrives after its delivery window closes.

## 1. What limits service today

| Resource | Demand | Available | Verdict |
|---|---|---|---|
| Chilled (reefer) | 26 orders, **181.6 m³**, 32.8 t across 7 districts | 4 reefers: VEH003, VEH006, VEH007 (trucks) and VEH036 (van); VEH001/002/004/005/035 are in the workshop. 86.2 m³ per trip wave, 2 trips each, 270 Fresh minutes each | **Binding** |
| Ambient Fresh + Style/Tech | 59 orders, 228 m³ | 22 ambient trucks + 2 ambient vans | Slack |
| Oversize order S1-078 (Style, Kurunegala, 40.66 m³) | | The largest vehicle in the whole fleet holds 38.0 m³, and orders cannot be split | **Impossible** |

**Trip time used in every check**
- Trip time = outbound + inter-stop × (n − 1) + Σ allowance.
- Example: a Puttalam chilled trip is 173 + 15 = 188 min, so that reefer has only 82 Fresh minutes left.
- The far districts (Puttalam 173, Matara 137, Kurunegala 127, Galle 103 min outbound) allow roughly one far trip per reefer.

**Exact bound**
- Chilled orders can only ride reefers (rule 2), and every ambient order except S1-078 fits the ambient fleet. The problem therefore decomposes exactly.
- CP-SAT, solved to optimality: at most **21 of 26 chilled orders** (143.8 m³) plus **58 ambient**, so **79 orders is the maximum** any feasible plan can serve.

**Which limit binds.** Re-solving the reefer subproblem with each limit relaxed:

| Relaxation | Max chilled orders | Max chilled m³ |
|---|---|---|
| None | 21 | 143.8 |
| Fresh time budget removed | 22 | 152.7 |
| Reefer volume/weight caps ×10 | 23 | 167.5 |
| Both removed | 26 | 181.6 |

Per-trip capacity binds harder than time, but they bind *jointly*. The bottleneck is the **4-reefer fleet**: 8 single-district trips.

## 2. Priority policy (lexicographic, solved exactly with CP-SAT)

1. **No outlet is failed twice.** Every order with `deferred_yesterday = 1` is served (10 orders: S1-020, 023, 025, 038, 041, 045, 050, 068, 079, 083). This also covers every order with `days_since_last_served ≥ 3`.
2. **Access-exclusive orders are protected.** The three van-only chilled orders (OUT001–003, Colombo) can be reached by only one vehicle, VEH036. They weigh 1,095.7 kg against its 1,040 kg capacity, so they get two short van trips.
3. **Maximise orders served.** Each order is a store's day of trade.
4. **Maximise chilled m³.** Dairy and meat are perishable, and festival demand is rising.
5. **Minimise trips, then vehicles.** This frees trucks and drivers as reserve on a peak day.

Realism constraint: at most 5 Fresh stops per trip. Any stop that would still arrive late on the 03:30 timeline gets its slot forbidden, and the plan is re-solved.

## 3. Deferrals: unavoidable vs chosen, and their cost

| Order | District | m³ | Days since last served | Reason |
|---|---|---|---|---|
| S1-078 (Style) | Kurunegala | 40.66 | 2 | **Unavoidable**: larger than any vehicle (38 m³). Recommend splitting at order entry or a hired 45 m³ truck. |
| S1-021 (chilled) | Colombo | 9.90 | 1 | Reefer shortfall. OUT013's ambient order is served. |
| S1-056 (chilled) | Galle | 3.75 | 2 | Reefer shortfall |
| S1-064, S1-067 (chilled) | Matara | 6.78, 5.19 | 1, 1 | Reefer shortfall |
| S1-071, S1-073, S1-075 (chilled) | Kurunegala | 12.04, 5.77, 7.24 | 1, 1, 2 | Reefer shortfall |

- **Unavoidable: 6 orders.** S1-078, plus 5 chilled orders, because any plan serves at most 21 of 26.
- **Chosen: 2 more chilled orders.** This is the price of rule 1. Serving S1-083 (Puttalam; deferred yesterday, 5 days unserved) ties up a reefer for 188 of its 270 minutes, which drops the chilled maximum from 21 to 19.
- **What the choice costs.** The 79-order plan would serve 140.7 m³ of chilled (+9.8 m³) but fail OUT074 for a second consecutive day. We judge a repeated stock-out at a Fresh outlet one week before a festival to be worse than two single-day deferrals at outlets served yesterday.
- **Why the chosen chilled deferrals are cheap.** None of them is deferred twice. All 7 affected outlets still receive their ambient Fresh order today, and 5 of the 7 were served yesterday.
- **Tomorrow.** The 7 deferred chilled orders become `deferred_yesterday = 1` and move to the top of the priority order.

## 4. Recommendation to operations

**Expedite workshop reefers.** Re-solving the reefer subproblem exactly:

| Reefers added | Max chilled orders | Max chilled m³ |
|---|---|---|
| none | 21 / 26 | 143.8 |
| VEH004 (33.4 m³) | 24 / 26 | ≥ 171.2 |
| VEH004 + VEH005 | 26 / 26 | 181.6 |

With both released, nothing chilled needs deferring. The Style/Tech mall window (10:00–12:00) is met on the indicative timeline. Only 10 of the 24 available ambient vehicles are used, so 14 remain as same-day reserve.
