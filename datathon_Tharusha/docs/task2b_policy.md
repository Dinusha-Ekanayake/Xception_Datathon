# Task 2B: peak-day allocation policy (Scenario S1, Peliyagoda)

**Result:** 77 of 85 orders served and 8 deferred. 318.5 of 409.9 m³ delivered, including 130.96 of 181.6 m³ of chilled. 27 trips on 14 vehicles.
- The plan passes `check_allocation.py`, which checks all 7 booklet rules.
- With Fresh trips starting at 03:30, no stop arrives after its delivery window closes.

## 1. What limits service today

| Resource | Demand | Available | Verdict |
|---|---|---|---|
| Chilled (reefer) | 26 orders, **181.6 m³**, 7 districts | 4 reefers (VEH003/006/007, van VEH036): 86.2 m³ per trip wave, 2 trips and 270 Fresh min each | **Binding** |
| Ambient Fresh + Style/Tech | 59 orders, 228 m³ | 22 ambient trucks + 2 ambient vans | Slack |
| S1-078 (Style, 40.66 m³) | 1 order | Largest vehicle 38.0 m³; orders cannot be split | **Impossible** |

**Trip time** = outbound + inter-stop × (n − 1) + Σ allowance. For example, a Puttalam chilled trip takes 173 + 15 = 188 min, which leaves that reefer only 82 Fresh minutes. The far districts (Puttalam, Matara, Kurunegala, Galle) allow roughly one far trip per reefer.

**Exact bound**
Chilled orders ride only reefers (rule 2), and every ambient order except S1-078 fits the ambient fleet, so the problem decomposes exactly. CP-SAT, solved to optimality, serves at most **21 of 26 chilled** (143.8 m³) plus **58 ambient**. **79 is therefore the maximum** any feasible plan can serve.

**Which limit binds.** Removing the time budget recovers 1 chilled order, and removing reefer capacity recovers 2. The two limits bind jointly, so the bottleneck is the **4-reefer fleet** (8 single-district trips). See `task2b_appendix.md`.

## 2. Priority policy (lexicographic, solved exactly with CP-SAT)

1. **No outlet fails twice.** All 10 orders with `deferred_yesterday = 1` are served. This also covers every order unserved for 3+ days.
2. **Protect access-exclusive orders.** The 3 van-only chilled orders (Colombo) can be reached only by VEH036, which makes two short trips.
3. **Maximise orders served.** Each order is a store's trading day.
4. **Maximise chilled m³.** Dairy and meat are perishable, and festival demand is rising.
5. **Fewest trips, then vehicles, found within the solver budget.** Stages 1–4, which decide what is served, are proven optimal.

Realism: at most 5 Fresh stops per trip. Stops that would arrive late on a 03:30 start are forbidden, and the plan is re-solved.

## 3. Deferrals: unavoidable vs chosen, and their cost

| Order | District | m³ | Days since last served | Reason |
|---|---|---|---|---|
| S1-078 (Style) | Kurunegala | 40.66 | 2 | **Unavoidable**: larger than any vehicle. Split the order at entry or hire a truck. |
| S1-021 (chilled) | Colombo | 9.90 | 1 | Reefer shortfall. OUT013's ambient order is served. |
| S1-056 (chilled) | Galle | 3.75 | 2 | Reefer shortfall |
| S1-064, S1-067 (chilled) | Matara | 6.78, 5.19 | 1, 1 | Reefer shortfall |
| S1-071, S1-073, S1-075 (chilled) | Kurunegala | 12.04, 5.77, 7.24 | 1, 1, 2 | Reefer shortfall |

- **Unavoidable (6):** S1-078, plus 5 chilled orders, because any plan serves at most 21 of 26 chilled.
- **Chosen (2 chilled):** these are the price of rule 1. Serving S1-083 (Puttalam; deferred yesterday, 5 days unserved) ties up a reefer for 188 of its 270 minutes, which cuts the chilled maximum from 21 to 19.
- **The cost:** the 79-order plan would serve 9.8 m³ more chilled but fail OUT074 for a second consecutive day. A repeated stock-out one week before a festival is worse than two one-day deferrals at outlets served yesterday. All 7 affected outlets still get their ambient order today. Tomorrow, the deferred chilled orders move to the top of the queue.

**Recommendation:** release VEH004 and VEH005 from the workshop. With both released, all 26 chilled orders can be served (`task2b_appendix.md`).
