# Task 2B appendix: sensitivity analysis

These supporting calculations are referenced from `task2b_policy.md`.

**Which limit binds.** Re-solving the reefer subproblem with each limit relaxed:

| Relaxation | Max chilled orders | Max chilled m³ |
|---|---|---|
| None | 21 | 143.8 |
| Fresh time budget removed | 22 | 152.7 |
| Reefer volume/weight caps ×10 | 23 | 167.5 |
| Both removed | 26 | 181.6 |

Per-trip capacity binds harder than time, but they bind *jointly*. The bottleneck is the **4-reefer fleet**: 8 single-district trips.

## Recommendation to operations

**Expedite workshop reefers.** Re-solving the reefer subproblem exactly:

| Reefers added | Max chilled orders | Max chilled m³ |
|---|---|---|
| none | 21 / 26 | 143.8 |
| VEH004 (33.4 m³) | 24 / 26 | ≥ 171.2 |
| VEH004 + VEH005 | 26 / 26 | 181.6 |

With both released, nothing chilled needs deferring. The Style/Tech mall window (10:00–12:00) is met on the indicative timeline. Only 10 of the 24 available ambient vehicles are used, so 14 remain as same-day reserve.
