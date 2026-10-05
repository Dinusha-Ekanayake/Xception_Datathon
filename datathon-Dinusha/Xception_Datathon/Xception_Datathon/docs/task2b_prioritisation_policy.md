# Task 2B — Peak-day allocation policy (Scenario S1, Peliyagoda) — Team Xception

**Result:** 77 of 85 orders served on 24 trips. All 7 feasibility rules pass our independent validator. **All 10 "recovery" orders are served.**

**What limits service is refrigerated capacity, in both space and time.**
* Chilled demand is 181.6 m³ (26 orders). The 4 available reefers (VEH003, VEH006, VEH007, VEH036) hold at most 172.4 m³ even on two full trips each.
* Time binds harder: Galle, Matara, Kurunegala and Puttalam need 103–173 min just to reach, so a reefer sent there cannot fit a second Fresh trip inside 270 min.
* Solving the exact model for maximum chilled volume shows **no feasible plan can deliver more than 139.2 m³**. **≥ 42.4 m³ of chilled deferral is unavoidable.**
* Ambient capacity is ample (22 ambient trucks), so every ambient order is served except one.

**Unavoidable deferrals**
* S1-078 (OUT070, Style, 40.66 m³) is larger than the biggest available vehicle (38 m³). It cannot be served whole, and orders may not be split.
* The chilled shortfall above.

**Priority policy (lexicographic)**
1. **Service recovery first:** outlets skipped yesterday or unserved ≥ 3 days are served before anything else. This includes sending VEH007 to Puttalam for an outlet that has waited 5 days.
2. **Then serve the most outlets.** Each deferred order is a store opening without its delivery.
3. Then urgency (days since last served), then perishable volume.
4. Then fewest trips and minutes, to save fuel and driver time.
* **Capacity reservation:** reefers carry only chilled goods and vans serve only van-only outlets. Ambient trucks are plentiful, so ambient freight on a reefer would waste the scarce asset.

**Reefer plan**

| Vehicle | Trip | District | Orders | m³ | Minutes |
|---|---|---|---|---|---|
| VEH003 | 1 | Gampaha | 3 | 19.9 | 101 |
| VEH003 | 2 | Kalutara | 3 | 16.0 | 134 |
| VEH006 | 1 | Gampaha | 3 | 28.2 | 100 |
| VEH006 | 2 | Colombo | 4 | 30.9 | 108 |
| VEH007 | 1 | Colombo | 2 | 14.6 | 64 |
| VEH007 | 2 | Puttalam | 1 | 8.7 | 188 |
| VEH036 | 1 | Colombo | 2 | 4.2 | 64 |
| VEH036 | 2 | Colombo | 1 | 1.8 | 40 |

**Deferred orders and why**

| Order | Outlet | District | Temp | m³ | Days since served | Reason |
|---|---|---|---|---|---|---|
| S1-056 | OUT053 | Galle | chilled | 3.8 | 2 | Reefer shortage — policy chose other chilled outlets |
| S1-058 | OUT054 | Galle | chilled | 16.5 | 1 | Reefer shortage — policy chose other chilled outlets |
| S1-064 | OUT060 | Matara | chilled | 6.8 | 1 | Reefer shortage — policy chose other chilled outlets |
| S1-067 | OUT062 | Matara | chilled | 5.2 | 1 | Reefer shortage — policy chose other chilled outlets |
| S1-071 | OUT065 | Kurunegala | chilled | 12.0 | 1 | Reefer shortage — policy chose other chilled outlets |
| S1-073 | OUT066 | Kurunegala | chilled | 5.8 | 1 | Reefer shortage — policy chose other chilled outlets |
| S1-075 | OUT067 | Kurunegala | chilled | 7.2 | 2 | Reefer shortage — policy chose other chilled outlets |
| S1-078 | OUT070 | Kurunegala | ambient | 40.7 | 2 | UNAVOIDABLE — larger than any available vehicle |

**What our choices cost**
* The volume-maximising plan would deliver 139.2 m³ chilled, 14.9 m³ more than ours. But it defers 1 recovery outlet(s), including one that would reach 6 days without a delivery.
* The "recovery → volume" alternative serves 76 orders (128.6 m³ chilled) against our 77 (124.3 m³). We prefer one more store served.
* Every deferred chilled outlet becomes a **protected recovery order tomorrow**. All of them are long-haul (Galle, Matara, Kurunegala), so tomorrow's plan should send reefers there first.

**Recommendation**
* 4 of 7 Peliyagoda reefer trucks are in the workshop. Returning **one** (e.g. VEH005) raises chilled service from 19 to 23 outlets and from 124.3 to 163.9 m³.
* Before a festival week, prioritise reefer repairs or hire one reefer.
* Split OUT070's Style order at order entry.
