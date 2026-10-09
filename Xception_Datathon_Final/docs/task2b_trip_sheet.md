# Task 2B: trip sheet and per-order decisions (Scenario S1, Peliyagoda)

Source files: `submissions/submission_task2b.csv`, `docs/task2b_records/task2b_trips.csv`, `docs/task2b_records/task2b_timeline.csv` and the scenario files. The policy is in `task2b_policy.md`.

**Totals.** 77 of 85 orders served, 8 deferred; 27 trips on 17 vehicles (4 refrigerated, 13 ambient) of 28 available. Refrigerated vehicles at Peliyagoda: 9 (7 trucks, 2 vans), of which 4 available and 5 in the workshop.

## 1. Trip sheet

Stops are listed in visiting order (window close order, as on the indicative timeline). Trip minutes follow the formula in the Challenge Booklet, whose time budgets already allow for the return journey: outbound + inter-stop x (stops - 1) + handling allowances. "Leaves" is the indicative depot departure. **late** marks a stop that arrives after its window closes on the indicative timeline, an additional check that places the return drive on the clock before a second trip; the minutes are lower bounds.

| Vehicle | Type | Trip | Brand, district | Leaves | Stops in order (order, outlet) | Trip min | Volume m³ (fill) | Weight kg (fill) |
|---|---|---|---|---|---|---|---|---|
| VEH003 | reefer truck | 1 | Fresh, Gampaha | 03:30 | S1-038 OUT032, S1-028 OUT026 | 76 | 20.78 of 26.4 (79%) | 4,027 of 5,510 (73%) |
| VEH003 | reefer truck | 2 | Fresh, Puttalam | 05:23 | S1-083 OUT074 (**late 16 min**) | 188 | 8.66 of 26.4 (33%) | 1,589 of 5,510 (29%) |
| VEH006 | reefer truck | 1 | Fresh, Colombo | 03:30 | S1-009 OUT005, S1-016 OUT009, S1-007 OUT004, S1-012 OUT007 | 110 | 31.68 of 33.4 (95%) | 5,497 of 6,840 (80%) |
| VEH006 | reefer truck | 2 | Fresh, Gampaha | 06:34 | S1-041 OUT034, S1-031 OUT028, S1-033 OUT029, S1-035 OUT030 (**late 24 min**) | 125 | 27.28 of 33.4 (82%) | 4,708 of 6,840 (69%) |
| VEH007 | reefer truck | 1 | Fresh, Kalutara | 03:30 | S1-046 OUT043, S1-051 OUT046, S1-048 OUT044 | 134 | 16.03 of 19.4 (83%) | 2,930 of 3,610 (81%) |
| VEH007 | reefer truck | 2 | Fresh, Galle | 07:14 | S1-058 OUT054 (**late 87 min**) | 118 | 16.52 of 19.4 (85%) | 2,742 of 3,610 (76%) |
| VEH008 | ambient truck | 1 | Fresh, Galle | 03:30 | S1-057 OUT054, S1-059 OUT055, S1-052 OUT050, S1-053 OUT051, S1-055 OUT053 | 217 | 11.51 of 22.0 (52%) | 2,154 of 3,800 (57%) |
| VEH008 | ambient truck | 2 | Style, Galle | 09:00 | S1-060 OUT056, S1-061 OUT057 | 217 | 19.68 of 22.0 (89%) | 1,316 of 3,800 (35%) |
| VEH009 | ambient truck | 1 | Fresh, Colombo | 03:30 | S1-020 OUT013, S1-008 OUT005, S1-010 OUT006, S1-018 OUT011, S1-022 OUT014 | 133 | 18.82 of 30.0 (63%) | 3,737 of 5,800 (64%) |
| VEH009 | ambient truck | 2 | Tech, Kurunegala | 09:00 | S1-080 OUT072 | 170 | 3.72 of 30.0 (12%) | 1,006 of 5,800 (17%) |
| VEH010 | ambient truck | 1 | Fresh, Kurunegala | 03:30 | S1-072 OUT066 | 142 | 2.10 of 34.0 (6%) | 382 of 6,500 (6%) |
| VEH010 | ambient truck | 2 | Style, Kurunegala | 09:00 | S1-079 OUT071 | 173 | 9.38 of 34.0 (28%) | 532 of 6,500 (8%) |
| VEH011 | ambient truck | 1 | Fresh, Gampaha | 03:30 | S1-029 OUT027, S1-026 OUT025, S1-027 OUT026, S1-030 OUT028, S1-034 OUT030 | 150 | 11.36 of 38.0 (30%) | 2,162 of 7,200 (30%) |
| VEH011 | ambient truck | 2 | Tech, Matara | 09:00 | S1-069 OUT064 | 180 | 1.55 of 38.0 (4%) | 478 of 7,200 (7%) |
| VEH013 | ambient truck | 1 | Fresh, Gampaha | 03:30 | S1-040 OUT034, S1-037 OUT032, S1-032 OUT029, S1-036 OUT031, S1-039 OUT033 | 148 | 21.20 of 30.0 (71%) | 3,844 of 5,800 (66%) |
| VEH013 | ambient truck | 2 | Tech, Colombo | 09:00 | S1-023 OUT022, S1-024 OUT023, S1-025 OUT024 | 193 | 12.78 of 30.0 (43%) | 4,158 of 5,800 (72%) |
| VEH014 | ambient truck | 1 | Fresh, Puttalam | 03:30 | S1-081 OUT073, S1-082 OUT074, S1-084 OUT075 | 266 | 6.86 of 38.0 (18%) | 1,271 of 7,200 (18%) |
| VEH015 | ambient truck | 1 | Fresh, Kalutara | 03:30 | S1-043 OUT041, S1-050 OUT046, S1-044 OUT042, S1-049 OUT045 | 160 | 10.90 of 22.0 (50%) | 2,057 of 3,800 (54%) |
| VEH020 | ambient truck | 1 | Fresh, Galle | 03:30 | S1-054 OUT052 | 119 | 3.79 of 34.0 (11%) | 579 of 6,500 (9%) |
| VEH024 | ambient truck | 1 | Fresh, Kurunegala | 03:30 | S1-074 OUT067, S1-070 OUT065, S1-076 OUT068, S1-077 OUT069 | 244 | 9.46 of 34.0 (28%) | 1,869 of 6,500 (29%) |
| VEH028 | ambient truck | 1 | Fresh, Kalutara | 03:30 | S1-045 OUT043, S1-042 OUT040, S1-047 OUT044 | 135 | 6.98 of 24.0 (29%) | 1,263 of 4,200 (30%) |
| VEH030 | ambient truck | 1 | Fresh, Matara | 03:30 | S1-065 OUT061, S1-062 OUT059, S1-063 OUT060, S1-066 OUT062 | 227 | 11.34 of 34.0 (33%) | 2,165 of 6,500 (33%) |
| VEH032 | ambient truck | 1 | Fresh, Colombo | 03:30 | S1-013 OUT008, S1-017 OUT010, S1-015 OUT009, S1-011 OUT007, S1-019 OUT012 | 132 | 14.94 of 24.0 (62%) | 2,659 of 4,200 (63%) |
| VEH036 | reefer van | 1 | Fresh, Colombo | 03:30 | S1-001 OUT001, S1-003 OUT002 | 64 | 4.29 of 7.0 (61%) | 778 of 1,040 (75%) |
| VEH036 | reefer van | 2 | Fresh, Colombo | 06:10 | S1-005 OUT003, S1-014 OUT008 | 63 | 5.73 of 7.0 (82%) | 1,032 of 1,040 (99%) |
| VEH038 | ambient van | 1 | Fresh, Colombo | 03:30 | S1-000 OUT001, S1-004 OUT003, S1-002 OUT002, S1-006 OUT004 | 112 | 3.72 of 9.0 (41%) | 695 of 1,200 (58%) |
| VEH038 | ambient van | 2 | Style, Matara | 09:00 | S1-068 OUT063 | 183 | 7.49 of 9.0 (83%) | 469 of 1,200 (39%) |

**Daily time budgets used per vehicle** (Fresh 270 min; Style and Tech combined 480 min)

| Vehicle | Fresh minutes of 270 | Style/Tech minutes of 480 |
|---|---|---|
| VEH003 | 264 | - |
| VEH006 | 235 | - |
| VEH007 | 252 | - |
| VEH008 | 217 | 217 |
| VEH009 | 133 | 170 |
| VEH010 | 142 | 173 |
| VEH011 | 150 | 180 |
| VEH013 | 148 | 193 |
| VEH014 | 266 | - |
| VEH015 | 160 | - |
| VEH020 | 119 | - |
| VEH024 | 244 | - |
| VEH028 | 135 | - |
| VEH030 | 227 | - |
| VEH032 | 132 | - |
| VEH036 | 127 | - |
| VEH038 | 112 | 183 |

## 2. Decision for every order

"Days" is `days_since_last_served`; "Def. yest." is `deferred_yesterday`.

| Order | Outlet | Brand | District | Temp | m³ | kg | Days | Def. yest. | Vehicle, trip | Decision and reason |
|---|---|---|---|---|---|---|---|---|---|---|
| S1-000 | OUT001 | Fresh | Colombo | ambient | 0.50 | 98 | 1 | 0 | VEH038, 1 | Served |
| S1-001 | OUT001 | Fresh | Colombo | chilled | 2.44 | 449 | 2 | 0 | VEH036, 1 | Served: forced by rule 2 (chilled, van-only: only VEH036 can carry it) |
| S1-002 | OUT002 | Fresh | Colombo | ambient | 0.67 | 131 | 2 | 0 | VEH038, 1 | Served |
| S1-003 | OUT002 | Fresh | Colombo | chilled | 1.84 | 329 | 1 | 0 | VEH036, 1 | Served: forced by rule 2 (chilled, van-only: only VEH036 can carry it) |
| S1-004 | OUT003 | Fresh | Colombo | ambient | 0.87 | 161 | 1 | 0 | VEH038, 1 | Served |
| S1-005 | OUT003 | Fresh | Colombo | chilled | 1.73 | 318 | 2 | 0 | VEH036, 2 | Served: forced by rule 2 (chilled, van-only: only VEH036 can carry it) |
| S1-006 | OUT004 | Fresh | Colombo | ambient | 1.69 | 306 | 1 | 0 | VEH038, 1 | Served |
| S1-007 | OUT004 | Fresh | Colombo | chilled | 2.92 | 568 | 1 | 0 | VEH006, 1 | Served |
| S1-008 | OUT005 | Fresh | Colombo | ambient | 3.63 | 752 | 1 | 0 | VEH009, 1 | Served |
| S1-009 | OUT005 | Fresh | Colombo | chilled | 10.09 | 1,697 | 2 | 0 | VEH006, 1 | Served |
| S1-010 | OUT006 | Fresh | Colombo | ambient | 4.37 | 799 | 2 | 0 | VEH009, 1 | Served |
| S1-011 | OUT007 | Fresh | Colombo | ambient | 5.70 | 1,046 | 1 | 0 | VEH032, 1 | Served |
| S1-012 | OUT007 | Fresh | Colombo | chilled | 11.72 | 1,991 | 2 | 0 | VEH006, 1 | Served |
| S1-013 | OUT008 | Fresh | Colombo | ambient | 2.18 | 401 | 1 | 0 | VEH032, 1 | Served |
| S1-014 | OUT008 | Fresh | Colombo | chilled | 4.00 | 714 | 1 | 0 | VEH036, 2 | Served |
| S1-015 | OUT009 | Fresh | Colombo | ambient | 2.00 | 334 | 1 | 0 | VEH032, 1 | Served |
| S1-016 | OUT009 | Fresh | Colombo | chilled | 6.94 | 1,241 | 1 | 0 | VEH006, 1 | Served |
| S1-017 | OUT010 | Fresh | Colombo | ambient | 2.59 | 415 | 2 | 0 | VEH032, 1 | Served |
| S1-018 | OUT011 | Fresh | Colombo | ambient | 2.64 | 564 | 2 | 0 | VEH009, 1 | Served |
| S1-019 | OUT012 | Fresh | Colombo | ambient | 2.48 | 464 | 2 | 0 | VEH032, 1 | Served |
| S1-020 | OUT013 | Fresh | Colombo | ambient | 6.27 | 1,265 | 2 | 1 | VEH009, 1 | Served: forced by rule 1 (deferred yesterday) |
| S1-021 | OUT013 | Fresh | Colombo | chilled | 9.90 | 2,007 | 1 | 0 | - | Deferred: refrigerated space. Its 9.90 m³ exceeds the space remaining on every reefer trip to Colombo (1.72 m³ on VEH006 trip 1; 2.71 m³ on VEH036 trip 1; 1.27 m³ on VEH036 trip 2), and every reefer already runs two trips |
| S1-022 | OUT014 | Fresh | Colombo | ambient | 1.90 | 357 | 2 | 0 | VEH009, 1 | Served |
| S1-023 | OUT022 | Tech | Colombo | ambient | 5.39 | 1,696 | 5 | 1 | VEH013, 2 | Served: forced by rule 1 (deferred yesterday) |
| S1-024 | OUT023 | Tech | Colombo | ambient | 2.74 | 896 | 1 | 0 | VEH013, 2 | Served |
| S1-025 | OUT024 | Tech | Colombo | ambient | 4.65 | 1,566 | 5 | 1 | VEH013, 2 | Served: forced by rule 1 (deferred yesterday) |
| S1-026 | OUT025 | Fresh | Gampaha | ambient | 1.47 | 265 | 2 | 0 | VEH011, 1 | Served |
| S1-027 | OUT026 | Fresh | Gampaha | ambient | 2.30 | 421 | 1 | 0 | VEH011, 1 | Served |
| S1-028 | OUT026 | Fresh | Gampaha | chilled | 6.37 | 1,190 | 2 | 0 | VEH003, 1 | Served |
| S1-029 | OUT027 | Fresh | Gampaha | ambient | 1.99 | 376 | 2 | 0 | VEH011, 1 | Served |
| S1-030 | OUT028 | Fresh | Gampaha | ambient | 2.83 | 554 | 2 | 0 | VEH011, 1 | Served |
| S1-031 | OUT028 | Fresh | Gampaha | chilled | 6.88 | 1,210 | 2 | 0 | VEH006, 2 | Served |
| S1-032 | OUT029 | Fresh | Gampaha | ambient | 3.02 | 588 | 2 | 0 | VEH013, 1 | Served |
| S1-033 | OUT029 | Fresh | Gampaha | chilled | 6.23 | 1,037 | 1 | 0 | VEH006, 2 | Served |
| S1-034 | OUT030 | Fresh | Gampaha | ambient | 2.76 | 545 | 1 | 0 | VEH011, 1 | Served |
| S1-035 | OUT030 | Fresh | Gampaha | chilled | 7.43 | 1,203 | 2 | 0 | VEH006, 2 | Served |
| S1-036 | OUT031 | Fresh | Gampaha | ambient | 6.65 | 1,160 | 2 | 0 | VEH013, 1 | Served |
| S1-037 | OUT032 | Fresh | Gampaha | ambient | 4.65 | 821 | 1 | 0 | VEH013, 1 | Served |
| S1-038 | OUT032 | Fresh | Gampaha | chilled | 14.41 | 2,837 | 2 | 1 | VEH003, 1 | Served: forced by rule 1 (deferred yesterday) |
| S1-039 | OUT033 | Fresh | Gampaha | ambient | 3.50 | 611 | 1 | 0 | VEH013, 1 | Served |
| S1-040 | OUT034 | Fresh | Gampaha | ambient | 3.38 | 664 | 1 | 0 | VEH013, 1 | Served |
| S1-041 | OUT034 | Fresh | Gampaha | chilled | 6.74 | 1,258 | 2 | 1 | VEH006, 2 | Served: forced by rule 1 (deferred yesterday) |
| S1-042 | OUT040 | Fresh | Kalutara | ambient | 3.43 | 618 | 1 | 0 | VEH028, 1 | Served |
| S1-043 | OUT041 | Fresh | Kalutara | ambient | 2.13 | 416 | 1 | 0 | VEH015, 1 | Served |
| S1-044 | OUT042 | Fresh | Kalutara | ambient | 5.22 | 1,021 | 1 | 0 | VEH015, 1 | Served |
| S1-045 | OUT043 | Fresh | Kalutara | ambient | 1.33 | 226 | 3 | 1 | VEH028, 1 | Served: forced by rule 1 (deferred yesterday) |
| S1-046 | OUT043 | Fresh | Kalutara | chilled | 5.08 | 951 | 2 | 0 | VEH007, 1 | Served |
| S1-047 | OUT044 | Fresh | Kalutara | ambient | 2.22 | 420 | 1 | 0 | VEH028, 1 | Served |
| S1-048 | OUT044 | Fresh | Kalutara | chilled | 5.02 | 907 | 1 | 0 | VEH007, 1 | Served |
| S1-049 | OUT045 | Fresh | Kalutara | ambient | 1.91 | 333 | 1 | 0 | VEH015, 1 | Served |
| S1-050 | OUT046 | Fresh | Kalutara | ambient | 1.63 | 287 | 3 | 1 | VEH015, 1 | Served: forced by rule 1 (deferred yesterday) |
| S1-051 | OUT046 | Fresh | Kalutara | chilled | 5.93 | 1,072 | 1 | 0 | VEH007, 1 | Served |
| S1-052 | OUT050 | Fresh | Galle | ambient | 2.59 | 525 | 2 | 0 | VEH008, 1 | Served |
| S1-053 | OUT051 | Fresh | Galle | ambient | 1.38 | 294 | 2 | 0 | VEH008, 1 | Served |
| S1-054 | OUT052 | Fresh | Galle | ambient | 3.79 | 579 | 1 | 0 | VEH020, 1 | Served |
| S1-055 | OUT053 | Fresh | Galle | ambient | 1.00 | 186 | 1 | 0 | VEH008, 1 | Served |
| S1-056 | OUT053 | Fresh | Galle | chilled | 3.75 | 671 | 2 | 0 | - | Deferred: refrigerated space. Its 3.75 m³ exceeds the space remaining on every reefer trip to Galle (2.88 m³ on VEH007 trip 2), and every reefer already runs two trips |
| S1-057 | OUT054 | Fresh | Galle | ambient | 4.31 | 747 | 1 | 0 | VEH008, 1 | Served |
| S1-058 | OUT054 | Fresh | Galle | chilled | 16.52 | 2,742 | 1 | 0 | VEH007, 2 | Served |
| S1-059 | OUT055 | Fresh | Galle | ambient | 2.24 | 401 | 2 | 0 | VEH008, 1 | Served |
| S1-060 | OUT056 | Style | Galle | ambient | 7.86 | 517 | 1 | 0 | VEH008, 2 | Served |
| S1-061 | OUT057 | Style | Galle | ambient | 11.82 | 799 | 1 | 0 | VEH008, 2 | Served |
| S1-062 | OUT059 | Fresh | Matara | ambient | 3.39 | 562 | 2 | 0 | VEH030, 1 | Served |
| S1-063 | OUT060 | Fresh | Matara | ambient | 2.30 | 464 | 1 | 0 | VEH030, 1 | Served |
| S1-064 | OUT060 | Fresh | Matara | chilled | 6.78 | 1,278 | 1 | 0 | - | Deferred: refrigerated time. No reefer trip goes to Matara (a one-stop trip there takes 152 of the 270 Fresh minutes), and every reefer already runs two trips |
| S1-065 | OUT061 | Fresh | Matara | ambient | 2.23 | 461 | 1 | 0 | VEH030, 1 | Served |
| S1-066 | OUT062 | Fresh | Matara | ambient | 3.42 | 678 | 2 | 0 | VEH030, 1 | Served |
| S1-067 | OUT062 | Fresh | Matara | chilled | 5.19 | 930 | 1 | 0 | - | Deferred: refrigerated time. No reefer trip goes to Matara (a one-stop trip there takes 152 of the 270 Fresh minutes), and every reefer already runs two trips |
| S1-068 | OUT063 | Style | Matara | ambient | 7.49 | 469 | 5 | 1 | VEH038, 2 | Served: forced by rule 1 (deferred yesterday) |
| S1-069 | OUT064 | Tech | Matara | ambient | 1.55 | 478 | 1 | 0 | VEH011, 2 | Served |
| S1-070 | OUT065 | Fresh | Kurunegala | ambient | 2.60 | 505 | 1 | 0 | VEH024, 1 | Served |
| S1-071 | OUT065 | Fresh | Kurunegala | chilled | 12.04 | 2,219 | 1 | 0 | - | Deferred: refrigerated time. No reefer trip goes to Kurunegala (a one-stop trip there takes 142 of the 270 Fresh minutes), and every reefer already runs two trips |
| S1-072 | OUT066 | Fresh | Kurunegala | ambient | 2.10 | 382 | 1 | 0 | VEH010, 1 | Served |
| S1-073 | OUT066 | Fresh | Kurunegala | chilled | 5.77 | 1,049 | 1 | 0 | - | Deferred: refrigerated time. No reefer trip goes to Kurunegala (a one-stop trip there takes 142 of the 270 Fresh minutes), and every reefer already runs two trips |
| S1-074 | OUT067 | Fresh | Kurunegala | ambient | 2.35 | 434 | 1 | 0 | VEH024, 1 | Served |
| S1-075 | OUT067 | Fresh | Kurunegala | chilled | 7.24 | 1,325 | 2 | 0 | - | Deferred: refrigerated time. No reefer trip goes to Kurunegala (a one-stop trip there takes 142 of the 270 Fresh minutes), and every reefer already runs two trips |
| S1-076 | OUT068 | Fresh | Kurunegala | ambient | 2.03 | 426 | 2 | 0 | VEH024, 1 | Served |
| S1-077 | OUT069 | Fresh | Kurunegala | ambient | 2.48 | 504 | 1 | 0 | VEH024, 1 | Served |
| S1-078 | OUT070 | Style | Kurunegala | ambient | 40.66 | 2,562 | 2 | 0 | - | Deferred: 40.66 m³ exceeds the largest available vehicle (38.0 m³); cannot be split |
| S1-079 | OUT071 | Style | Kurunegala | ambient | 9.38 | 532 | 5 | 1 | VEH010, 2 | Served: forced by rule 1 (deferred yesterday) |
| S1-080 | OUT072 | Tech | Kurunegala | ambient | 3.72 | 1,006 | 1 | 0 | VEH009, 2 | Served |
| S1-081 | OUT073 | Fresh | Puttalam | ambient | 2.38 | 402 | 1 | 0 | VEH014, 1 | Served |
| S1-082 | OUT074 | Fresh | Puttalam | ambient | 2.62 | 532 | 1 | 0 | VEH014, 1 | Served |
| S1-083 | OUT074 | Fresh | Puttalam | chilled | 8.66 | 1,589 | 5 | 1 | VEH003, 2 | Served: forced by rule 1 (deferred yesterday) |
| S1-084 | OUT075 | Fresh | Puttalam | ambient | 1.86 | 337 | 1 | 0 | VEH014, 1 | Served |
