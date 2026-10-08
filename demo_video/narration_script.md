# Datathon demo video: narration script

Total about 4.9 minutes (730 words). Read it in your own voice over the slides in `slides/`.

## 1. Planning intelligence for Waypoint Group  (   0s -   22s)

Hello, we are team Xception. This is our Datathon solution for Waypoint Group. We built three things a dispatcher can use before the trucks leave: a prediction of service time and lateness for every delivery, a ten week demand forecast for each depot and brand, and an allocation plan for a peak day when demand exceeds the fleet.

## 2. One pipeline from raw CSVs to predictions  (  22s -   49s)

Everything runs from the raw files in one Python package. We join orders to route legs, construct the labels, build features from planned times and the general tables, then train the Task 1 models and the demand model. Task 2B is solved with an optimisation model rather than machine learning. The final notebook reloads the saved models and reproduces every submitted prediction exactly.

## 3. Service time starts when the window opens  (  49s -   85s)

Neither target is given, so label construction mattered most. We joined every dispatched order to exactly one route leg. A truck that arrives early waits for the window to open, so we measure service time from the later of arrival and window opening. The evidence: raw dwell time rises almost minute for minute with the waiting time, which our definition removes. A delivery is late when it arrives strictly after the window closes, about one in five. Service time also jumps right at the closing time, which confirms that boundary.

## 4. Structure we found and used  (  85s -  113s)

Exploring the data showed how the plan and reality differ. Planned travel is distance over free flow speed. Actual travel scales with traffic for the hour and the road disruption for that day and district, and a late start carries forward along the route. Service time rises for two days after payday. For demand, we found twenty four never dispatched orders hidden as gaps in the order IDs, and counted them.

## 5. A route simulator combined with gradient boosting  ( 113s -  141s)

For Task 1 we simulate each planned route a thousand times, drawing start delays, travel noise and service times, and carrying delays from stop to stop. The share of runs that arrive after closing is a lateness probability. These simulated features feed gradient boosted models, and two pipelines are blended. We validated only on later time periods, never on random splits.

## 6. Validation on two held-out periods  ( 141s -  165s)

On two held out periods, lateness log loss falls from about point five to point one five, with an area under the curve near point nine eight. Service time error falls from about six and a half minutes, using the dispatcher's allowance, to about three and a half. Road disruption is a strong driver, so we also ship a model without it for days when it is not known.

## 7. Order schedule × volume per order  ( 165s -  192s)

For demand, each outlet orders on a fixed weekly schedule, so we forecast the number of orders from the calendar and multiply by a regression for volume per order, with payday, monsoon and festival effects. Closed days produce no orders. Over twenty five backtests, total error is about three percent and chilled error about two percent, better than our earlier model at every one.

## 8. Refrigerated trucks decide the peak day  ( 192s -  213s)

On the festival peak day, the limit is refrigeration. Twenty six chilled orders need a hundred and eighty cubic metres, but only four refrigerated trucks are available, carrying eighty six per round. The ambient fleet has spare trucks. One Style order is larger than any vehicle.

## 9. 77 served, every rule met, every choice explained  ( 213s -  244s)

Our first rule is that no outlet is skipped two days running. Solving in strict priority order, we serve seventy seven of eighty five orders, with every booklet rule met. Seventy nine is the most any plan can serve. We chose seventy seven so a Puttalam outlet unserved for five days gets its delivery, at a cost of two orders and under ten cubic metres. Our recommendation: release two reefers from the workshop, and every chilled order fits.

## 10. What was hard, and how we handled it  ( 244s -  283s)

Our main challenges. First, comparing candidate models fairly: two approaches reported very different errors because they used different formulas, so we re-scored both on identical data. Second, road disruption is only known on the day, so we measured what it costs to go without it. Third, the plan meets the booklet's time budgets, and we added a stricter check that counts the drive back to the depot: among equally good plans we picked the one with the fewest late arrivals, and we report the three that remain. Finally, we checked every reported number against the raw data.

## 11. Predictions a dispatcher can act on  ( 283s -  296s)

In short: a dispatcher can see which stops will be late before the trucks leave, plan capacity ten weeks ahead, and defer orders on a peak day with a clear reason. Thank you.
