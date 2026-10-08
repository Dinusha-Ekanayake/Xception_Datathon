"""Slide content and narration for the Datathon demo video. Every figure comes from datathon_final_v3."""

ARCH = r"E:\Projects\Temp\datathon_final_v3\docs\architecture_1.png"

SLIDES = [
    dict(
        kicker="Tech-Triathlon 2026 · Datathon",
        title="Planning intelligence for Waypoint Group",
        bullets=["Team Xception",
                 "Task 1: service time and lateness per delivery",
                 "Task 2A: ten-week depot demand forecast",
                 "Task 2B: peak day fleet allocation"],
        say=("Hello, we are team Xception. This is our Datathon solution for Waypoint Group. "
             "We built three things a dispatcher can use before the trucks leave: "
             "a prediction of service time and lateness for every delivery, "
             "a ten week demand forecast for each depot and brand, "
             "and an allocation plan for a peak day when demand exceeds the fleet."),
    ),
    dict(
        kicker="Architecture",
        title="One pipeline from raw CSVs to predictions",
        image=ARCH,
        say=("Everything runs from the raw files in one Python package. "
             "We join orders to route legs, construct the labels, build features from planned times "
             "and the general tables, then train the Task 1 models and the demand model. "
             "Task 2B is solved with an optimisation model rather than machine learning. "
             "The final notebook reloads the saved models and reproduces every submitted prediction exactly."),
    ),
    dict(
        kicker="Label construction",
        title="Service time starts when the window opens",
        bullets=["Join: 91,894 orders to 91,894 route legs, one to one",
                 "service = leave time − max(arrival, window open)",
                 "Raw dwell rises 0.93 min for every minute an early truck waits",
                 "late = arrival strictly after window close · base rate 19.6%",
                 "Residual service: −0.062 just before close, +0.166 just after"],
        say=("Neither target is given, so label construction mattered most. "
             "We joined every dispatched order to exactly one route leg. "
             "A truck that arrives early waits for the window to open, so we measure service time from "
             "the later of arrival and window opening. The evidence: raw dwell time rises almost minute for minute "
             "with the waiting time, which our definition removes. "
             "A delivery is late when it arrives strictly after the window closes, about one in five. "
             "Service time also jumps right at the closing time, which confirms that boundary."),
    ),
    dict(
        kicker="What the data showed",
        title="Structure we found and used",
        bullets=["Planned travel = distance ÷ free-flow speed, exactly",
                 "Actual travel scales with hourly traffic and the day's road disruption",
                 "Delays carry forward from stop to stop along a route",
                 "Service time stays about 6% higher 1 to 2 days after payday",
                 "24 never-run orders recovered from gaps in the order IDs"],
        say=("Exploring the data showed how the plan and reality differ. "
             "Planned travel is distance over free flow speed. Actual travel scales with traffic for the hour "
             "and the road disruption for that day and district, and a late start carries forward along the route. "
             "Service time rises for two days after payday. "
             "For demand, we found twenty four never dispatched orders hidden as gaps in the order IDs, and counted them."),
    ),
    dict(
        kicker="Task 1 · model",
        title="A route simulator combined with gradient boosting",
        bullets=["Monte Carlo simulator replays each planned route 1,000 times",
                 "Simulated delays feed LightGBM, XGBoost and CatBoost models",
                 "Two pipelines blended: lateness 0.4 / 0.6, service 0.3 / 0.7",
                 "Validated on two time folds, never random splits"],
        say=("For Task 1 we simulate each planned route a thousand times, drawing start delays, travel noise "
             "and service times, and carrying delays from stop to stop. "
             "The share of runs that arrive after closing is a lateness probability. "
             "These simulated features feed gradient boosted models, and two pipelines are blended. "
             "We validated only on later time periods, never on random splits."),
    ),
    dict(
        kicker="Task 1 · results",
        title="Validation on two held-out periods",
        table=[["", "Baseline", "Our model"],
               ["Lateness log loss", "0.523 / 0.408", "0.151 / 0.128"],
               ["Lateness AUC", "0.50", "0.979 / 0.978"],
               ["Service MAE (min)", "6.47 / 7.09", "3.55 / 3.72"]],
        note="Baseline: dispatcher's service allowance and the training late rate.",
        say=("On two held out periods, lateness log loss falls from about point five to point one five, "
             "with an area under the curve near point nine eight. "
             "Service time error falls from about six and a half minutes, using the dispatcher's allowance, "
             "to about three and a half. "
             "Road disruption is a strong driver, so we also ship a model without it for days when it is not known."),
    ),
    dict(
        kicker="Task 2A · demand",
        title="Order schedule × volume per order",
        bullets=["Every order counted once, in the ISO week of its order date",
                 "Fixed weekday schedules per outlet; closed days produce no orders",
                 "Volume per order: payday, monsoon, festival ramps, trend",
                 "Backtest, 25 origins: total WAPE 3.05% vs 3.76% benchmark",
                 "Fresh chilled WAPE 2.12% vs 4.23%; better at all 25 origins"],
        say=("For demand, each outlet orders on a fixed weekly schedule, so we forecast the number of orders from "
             "the calendar and multiply by a regression for volume per order, with payday, monsoon and festival effects. "
             "Closed days produce no orders. "
             "Over twenty five backtests, total error is about three percent and chilled error about two percent, "
             "better than our earlier model at every one."),
    ),
    dict(
        kicker="Task 2B · the limit",
        title="Refrigerated trucks decide the peak day",
        table=[["Resource", "Demand", "Available"],
               ["Reefers", "26 chilled orders, 181.6 m³", "4 trucks, 86.2 m³ per round"],
               ["Ambient fleet", "59 orders, 228.2 m³", "24 trucks, 11 left idle"],
               ["Order S1-078", "40.66 m³, cannot split", "Largest truck 38.0 m³"]],
        say=("On the festival peak day, the limit is refrigeration. Twenty six chilled orders need a hundred and eighty "
             "cubic metres, but only four refrigerated trucks are available, carrying eighty six per round. "
             "The ambient fleet has spare trucks. One Style order is larger than any vehicle."),
    ),
    dict(
        kicker="Task 2B · the plan",
        title="77 served, every rule met, every choice explained",
        bullets=["Rule 1: no outlet skipped two days running (10 orders protected)",
                 "77 of 85 served · 130.96 m³ chilled · 27 trips on 17 vehicles · organisers' checker PASSED",
                 "6 deferrals unavoidable; 2 chosen to serve Puttalam, 5 days unserved",
                 "Cost of that choice: 2 orders and 9.76 m³ of chilled goods",
                 "Release two workshop reefers and all 26 chilled orders fit"],
        say=("Our first rule is that no outlet is skipped two days running. "
             "Solving in strict priority order, we serve seventy seven of eighty five orders, with every booklet rule met. "
             "Seventy nine is the most any plan can serve. We chose seventy seven so a Puttalam outlet "
             "unserved for five days gets its delivery, at a cost of two orders and under ten cubic metres. "
             "Our recommendation: release two reefers from the workshop, and every chilled order fits."),
    ),
    dict(
        kicker="Challenges",
        title="What was hard, and how we handled it",
        bullets=["Comparing models fairly: re-scored on identical data and formulas",
                 "Road disruption known only on the day: fallback model, cost measured",
                 "Stricter timeline with the drive back: late stops minimised to 3",
                 "Checking every reported number against the raw data"],
        say=("Our main challenges. First, comparing candidate models fairly: two approaches reported very different "
             "errors because they used different formulas, so we re-scored both on identical data. "
             "Second, road disruption is only known on the day, so we measured what it costs to go without it. "
             "Third, the plan meets the booklet's time budgets, and we added a stricter check that counts the drive back to the depot: among equally good plans we picked the one with the fewest late arrivals, and we report the three that remain. "
             "Finally, we checked every reported number against the raw data."),
    ),
    dict(
        kicker="Summary",
        title="Predictions a dispatcher can act on",
        bullets=["Which stops will be late, before the truck leaves",
                 "How much capacity each depot needs over the next ten weeks",
                 "Which orders to defer on a peak day, and why",
                 "Thank you · Team Xception"],
        say=("In short: a dispatcher can see which stops will be late before the trucks leave, "
             "plan capacity ten weeks ahead, and defer orders on a peak day with a clear reason. "
             "Thank you."),
    ),
]
