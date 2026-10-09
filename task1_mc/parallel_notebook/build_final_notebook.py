"""Rebuild the Task 1 notebook in reader order:
setup → load → select → EDA (with preprocessing / cleaning, 2-sentence notes) → build model →
train → validate → compare → final model + test predictions → final inference cell.
Model, validation and comparison code is taken verbatim from the current, verified notebook."""
import nbformat as nbf

OLD = nbf.read("Task1_Parallel_Model.ipynb", 4)


def code_after(heading, n=None):
    i = next(k for k, c in enumerate(OLD.cells) if c.cell_type == "markdown" and c.source.startswith(heading))
    out = []
    for c in OLD.cells[i + 1:]:
        if c.cell_type == "markdown":
            break
        out.append(c.source)
    return out if n is None else out[n]


writefile_cells = [(c_md.source.splitlines()[0], c.source) for c_md, c in zip(OLD.cells, OLD.cells[1:])
                   if c.cell_type == "code" and c.source.startswith("%%writefile")]

cells = []
H = lambda t: cells.append(nbf.v4.new_markdown_cell(t))
C = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

# =============================================================================================
H("""# Task 1 · Predicting service time and lateness
For every planned delivery we predict how long unloading will take (`pred_service_min`) and the chance the truck arrives after the outlet's delivery window closes (`pred_late_prob`). This notebook walks from the raw files through cleaning, exploration, model training, validation on unseen weeks, and a comparison with alternative models.""")

H("## 1. Setup")
C(r'''
import os, sys, time, json, warnings
import numpy as np, pandas as pd, joblib
import matplotlib.pyplot as plt
import lightgbm as lgb
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss, roc_auc_score, mean_absolute_error, mean_squared_error
warnings.filterwarnings("ignore")
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)

DATA = next(p for p in ["../../data/", "../../../data/", "../data/", "data/"] if os.path.exists(p + "Test Data"))
PKG = next(p for p in ["../Xception_Task1_MonteCarlo/", "../"] if os.path.exists(p + "significance_rows.csv"))
OUT = "out/"; os.makedirs(OUT, exist_ok=True)
N_DRAWS = 500                                          # Monte Carlo runs per route
HOLD_START, HOLD_END = "2026-01-03", "2026-02-14"      # last 6 weeks of training data, kept for validation
T0 = time.time()
print(sys.executable, "| lightgbm", lgb.__version__, "| data:", DATA)
''')
C(code_after("## 2. Setup", 1))  # chart style + dotplot + savefig

# =============================================================================================
H("## 2. Load the data")
C(r'''
G = DATA + "General Data/"
orders_train = pd.read_csv(DATA + "Training Data/deliveries_train.csv")
legs_train   = pd.read_csv(DATA + "Training Data/route_legs_train.csv")
orders_test  = pd.read_csv(DATA + "Test Data/task1_test_inputs.csv")
legs_test    = pd.read_csv(DATA + "Test Data/route_legs_test.csv")
outlets, calendar = pd.read_csv(G + "outlets.csv"), pd.read_csv(G + "calendar.csv")
road, traffic = pd.read_csv(G + "road_conditions.csv"), pd.read_csv(G + "traffic_speed.csv")
allowance, district_travel = pd.read_csv(G + "service_allowance.csv"), pd.read_csv(G + "district_travel.csv")
vehicles = pd.read_csv(G + "vehicles.csv")
tables = {"deliveries_train": orders_train, "route_legs_train": legs_train, "task1_test_inputs": orders_test,
          "route_legs_test": legs_test, "outlets": outlets, "calendar": calendar, "road_conditions": road,
          "traffic_speed": traffic, "service_allowance": allowance, "district_travel": district_travel, "vehicles": vehicles}
pd.DataFrame({"rows": {k: len(v) for k, v in tables.items()}, "columns": {k: v.shape[1] for k, v in tables.items()}})
''')
H("""We load every supplied file once: two training files (orders and their route legs), the two Task 1 test files, and the reference tables. Each order in `deliveries_train` has a matching route leg, and only the route legs hold the actual departure, arrival and leave times.""")

# =============================================================================================
H("## 3. Select the data relevant to Task 1")
C(r'''
pd.DataFrame([
    ("deliveries_train / task1_test_inputs", "yes", "one row per order: outlet, size, window, route position"),
    ("route_legs_train / route_legs_test", "yes", "planned times (train + test), actual times (train only → labels)"),
    ("outlets", "yes", "dock type, parking constraint, mall window"),
    ("calendar", "yes", "payday, festival build-up, holidays, weekends"),
    ("road_conditions", "yes", "date-specific disruption per district"),
    ("traffic_speed", "yes", "typical congestion by district, hour, monsoon"),
    ("service_allowance", "yes", "the dispatcher's planned handling time per brand and dock"),
    ("district_travel", "list of districts only", "travel times are already in the route legs"),
    ("vehicles", "no", "capacity and fuel matter for Task 2B, not for arrival or unloading"),
    ("task2a / task2b files", "no", "other tasks"),
], columns=["file", "used for Task 1", "why"]).set_index("file")
''')
H("""Task 1 needs everything that shapes a truck's arrival time and its unloading time: the route plan, the outlet, the day, traffic and road conditions. Vehicle capacity and the Task 2 files do not affect when a truck arrives or how long it unloads, so we leave them out.""")

# =============================================================================================
H("## 4. Exploratory analysis, preprocessing and cleaning")

H("### 4.1 Cleaning: remove orders that were never dispatched")
C(r'''
print("dispatch status:", orders_train.dispatch_status.value_counts().to_dict())
print("columns with missing values:", orders_train.isna().sum()[lambda s: s > 0].to_dict())
print("duplicate delivery_id:", orders_train.delivery_id.duplicated().sum(),
      "| duplicate (route_id, seq) in legs:", legs_train.duplicated(["route_id", "seq"]).sum())
dispatched = orders_train[orders_train.dispatch_status != "not_run"].copy()
assert dispatched.isna().sum().sum() == 0
print(f"kept {len(dispatched):,} dispatched orders, dropped {len(orders_train) - len(dispatched)} never-dispatched orders")
''')
H("""The 413 orders marked `not_run` are the only rows with missing values: they have no route, vehicle or times, so there is no arrival or unloading to learn from and we drop them. Deferred orders stay in, because they were delivered, just on a later day; there are no duplicate orders or route legs.""")

H("### 4.2 Preprocessing: join each order to its route leg")
C(r'''
df = dispatched.merge(legs_train, left_on=["route_id", "seq_in_route"], right_on=["route_id", "seq"],
                      how="inner", validate="1:1", suffixes=("", "_leg"))
checks = {"orders matched": f"{len(df):,} of {len(dispatched):,}", "route legs used": f"{len(df):,} of {len(legs_train):,}",
          "leg outlet = order outlet": f"{100 * (df.outlet_id == df.to_outlet).mean():.0f}%",
          "leg date = dispatch date": f"{100 * (df.date == df.dispatch_date).mean():.0f}%",
          "planned arrival agrees in both files": f"{100 * (df.planned_arrival_time == df.planned_arrival_time_leg).mean():.0f}%"}
df = df.drop(columns=[c for c in df.columns if c.endswith("_leg")] + ["seq_in_route"])
pd.Series(checks, name="result").to_frame()
''')
H("""Each dispatched order matches exactly one route leg through `route_id` and its position on the route, and the join is perfectly one-to-one. Columns repeated in both files (outlet, date, planned arrival) agree on every row, so the two files describe the same stops.""")

H("### 4.3 Preprocessing: clock times → minutes, and time sanity checks")
C(r'''
hm = lambda s: s.str.slice(0, 2).astype(float) * 60 + s.str.slice(3, 5).astype(float)
for col, new in [("planned_depart_time", "planned_depart_m"), ("planned_arrival_time", "planned_arrival_m"),
                 ("window_open_time", "wo"), ("window_close_time", "wc"), ("actual_depart_time", "actual_depart_m"),
                 ("arrival_time", "arrival_m"), ("leave_outlet_time", "leave_outlet_m")]:
    df[new] = hm(df[col])
pd.Series({"trips crossing midnight": int((df.leave_outlet_m < df.arrival_m).sum()),
           "arrival before departure": int((df.arrival_m < df.actual_depart_m).sum()),
           "earliest arrival": df.arrival_time.min(), "latest departure from an outlet": df.leave_outlet_time.max()},
          name="result").to_frame()
''')
H("""All times are converted to minutes after midnight so they can be subtracted and compared. No trip crosses midnight and no arrival comes before its departure, so the times need no further cleaning.""")

H("### 4.4 Preprocessing: build the two labels")
C(r'''
df["svc"] = df.leave_outlet_m - np.maximum(df.arrival_m, df.wo)     # service: unloading starts when the window opens
df["late"] = (df.arrival_m > df.wc).astype(int)                       # late: arrived after the window closed
pd.DataFrame({"deliveries": df.groupby("brand").size(), "late rate": df.groupby("brand").late.mean().round(3),
              "service median (min)": df.groupby("brand").svc.median(), "service mean (min)": df.groupby("brand").svc.mean().round(1),
              "service ≤ 0 min": df.groupby("brand").svc.apply(lambda s: int((s <= 0).sum()))})
''')
H("""Neither target exists in the data, so we build both: service time runs from the later of arrival and window opening until the truck leaves, and an order is late if it arrives after the window closes. Every service time is positive (minimum 2 minutes), and about one Fresh delivery in five arrives late, against 5% for Style and 2% for Tech.""")

C(r'''
early = df.arrival_m < df.wo
dwell = df.leave_outlet_m - df.arrival_m
fig, ax = plt.subplots(figsize=(9, 3.6))
bins = np.arange(0, 91, 3)
ax.hist(dwell[early], bins=bins, histtype="step", linewidth=2.2, color=GRAY, label="time at outlet  (leave − arrival)")
ax.hist(df.svc[early], bins=bins, histtype="step", linewidth=2.2, color=BLUE, label="service label  (leave − max(arrival, window open))")
ax.set_xlabel("minutes"); ax.set_ylabel("deliveries that arrived early"); ax.legend(loc="upper right")
ax.set_title("Early arrivals: waiting is removed from the service label")
savefig("eda_01_waiting.png")
print(f"early arrivals: {early.sum():,} | median time at outlet {dwell[early].median():.0f} min | median service {df.svc[early].median():.0f} min"
      f" | trucks that left before the window opened: {(df.leave_outlet_m < df.wo).sum()}")
''')
H("""Trucks that arrive early spend about 30 minutes at the outlet, but most of that is waiting for the window to open; once the wait is removed, unloading takes about 13 minutes, the same as for on-time trucks. No truck ever left before its window opened, which confirms that unloading only starts when the window opens.""")

C(r'''
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
for b, col in [("Fresh", BLUE), ("Style", ORANGE), ("Tech", AQUA)]:
    ax[0].hist(df.svc[df.brand == b].clip(upper=200), bins=np.arange(0, 201, 5), histtype="step", density=True,
               linewidth=2, color=col, label=b)
ax[0].set_xlabel("service time (min)"); ax[0].set_ylabel("share of deliveries"); ax[0].legend()
ax[0].set_title("Service time by brand")
lr = df.groupby("brand").late.mean() * 100
ax[1].bar(lr.index, lr.values, color=[BLUE, ORANGE, AQUA], width=0.55)
for i, v in enumerate(lr.values):
    ax[1].text(i, v + 0.4, f"{v:.1f}%", ha="center", color=INK)
ax[1].set_ylabel("% late"); ax[1].set_title("Late rate by brand")
savefig("eda_02_labels.png")
''')
H("""Fresh deliveries unload quickly (median 15 minutes) while Style and Tech take three to four times longer and vary far more, because garments and electronics need more careful handling. Lateness is almost entirely a Fresh problem, since Fresh routes are long, early-morning and must finish before stores open.""")

C(r'''
L = df.sort_values(["route_id", "seq"])
same = (L.actual_depart_m == L.groupby("route_id").leave_outlet_m.shift())[L.seq > 0].mean()
f = df[df.brand == "Fresh"]
behind = (f.arrival_m - f.planned_arrival_m).groupby(f.seq.clip(upper=7)).mean()
late_by_stop = 100 * f.late.groupby(f.seq.clip(upper=7)).mean()
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
labels = [str(s + 1) if s < 7 else "8+" for s in behind.index]
ax[0].bar(labels, behind.values, color=BLUE, width=0.6); ax[0].set_xlabel("stop number")
ax[0].set_ylabel("avg minutes behind plan"); ax[0].set_title("Delay builds up along the route (Fresh)")
ax[1].plot(labels, late_by_stop.values, marker="o", markersize=8, color=ORANGE)
ax[1].set_xlabel("stop number"); ax[1].set_ylabel("% late"); ax[1].set_title("Late rate by stop number (Fresh)")
savefig("eda_03_delay_buildup.png")
print(f"the next leg departs exactly when the previous stop finishes: {100 * same:.1f}% of legs")
''')
H("""The next leg always starts exactly when the previous unloading ends, so any delay is carried forward to every later stop on the route. That is why the late rate climbs from 8% at the first stop to almost 80% at the eighth, and why we model the route as a whole rather than each stop on its own.""")

C(r'''
lateby = pd.cut(f.arrival_m - f.wc, [-999, -30, 0, 30, 999], labels=["early >30", "early ≤30", "late ≤30", "late >30"])
m = f.groupby(lateby, observed=True).svc.median()
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.bar(m.index.astype(str), m.values, color=[GRAY, GRAY, ORANGE, ORANGE], width=0.6)
for i, v in enumerate(m.values):
    ax.text(i, v + 0.3, f"{v:.0f}", ha="center", color=INK)
ax.set_xlabel("arrival relative to window close (min)"); ax.set_ylabel("median service (min)")
ax.set_title("Late arrivals take longer to unload (Fresh)")
savefig("eda_04_late_unload.png")
''')
H("""When a truck arrives after the window has closed, unloading takes about 5 minutes longer, likely because receiving staff have moved on to other work. So lateness and service time feed each other: a late arrival unloads slowly, which makes the next stop even later.""")

H("### 4.5 Preprocessing: add traffic and road conditions")
C(r'''
df["hour"] = (df.planned_depart_m // 60).astype(int) % 24
df = df.merge(traffic.rename(columns={"speed_index": "speed_plan"}), on=["district", "hour", "monsoon"], how="left")
df["speed_plan"] = df.speed_plan.fillna(100.0)
df = df.merge(road, on=["district", "date"], how="left")
df["disruption_index"] = df.disruption_index.fillna(100.0)
df["exp_travel"] = df.planned_travel_duration_min * 100 / df.speed_plan * 100 / df.disruption_index
print("road-condition rows missing:", int(df.disruption_index.isna().sum()), "| traffic rows missing:", int(df.speed_plan.isna().sum()))
df[["district", "date", "hour", "planned_travel_duration_min", "speed_plan", "disruption_index", "exp_travel"]].head(4)
''')
H("""Each leg gets the typical traffic speed for its district and planned departure hour, and the road-disruption index for its district and date (100 means clear roads). Combining them with the planned travel time gives an expected travel time; both tables cover every training and test date, so nothing is missing.""")

C(r'''
ratio = df.actual_travel_duration_min / df.planned_travel_duration_min.clip(lower=1)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
a = ratio.groupby(pd.cut(df.speed_plan, [0, 70, 80, 90, 101], labels=["≤70", "70–80", "80–90", "90–100"]), observed=True).median()
ax[0].bar(a.index.astype(str), a.values, color=BLUE, width=0.6); ax[0].set_xlabel("traffic speed index (100 = free flow)")
ax[0].set_title("Slower traffic → longer travel"); ax[0].set_ylabel("actual ÷ planned travel time")
b = ratio.groupby(pd.cut(df.disruption_index, [0, 50, 70, 85, 99, 100], labels=["≤50", "50–70", "70–85", "85–99", "100"]), observed=True).median()
ax[1].bar(b.index.astype(str), b.values, color=ORANGE, width=0.6); ax[1].set_xlabel("road disruption index (100 = clear)")
ax[1].set_title("Road disruption → much longer travel")
for a_, v_ in [(ax[0], a.values), (ax[1], b.values)]:
    for i, v in enumerate(v_):
        a_.text(i, v + 0.04, f"{v:.1f}×", ha="center", color=INK)
savefig("eda_05_travel.png")
''')
H("""The plan assumes clear roads, but real trips take 1.1 times the plan in free-flowing traffic and twice the plan in heavy congestion. Road disruption matters even more: on badly disrupted days a trip takes over three times its planned duration, so both tables are essential inputs.""")

H("### 4.6 Preprocessing: add calendar effects")
C(r'''
cal = calendar.copy(); cal["d"] = pd.to_datetime(cal.date)
pay = cal.loc[cal.is_payday == 1, "d"].values
idx = np.searchsorted(pay, cal.d.values, side="right") - 1
lag = (cal.d.values - pay[np.clip(idx, 0, None)]).astype("timedelta64[D]").astype(int)
cal["pay_lag"] = np.where(idx >= 0, np.minimum(lag, 10), 10)                 # days since the last payday (capped at 10)
nxt = np.searchsorted(pay, cal.d.values, side="left")
lead = (pay[np.clip(nxt, 0, len(pay) - 1)] - cal.d.values).astype("timedelta64[D]").astype(int)
cal["pay_lead"] = np.where(nxt < len(pay), np.minimum(lead, 10), 10)         # days until the next payday (capped at 10)
df = df.merge(cal[["date", "is_weekend", "is_payday", "pay_lag", "pay_lead", "festival_ramp", "is_holiday"]], on="date", how="left")
df["dow"] = pd.to_datetime(df.date).dt.dayofweek
df[["date", "is_payday", "pay_lag", "pay_lead", "festival_ramp", "is_holiday"]].drop_duplicates("date").sort_values("date").tail(4)
''')
H("""From the calendar we take payday, holidays, weekends and the festival build-up, and we add how many days have passed since the last payday and how many remain until the next. We deliberately do not use the day of the year, because festivals fall on different dates each year and the model could memorise the wrong ones.""")

C(r'''
f = df[df.brand == "Fresh"]
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
p = f.svc.groupby(f.pay_lag.clip(upper=5)).median()
ax[0].bar(["payday", "+1", "+2", "+3", "+4", "+5+"], p.values, color=BLUE, width=0.6)
ax[0].set_xlabel("days since payday"); ax[0].set_ylabel("median service (min)"); ax[0].set_title("Payday → bigger, slower deliveries (Fresh)")
r = f.svc.groupby(pd.cut(f.festival_ramp, [-.1, 0, .5, 1], labels=["no festival", "build-up", "final days"]), observed=True).median()
ax[1].bar(r.index.astype(str), r.values, color=ORANGE, width=0.6); ax[1].set_title("Festival build-up → slower unloading (Fresh)")
for a_, v_ in [(ax[0], p.values), (ax[1], r.values)]:
    for i, v in enumerate(v_):
        a_.text(i, v + 0.3, f"{v:.0f}", ha="center", color=INK)
savefig("eda_06_calendar.png")
''')
H("""Unloading is slowest on payday (19 minutes for Fresh) and settles to about 13 minutes three days later, because shoppers stock up and orders get bigger. The days just before a festival push unloading up to 25 minutes, so the calendar features capture real, recurring demand peaks.""")

H("### 4.7 Preprocessing: add outlet details and the planned allowance")
C(r'''
df = df.merge(outlets[["outlet_id", "dock_type", "parking_constraint", "mall_window"]], on="outlet_id", how="left")
df = df.merge(allowance, on=["brand", "dock_type"], how="left")
df["mall"] = df.mall_window.notna().astype(int)
mw = df.dropna(subset=["mall_window"])
print("mall window = delivery window:", f"{100 * (mw.mall_window == mw.window_open_time + '-' + mw.window_close_time).mean():.0f}%",
      "| missing allowance:", int(df.service_allowance_min.isna().sum()))
df[["outlet_id", "brand", "dock_type", "parking_constraint", "mall", "service_allowance_min"]].drop_duplicates("outlet_id").head(4)
''')
H("""Each order gets its outlet's dock type, parking constraint and mall flag, plus the dispatcher's planned handling allowance for that brand and dock type. For mall outlets the mall window always equals the delivery window, so no extra time rule is needed.""")

C(r'''
fr = df[(df.brand == "Fresh") & (df.dock_type == "rear_dock")]
om = fr.groupby("outlet_id").svc.median().sort_values()
fig, ax = plt.subplots(figsize=(11, 3.6))
ax.scatter(range(len(om)), om.values, s=36, color=BLUE, zorder=3)
ax.axhline(fr.svc.median(), color=GRAY, linewidth=1.5)
ax.annotate("all Fresh rear-dock deliveries", (1, fr.svc.median() + 0.5), color=INK2, fontsize=9)
ax.set_xticks([]); ax.set_xlabel(f"{len(om)} Fresh outlets with a rear dock, sorted")
ax.set_ylabel("median service (min)"); ax.set_title("Outlets with the same dock type unload at very different speeds")
savefig("eda_07_outlets.png")
''')
H("""Even among Fresh outlets with the same kind of loading dock, typical unloading ranges from 8 to 29 minutes. Dock type and brand alone cannot explain this, so the outlet itself must be a model input; each outlet appears about 770 times in training, enough to learn its habits.""")

H("### 4.8 Preprocessing: features from the route plan")
C(r'''
df = df.sort_values(["route_id", "seq"]).reset_index(drop=True)
g = df.groupby("route_id")
df["plan_slack"] = df.wc - df.planned_arrival_m                        # minutes between planned arrival and window close
df["plan_wait"] = (df.wo - df.planned_arrival_m).clip(lower=0)          # planned waiting for the window to open
df["n_stops"] = g.seq.transform("size"); df["seq_frac"] = df.seq / df.n_stops
for c in ["order_units", "order_volume_m3", "order_weight_kg"]:
    df["route_" + c] = g[c].transform("sum")
df["cum_units_before"] = g.order_units.cumsum() - df.order_units
df["cum_plan_travel"] = g.planned_travel_duration_min.cumsum()
df["cum_exp_excess"] = g.exp_travel.cumsum() - df.cum_plan_travel      # expected traffic overrun so far on the route
df["cum_allow_before"] = g.service_allowance_min.cumsum() - df.service_allowance_min
df["route_start_m"] = g.planned_depart_m.transform("first")
df["min_slack_before"] = g.plan_slack.cummin()
df["plan_slack_next"] = g.plan_slack.shift(-1).fillna(999)
df[["route_id", "seq", "plan_slack", "plan_wait", "cum_plan_travel", "cum_exp_excess", "min_slack_before"]].head(5)
''')
H("""From the plan alone we describe each stop's place in its route: how much slack it has before the window closes, how much travel and unloading come before it, and how much traffic overrun is expected so far. These features use only planned information, so they are available before the truck leaves the depot.""")

C(r'''
s = 100 * df.late.groupby(pd.cut(df.plan_slack, [-999, 0, 30, 60, 90, 120, 999],
                                 labels=["≤0", "0–30", "30–60", "60–90", "90–120", ">120"]), observed=True).mean()
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot(s.index.astype(str), s.values, marker="o", markersize=8, color=ORANGE)
for i, v in enumerate(s.values):
    ax.annotate(f"{v:.0f}%", (i, v), textcoords="offset points", xytext=(0, 9), ha="center", color=INK)
ax.set_xlabel("planned slack before the window closes (min)"); ax.set_ylabel("% late"); ax.set_ylim(0, 110)
ax.set_title("Less slack in the plan → more lateness")
savefig("eda_08_slack.png")
''')
H("""Stops planned to arrive after the window closes are late 98% of the time, while stops with more than two hours of slack are late only 4% of the time. Slack is the strongest single warning sign, but the curve is gradual, which is why we simulate how delay actually builds up rather than relying on slack alone.""")

H("### 4.9 Cleaning: encode categories and confirm the final feature set")
C(r'''
vocab = {"brand": ["Fresh", "Style", "Tech"], "district": sorted(district_travel.district.unique()),
         "depot": ["Kandy", "Peliyagoda"], "dock_type": ["mall_bay", "rear_dock", "street"],
         "parking_constraint": ["mall_dock", "normal", "van_only"], "vehicle_type": ["truck", "van"],
         "vehicle_temp": ["ambient", "reefer"], "temp_requirement": ["ambient", "chilled"],
         "outlet_id": sorted(outlets.outlet_id), "vehicle_id": [f"VEH{i:03d}" for i in range(1, 61)], "mall": [0, 1]}
for c, cats in vocab.items():
    df[c] = pd.Categorical(df[c], categories=cats)
FEATURES = ["brand", "district", "depot", "dock_type", "parking_constraint", "vehicle_type", "vehicle_temp",
            "temp_requirement", "outlet_id", "vehicle_id", "mall", "order_units", "order_weight_kg", "order_volume_m3",
            "seq", "n_stops", "seq_frac", "distance_km", "planned_travel_duration_min", "planned_depart_m",
            "planned_arrival_m", "wo", "wc", "plan_slack", "plan_wait", "speed_plan", "exp_travel", "disruption_index",
            "monsoon", "dow", "is_weekend", "is_payday", "pay_lag", "pay_lead", "festival_ramp", "is_holiday",
            "service_allowance_min", "route_order_units", "route_order_volume_m3", "route_order_weight_kg",
            "cum_units_before", "cum_plan_travel", "cum_exp_excess", "cum_allow_before", "route_start_m",
            "min_slack_before", "plan_slack_next"]
ACTUAL = ["actual_depart_m", "actual_travel_duration_min", "arrival_m", "leave_outlet_m", "svc", "late"]
pd.Series({"features": len(FEATURES), "categorical": sum(str(df[c].dtype) == "category" for c in FEATURES),
           "missing values": int(df[FEATURES].isna().sum().sum()),
           "unknown categories": int(sum(df[c].isna().sum() for c in vocab)),
           "actual times or labels among features": len(set(FEATURES) & set(ACTUAL)),
           "rows ready for modelling": f"{len(df):,}"}, name="result").to_frame()
''')
H("""ID-like columns such as outlet and vehicle become proper categories, so the model treats OUT047 as a name rather than the number 47. The final set has 47 features with no missing values, and none of them uses actual times or labels, so nothing from the future leaks into the inputs.""")

# =============================================================================================
H("## 5. Build the model")
names = {"1a.1": "Write data code: imports", "1a.2": "Write data code: helper functions",
         "1a.3": "Write data code: reference-table loader", "1a.4": "Write data code: label and feature builder",
         "1a.5": "Write sequential-model code: feature lists", "1a.6": "Write sequential-model code: simulator part",
         "1a.7": "Write sequential-model code: simulator", "1a.8": "Write sequential-model code: model class",
         "1b.1": "Write model code: imports and feature lists", "1b.2": "Write model code: data preparation and LightGBM settings",
         "1b.3": "Write model code: one simulator part", "1b.4": "Write model code: Monte Carlo simulator",
         "1b.5": "Write model code: LightGBM branch", "1b.6": "Write model code: out-of-fold predictions and blending",
         "1b.7": "Write model code: final model class", "1b.8": "Write model code: training-curve helper"}
for head, src in writefile_cells:
    key = head.replace("#### ", "").split(" ")[0]
    H(f"### 5.{list(names).index(key) + 1} {names[key]}")
    C(src)

H("### 5.17 Import the model code")
C(r'''
sys.path.insert(0, os.path.abspath("."))
from parallel_model import (Context, prepare, Simulator, LGBBranch, ParallelModel, oof_branches, search_weights,
                            calibration_check, mix_late, time_split, lgbm, feature_sets, component_frames)
ctx = Context(DATA)
''')

H("### 5.18 Build the modelling frame and check it matches the EDA steps")
C(r'''
x = prepare(orders_train, legs_train, ctx)
fs = feature_sets()["static"]
assert sorted(fs) == sorted(FEATURES)
a = df.set_index("delivery_id").loc[x.delivery_id]
diff = []
for c in fs + ["svc", "late"]:
    u = a[c].cat.codes.values if str(a[c].dtype) == "category" else a[c].values.astype(float)
    v = x[c].cat.codes.values if str(x[c].dtype) == "category" else x[c].values.astype(float)
    if not np.allclose(u, v, equal_nan=True):
        diff.append(c)
print(f"modelling frame: {len(x):,} rows | columns that differ from the step-by-step EDA frame: {diff or 'none'}")
''')

H("### 5.19 Split into development, holdout and test")
C(code_after("## 5. Split", 0))

# =============================================================================================
H("## 6. Train the model")
H("### 6.1 Out-of-fold predictions of both branches")
C(code_after("## 6. Out-of-fold", 0))
H("### 6.2 Choose the blend weights")
C(code_after("## 7. Choose", 0))
H("""Neither the simulator alone (100%) nor LightGBM alone (0%) gives the lowest error; the best results come from mixing both. The chosen mix comes from predictions on time periods each model never trained on, so it is not tuned to the data it is tested on.""")
H("### 6.3 Check whether calibration helps")
C(code_after("## 8. Calibrate", 0))
H("### 6.4 Train on the development data")
C(code_after("## 9. Train", 0))
H("### 6.5 Training curves: train vs validation vs holdout")
C(code_after("## 10. Training curves", 0))
C(code_after("## 10. Training curves", 1))
H("""Training error (blue) keeps falling as trees are added, but validation and holdout error (orange, green) flatten out early and stay flat, which is the point where we stop adding trees (dashed line). The holdout curve never turns upward after that point, so the model is not overfitting.""")
H("### 6.6 Overfitting check: seen data vs unseen data")
C(code_after("## 10. Training curves", 2))
C(code_after("## 10. Training curves", 3))
H("""Error on the training data is only slightly lower than on unseen data, and the forward holdout scores sit between training and cross-validation. The cross-validation blocks include festival peaks, which are harder than January and February, so the gap reflects harder weeks, not overfitting.""")
H("### 6.7 Train the fallback model without road conditions")
C(r'''
t = time.time()
oof_fb = oof_branches(dev, ctx, k=5, n_draws=N_DRAWS, use_road=False)
w_late_fb, w_svc_fb, _ = search_weights(oof_fb, dev.late.values, dev.svc.values)
raw_fb = mix_late(oof_fb.sim_late.values, oof_fb.lgb_late.values, w_late_fb)
use_iso_fb = log_loss(dev.late, calibration_check(raw_fb, dev.late.values, oof_fb.block.values)) < \
             log_loss(dev.late, np.clip(raw_fb, 1e-3, 1 - 1e-3))
iso_fb = IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds="clip").fit(raw_fb, dev.late.values) if use_iso_fb else None
sim_dev_fb = Simulator(ctx, N_DRAWS, seed=123, use_road=False).fit(dev)
lgb_dev_fb = LGBBranch(use_road=False).fit(dev)
print(f"done in {(time.time() - t) / 60:.1f} min | weights late {w_late_fb:.2f}, service {w_svc_fb:.2f} | isotonic {use_iso_fb}")
''')

# =============================================================================================
H("## 7. Validate on the holdout")
H("### 7.1 Holdout scores, step by step")
C(code_after("## 11. Validate", 0))
C(code_after("## 11. Validate", 1))
H("""On the six unseen weeks, the simulator alone and LightGBM alone each do well, and blending them gives the lowest error on both service time and lateness. Each model catches something the other misses, which is why the final model uses both.""")
H("### 7.2 Calibration")
C(code_after("## 11. Validate", 2))
H("""Each dot compares the predicted chance of lateness with how often those deliveries were actually late, and the dots sit close to the diagonal. So when the model says 50%, about half of those deliveries really are late, and a dispatcher can read the probabilities at face value.""")
H("### 7.3 Results by brand")
C(code_after("## 11. Validate", 3))
H("### 7.4 One route, 500 simulated runs")
C(code_after("## 12. Inside", 0))
H("""Each blue shape shows where the 500 simulated arrivals for a stop landed, compared with when that stop's window closes (orange line). Early stops arrive comfortably on time, but delay builds up stop by stop until the last stops are almost certain to be late; the actual arrivals (crosses) follow the same pattern.""")
H("### 7.5 Fallback without road conditions")
C(r'''
p_hold_fb = predict_parallel(sim_dev_fb, lgb_dev_fb, hold, w_late_fb, w_svc_fb, iso_fb)
pd.DataFrame({"with road conditions (primary)": plain(p_hold.svc.values, p_hold.late.values),
              "without road conditions (fallback)": plain(p_hold_fb.svc.values, p_hold_fb.late.values)}).T.round(3)
''')

# =============================================================================================
H("## 8. Compare with other models")
H("### 8.1 Comparison table")
C(code_after("## 13. Compare", 0))
C(code_after("## 13. Compare", 1))
H("""All four learned models beat the statistical baseline by a wide margin, cutting false alarms from 368 to about 90–100 and service error from 5.2 to under 4 minutes. Among them the differences are small: the 2-pipeline blend leads slightly, and our parallel model sits close behind with far fewer parts.""")
H("### 8.2 Hypothesis test: 2-pipeline blend vs parallel")
C(code_after("## 14. Hypothesis", 0))
C(code_after("## 14. Hypothesis", 1))
H("""Each histogram shows how the blend's advantage varies when we resample whole days, with the black line marking no difference. On the late/on-time call the advantage is not significant, on service time it is significant but tiny (well inside one minute), and on probability quality and the within-5-minute share the blend has a small real lead.""")

# =============================================================================================
H("## 9. Final model and test predictions")
H("### 9.1 Retrain on all training data and save")
C(code_after("## 16. Final model", 0))
H("### 9.2 Predict the test set and measure inference time")
C(code_after("## 17. Predict", 0))
C(code_after("## 17. Predict", 1))
H("### 9.3 Summary")
C(code_after("## 18. Summary", 0))

# =============================================================================================
H("## 10. Final cell: load saved models → inference (Task 1 + Task 2A)")
C(code_after("## 19. Final cell", 0))

nb = nbf.v4.new_notebook(cells=cells, metadata=OLD.metadata)
nbf.write(nb, "Task1_Final_Ordered.ipynb")
print(len(cells), "cells written")
