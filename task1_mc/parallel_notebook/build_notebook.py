"""Writes Task1_Parallel_Model.ipynb (section headings + code cells only)."""
import nbformat as nbf

cells = []
H = lambda t: cells.append(nbf.v4.new_markdown_cell(t))
C = lambda src: cells.append(nbf.v4.new_code_cell(src.strip("\n")))

H("# Task 1 · Parallel Model: Monte Carlo Simulator ‖ LightGBM")

# ------------------------------------------------------------------------------------------
H("## 1. Setup")
C(r'''
import os, sys, time, json, warnings
import numpy as np, pandas as pd, joblib
import matplotlib.pyplot as plt
import lightgbm as lgb
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss, roc_auc_score, mean_absolute_error, mean_squared_error
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.abspath(".."))
sys.path.insert(0, os.path.abspath("."))
from parallel_model import (Context, prepare, Simulator, LGBBranch, ParallelModel, oof_branches, search_weights,
                            calibration_check, mix_late, time_split, lgbm, feature_sets, component_frames)

DATA = "../../data/"
PKG = "../Xception_Task1_MonteCarlo/"
OUT = "out/"; os.makedirs(OUT, exist_ok=True)
N_DRAWS = 500
HOLD_START, HOLD_END = "2026-01-03", "2026-02-14"
T0 = time.time()
print(sys.executable, "| lightgbm", lgb.__version__)
''')
C(r'''
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3de"
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#b4b2a9"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
                     "axes.titlesize": 12, "axes.titleweight": "bold", "axes.labelsize": 10,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "font.size": 10, "lines.linewidth": 2, "axes.axisbelow": True})

def dotplot(ax, series, title, fmt="{:.3f}", highlight="PARALLEL"):
    names, vals = list(series.index)[::-1], np.asarray(series.values, float)[::-1]
    ys = np.arange(len(names))
    ax.scatter(vals, ys, s=110, zorder=3, color=[BLUE if highlight in n else GRAY for n in names])
    for y, v in zip(ys, vals):
        ax.annotate(fmt.format(v), (v, y), textcoords="offset points", xytext=(0, 10), ha="center", color=INK, fontsize=9)
    pad = (vals.max() - vals.min()) * 0.15 or 0.05
    ax.set_xlim(vals.min() - pad, vals.max() + pad); ax.set_ylim(-0.6, len(names) - 0.3)
    ax.set_yticks(ys); ax.set_yticklabels(names); ax.set_title(title, fontsize=10)

def savefig(name):
    plt.tight_layout(); plt.savefig(OUT + name, dpi=150); plt.show()
''')

# ------------------------------------------------------------------------------------------
H("## 2. Load data")
C(r'''
ctx = Context(DATA)
orders_train = pd.read_csv(DATA + "Training Data/deliveries_train.csv")
legs_train   = pd.read_csv(DATA + "Training Data/route_legs_train.csv")
orders_test  = pd.read_csv(DATA + "Test Data/task1_test_inputs.csv")
legs_test    = pd.read_csv(DATA + "Test Data/route_legs_test.csv")
pd.DataFrame({"rows": [len(orders_train), len(legs_train), len(orders_test), len(legs_test)]},
             index=["orders (train)", "route legs (train)", "orders (test)", "route legs (test)"])
''')

# ------------------------------------------------------------------------------------------
H("## 3. Build the labels")
C(r'''
x = prepare(orders_train, legs_train, ctx)        # 1 order = 1 route leg, joined on (route_id, seq)

service_min = x.leave_outlet_m - np.maximum(x.arrival_m, x.wo)   # handling starts when the window opens
late        = (x.arrival_m > x.wc).astype(int)                   # arrived after the window closed
assert (service_min == x.svc).all() and (late == x.late).all()

pd.DataFrame({"deliveries": x.groupby("brand_i").size(), "late rate": x.groupby("brand_i").late.mean().round(3),
              "service mean (min)": x.groupby("brand_i").svc.mean().round(1),
              "service median (min)": x.groupby("brand_i").svc.median()}
             ).rename(index=dict(enumerate(ctx.vocab["brand"])))
''')
C(r'''
f = x[x.brand_i == 0]
lateby = pd.cut(f.arrival_m - f.wc, [-999, -30, 0, 30, 999], labels=["early >30", "early ≤30", "late ≤30", "late >30"])
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
m = f.groupby(lateby, observed=True).svc.median()
ax[0].bar(m.index.astype(str), m.values, color=[GRAY, GRAY, ORANGE, ORANGE], width=0.6)
ax[0].set_title("Late arrivals take longer to unload (Fresh)"); ax[0].set_ylabel("median service (min)")
L = legs_train.sort_values(["route_id", "seq"]).copy()
for c in ["actual_depart_time", "leave_outlet_time"]:
    L[c] = L[c].str.slice(0, 2).astype(int) * 60 + L[c].str.slice(3, 5).astype(int)
same = (L.actual_depart_time == L.groupby("route_id").leave_outlet_time.shift())[L.seq > 0].mean()
d = (x.arrival_m - x.planned_arrival_m).groupby(x.seq).mean().loc[:7]
ax[1].bar([str(s + 1) for s in d.index], d.values, color=BLUE, width=0.6)
ax[1].set_title("Delays build up along the route"); ax[1].set_xlabel("stop number")
ax[1].set_ylabel("avg minutes behind plan")
print(f"next leg departs exactly when the previous stop finishes: {100 * same:.1f}% of legs")
savefig("01_label_facts.png")
''')

H('### 3a. Label construction: reasoning\n\n**Neither target is in the input table → both are built from the route records**\n\n**Step 1: Link each order to its route leg**\n- Key: `route_id` + `seq_in_route` ↔ `route_id` + `seq`\n- Booklet: each dispatched order "match[es] exactly one route leg"\n- Actual times (arrival, leave) exist only in the route-leg file\n\n**Step 2: Which orders get a label**\n- `attempted` → labelled\n- `deferred` → labelled, on the day it actually ran (`dispatch_date`)\n- `not_run` → no label (never delivered, no arrival or leave time)\n\n**Step 3: Service time**\n- Booklet: a vehicle that arrives early "waits until the window opens"\n- Waiting ≠ handling → handling starts at the later of arrival and window open\n- **`service_min = leave_outlet_time − max(arrival_time, window_open_time)`**\n- Rejected: `leave − arrival` → includes idle waiting for early trucks\n\n**Step 4: Late**\n- Booklet: lateness = "arrival after the window closes"\n- **`late = 1 if arrival_time > window_close_time else 0`**\n- Arrival exactly at closing time → on time (the window has not closed yet)\n- Rejected: leave after close → measures end of unloading, not arrival\n- Rejected: later than planned → measures plan slippage, not lateness\n\n**Step 5: No leakage**\n- Actual times → used only for labels and to train the simulator\'s parts\n- Prediction inputs → planned times, window, order size, calendar, traffic, road conditions\n- `delivery_id`, `route_id` → never used as features (new for every order)')
C(r'''
hm = lambda s: s.str.slice(0, 2).astype(float) * 60 + s.str.slice(3, 5).astype(float)
j = orders_train[orders_train.route_id.notna()].merge(
    legs_train, left_on=["route_id", "seq_in_route"], right_on=["route_id", "seq"], how="outer", indicator=True,
    suffixes=("", "_leg"))
both = j[j._merge == "both"]
arr, leave = hm(both.arrival_time), hm(both.leave_outlet_time)
wo, wc = hm(both.window_open_time), hm(both.window_close_time)
early = arr < wo
dwell, svc_lbl, wait = leave - arr, leave - np.maximum(arr, wo), (wo - arr)
mw = both.merge(ctx.outlets[["outlet_id", "mall_window"]], on="outlet_id").dropna(subset=["mall_window"])
st = orders_train.dispatch_status

checks = [
    ("Step 1", "orders matched to exactly one leg", f"{(j._merge == 'both').sum():,} of {orders_train.route_id.notna().sum():,}"),
    ("Step 1", "legs with no order / orders with no leg", f"{(j._merge == 'right_only').sum()} / {(j._merge == 'left_only').sum()}"),
    ("Step 1", "leg outlet = order outlet", f"{100 * (both.outlet_id == both.to_outlet).mean():.0f}%"),
    ("Step 1", "leg date = order dispatch_date", f"{100 * (both.date == both.dispatch_date).mean():.0f}%"),
    ("Step 2", "attempted / deferred / not_run", f"{(st == 'attempted').sum():,} / {(st == 'deferred').sum():,} / {(st == 'not_run').sum():,}"),
    ("Step 2", "not_run orders with a route (should be 0)", f"{orders_train[st == 'not_run'].route_id.notna().sum()}"),
    ("Step 2", "labelled orders", f"{len(both):,}"),
    ("Step 2", "mall window = delivery window", f"{100 * (mw.mall_window == mw.window_open_time + '-' + mw.window_close_time).mean():.0f}%"),
    ("Step 3", "early arrivals (before window opens)", f"{early.sum():,} ({100 * early.mean():.1f}%)"),
    ("Step 3", "early: median wait", f"{wait[early].median():.0f} min"),
    ("Step 3", "early: median dwell (leave − arrival)", f"{dwell[early].median():.0f} min"),
    ("Step 3", "early: median service (our label)", f"{svc_lbl[early].median():.0f} min"),
    ("Step 3", "on-time arrivals: median service", f"{svc_lbl[~early].median():.0f} min"),
    ("Step 3", "corr(dwell, wait) on early arrivals", f"{np.corrcoef(dwell[early], wait[early])[0, 1]:.2f}"),
    ("Step 3", "corr(service label, wait) on early arrivals", f"{np.corrcoef(svc_lbl[early], wait[early])[0, 1]:.2f}"),
    ("Step 3", "vehicles leaving before the window opened", f"{(leave < wo).sum()}"),
    ("Step 3", "service ≤ 0 min / minimum", f"{(svc_lbl <= 0).sum()} / {svc_lbl.min():.0f} min"),
    ("Step 4", "late: arrival > window close", f"{100 * (arr > wc).mean():.2f}%"),
    ("Step 4", "arrival exactly at close → on time", f"{(arr == wc).sum()} orders"),
    ("Step 4", "rejected: leave > window close", f"{100 * (leave > wc).mean():.2f}%"),
    ("Step 4", "rejected: arrival > planned arrival", f"{100 * (arr > hm(both.planned_arrival_time)).mean():.2f}%"),
    ("Step 5", "test files contain actual times?", str(any(c in legs_test.columns for c in ["arrival_time", "leave_outlet_time"]))),
    ("Step 5", "test delivery_ids seen in training", f"{orders_test.delivery_id.isin(orders_train.delivery_id).sum()}"),
]
pd.DataFrame(checks, columns=["step", "check", "result"]).set_index(["step", "check"])
''')

# ------------------------------------------------------------------------------------------
H("## 4. Split the data")
C(r'''
dev  = x[x.date < HOLD_START]
hold = x[(x.date >= HOLD_START) & (x.date <= HOLD_END)]
pd.DataFrame({"from": [dev.date.min(), hold.date.min(), legs_test.date.min()],
              "to":   [dev.date.max(), hold.date.max(), legs_test.date.max()],
              "deliveries": [len(dev), len(hold), len(orders_test)],
              "used for": ["training + choosing weights", "validation only (never trained on)", "final predictions"]},
             index=["development", "holdout", "test"])
''')

# ------------------------------------------------------------------------------------------
H("## 5. Out-of-fold predictions of both branches")
C(r'''
t = time.time()
oof = oof_branches(dev, ctx, k=5, n_draws=N_DRAWS, use_road=True)
print(f"done in {(time.time() - t) / 60:.1f} min")
oof.head()
''')

# ------------------------------------------------------------------------------------------
H("## 6. Choose the blend weights")
C(r'''
w_late, w_svc, wtab = search_weights(oof, dev.late.values, dev.svc.values)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for a, col, w, title in [(ax[0], "late_logloss", w_late, "P(late): log-loss"),
                         (ax[1], "service_MAE", w_svc, "Service: average error (min)")]:
    a.plot(100 * wtab.simulator_share, wtab[col], color=BLUE)
    a.scatter([100 * w], [wtab.loc[wtab.simulator_share == w, col]], s=60, color=ORANGE, zorder=3)
    a.annotate(f"chosen: {100 * w:.0f}% simulator", (100 * w, wtab.loc[wtab.simulator_share == w, col].iloc[0]),
               textcoords="offset points", xytext=(8, 10), color=INK)
    a.set_title(title); a.set_xlabel("simulator share (%)  ·  rest = LightGBM")
savefig("02_weight_search.png")
print(f"P(late): {100 * w_late:.0f}% simulator / {100 * (1 - w_late):.0f}% LightGBM")
print(f"service: {100 * w_svc:.0f}% simulator / {100 * (1 - w_svc):.0f}% LightGBM")
''')

# ------------------------------------------------------------------------------------------
H("## 7. Calibrate P(late)")
C(r'''
raw_oof = mix_late(oof.sim_late.values, oof.lgb_late.values, w_late)
cal_oof = calibration_check(raw_oof, dev.late.values, oof.block.values)
ll_raw, ll_cal = log_loss(dev.late, np.clip(raw_oof, 1e-3, 1 - 1e-3)), log_loss(dev.late, cal_oof)
USE_ISO = ll_cal < ll_raw
iso = IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds="clip").fit(raw_oof, dev.late.values) if USE_ISO else None
FINAL = "parallel + calibration (final)" if USE_ISO else "parallel (final)"
print("isotonic calibration used:", USE_ISO)
pd.DataFrame({"log-loss": [ll_raw, ll_cal], "mean P(late)": [raw_oof.mean(), cal_oof.mean()],
              "actual late rate": [dev.late.mean()] * 2}, index=["before calibration", "after isotonic"]).round(4)
''')

# ------------------------------------------------------------------------------------------
H("## 8. Train the model on the development data")
C(r'''
t = time.time()
sim_dev = Simulator(ctx, N_DRAWS, seed=123).fit(dev)
lgb_dev = LGBBranch().fit(dev)
print(f"trained in {time.time() - t:.0f}s")

def predict_parallel(sim, branch, frame, wl, ws, iso_model):
    s = sim.simulate(frame); pl, ps = branch.predict(frame)
    raw = mix_late(s.sim_p_late.values, pl, wl)
    return pd.DataFrame({"sim_late": s.sim_p_late.values, "sim_svc": s.sim_svc.values, "lgb_late": pl, "lgb_svc": ps,
                         "raw_late": raw, "late": iso_model.predict(raw) if iso_model is not None else raw,
                         "svc": ws * s.sim_svc.values + (1 - ws) * ps}, index=frame.index)
''')

# ------------------------------------------------------------------------------------------
H("## 9. Training curves: train vs validation vs holdout")
C(r'''
def curve(model, X, y, dates, Xh, yh, best):
    tr, va = time_split(dates)
    m = type(model)(**{**model.get_params(), "n_estimators": int(max(2 * best, best + 300))})
    m.fit(X.iloc[tr], y[tr], eval_set=[(X.iloc[tr], y[tr]), (X.iloc[va], y[va]), (Xh, yh)],
          eval_names=["train", "validation", "holdout"])
    return {k: list(v.values())[0] for k, v in m.evals_result_.items()}

feats = feature_sets()["static"]
jobs = {"LightGBM: P(late)  [log-loss]": (lgb_dev.late, dev[feats], dev.late.values, hold[feats], hold.late.values),
        "LightGBM: service, L2  [MSE]": (lgb_dev.s2, dev[feats], dev.svc.values, hold[feats], hold.svc.values),
        "LightGBM: service, L1  [MAE]": (lgb_dev.s1, dev[feats], dev.svc.values, hold[feats], hold.svc.values)}
cd, ch = component_frames(dev, ctx), component_frames(hold, ctx)
for name, comp in [("Simulator: travel time", sim_dev.trv), ("Simulator: service time", sim_dev.svc)]:
    jobs[name + "  [MSE, log]"] = (comp.model, cd[name][0], cd[name][1], ch[name][0], ch[name][1])

curves, rows = {}, []
for name, (model, X, y, Xh, yh) in jobs.items():
    c = curve(model, X, y, dev.date.values, Xh, yh, model.best_iter_)
    curves[name] = (c, model.best_iter_)
    b = model.best_iter_ - 1
    rows.append({"model": name, "chosen trees": model.best_iter_, "train": c["train"][b], "validation": c["validation"][b],
                 "holdout": c["holdout"][b], "valid − train": c["validation"][b] - c["train"][b],
                 "holdout − valid": c["holdout"][b] - c["validation"][b]})
pd.DataFrame(rows).set_index("model").round(4)
''')
C(r'''
fig, axes = plt.subplots(2, 3, figsize=(15, 7.5)); axes = axes.ravel()
for a, (name, (c, best)) in zip(axes, curves.items()):
    it = np.arange(1, len(c["train"]) + 1)
    for k, col in [("train", BLUE), ("validation", ORANGE), ("holdout", AQUA)]:
        a.plot(it, c[k], color=col, label=k)
    a.axvline(best, color=INK2, linestyle="--", linewidth=1)
    a.annotate("chosen", (best, a.get_ylim()[1]), textcoords="offset points", xytext=(4, -14), color=INK2, fontsize=9)
    lo = min(min(c[k][5:]) for k in c); hi = max(max(c[k][5:]) for k in c)
    a.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
    a.set_title(name, fontsize=10); a.set_xlabel("boosting rounds (trees)"); a.legend(loc="upper right", fontsize=9)
axes[-1].axis("off")
savefig("03_training_curves.png")
''')
C(r'''
p_dev_in = predict_parallel(sim_dev, lgb_dev, dev, w_late, w_svc, iso)
raw_cv = mix_late(oof.sim_late.values, oof.lgb_late.values, w_late)
p_cv_late = iso.predict(raw_cv) if iso is not None else raw_cv
p_cv_svc = w_svc * oof.sim_svc.values + (1 - w_svc) * oof.lgb_svc.values
p_hold = predict_parallel(sim_dev, lgb_dev, hold, w_late, w_svc, iso)

def scores(y_svc, s, y_late, p):
    return {"service MAE (min)": mean_absolute_error(y_svc, s), "service RMSE (min)": mean_squared_error(y_svc, s) ** .5,
            "late log-loss": log_loss(y_late, np.clip(p, 1e-3, 1 - 1e-3)), "late AUC": roc_auc_score(y_late, p)}

fit_tab = pd.DataFrame({"train (seen data)": scores(dev.svc, p_dev_in.svc, dev.late, p_dev_in.late),
                        "cross-validation (unseen blocks)": scores(dev.svc, p_cv_svc, dev.late, p_cv_late),
                        "holdout (unseen future)": scores(hold.svc, p_hold.svc, hold.late, p_hold.late)}).T
fit_tab.round(4)
''')
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for a, col in [(ax[0], "service MAE (min)"), (ax[1], "late log-loss")]:
    v = fit_tab[col]
    a.bar(["train", "cross-val", "holdout"], v.values, color=[BLUE, ORANGE, AQUA], width=0.55)
    for i, val in enumerate(v.values):
        a.text(i, val, f"{val:.3f}", ha="center", va="bottom", color=INK)
    a.set_title(col + ": no large gap = no overfitting")
savefig("04_overfitting_check.png")
''')

# ------------------------------------------------------------------------------------------
H("## 10. Validate on the holdout")
C(r'''
yh_s, yh_l = hold.svc.values, hold.late.values

def plain(s, p):
    flag = p >= .5
    return {"avg service error (min)": mean_absolute_error(yh_s, s),
            "service within ±5 min (%)": 100 * (np.abs(s - yh_s) <= 5).mean(),
            "late/on-time correct (%)": 100 * (flag == (yh_l == 1)).mean(),
            f"late caught (of {yh_l.sum()})": int((flag & (yh_l == 1)).sum()),
            "false alarms": int((flag & (yh_l == 0)).sum()),
            f"predicted late count (actual {yh_l.sum()})": p.sum(),
            "late log-loss": log_loss(yh_l, np.clip(p, 1e-3, 1 - 1e-3))}

steps = pd.DataFrame({"simulator alone": plain(p_hold.sim_svc.values, p_hold.sim_late.values),
                      "LightGBM alone": plain(p_hold.lgb_svc.values, p_hold.lgb_late.values),
                      **({"parallel blend (before calibration)": plain(p_hold.svc.values, p_hold.raw_late.values)} if USE_ISO else {}),
                      FINAL: plain(p_hold.svc.values, p_hold.late.values)}).T
steps.round(3)
''')
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
for a, col in [(ax[0], "avg service error (min)"), (ax[1], "late log-loss")]:
    dotplot(a, steps[col], col + " (holdout, lower is better)", highlight="final")
ax[1].set_yticklabels([])
savefig("05_error_reduction_steps.png")
''')
C(r'''
bins = [0, .02, .05, .1, .2, .4, .6, .8, .95, 1]
fig, ax = plt.subplots(figsize=(5.6, 5))
ax.plot([0, 1], [0, 1], color=GRID, linewidth=1.5)
for col, c, lab in ([("raw_late", GRAY, "before calibration")] if USE_ISO else []) + [("late", BLUE, FINAL)]:
    g = pd.DataFrame({"p": p_hold[col], "y": yh_l}).groupby(pd.cut(p_hold[col], bins, include_lowest=True), observed=True)
    ax.plot(g.p.mean(), g.y.mean(), marker="o", markersize=7, color=c, label=lab)
ax.set_xlabel("predicted P(late)"); ax.set_ylabel("observed late rate"); ax.legend(loc="upper left")
ax.set_title("Calibration on the holdout")
savefig("06_calibration.png")
pd.DataFrame({"predicted": p_hold.late.groupby(pd.cut(p_hold.late, bins, include_lowest=True), observed=True).mean(),
              "observed": pd.Series(yh_l, index=hold.index).groupby(pd.cut(p_hold.late, bins, include_lowest=True), observed=True).mean(),
              "deliveries": p_hold.late.groupby(pd.cut(p_hold.late, bins, include_lowest=True), observed=True).size()}).round(3)
''')
C(r'''
brand = np.array(ctx.vocab["brand"])[hold.brand_i.values]
pd.DataFrame({b: {"deliveries": int((brand == b).sum()),
                  "avg service error (min)": mean_absolute_error(yh_s[brand == b], p_hold.svc.values[brand == b]),
                  "late rate": yh_l[brand == b].mean(),
                  "late AUC": roc_auc_score(yh_l[brand == b], p_hold.late.values[brand == b])}
              for b in ["Fresh", "Style", "Tech"]}).T.round(3)
''')

# ------------------------------------------------------------------------------------------
H("## 11. Inside the simulator: one route, 500 runs")
C(r'''
cand = hold.groupby("route_id").agg(n=("seq", "size"), late=("late", "sum"), brand=("brand_i", "first"))
rid = cand[(cand.n >= 5) & (cand.late >= 1) & (cand.late < cand.n) & (cand.brand == 0)].index[0]
route = hold[hold.route_id == rid]
_, kept = sim_dev.simulate(route, keep_draws_for=[rid]); r = kept[rid]
fig, ax = plt.subplots(figsize=(11, 4))
to_clock = lambda m: f"{int(m // 60):02d}:{int(m % 60):02d}"
for i in range(len(r["seq"])):
    a = r["arrivals"][i]
    ax.violinplot(a, positions=[i], widths=0.7, showextrema=False)["bodies"][0].set(facecolor=BLUE, alpha=0.35, edgecolor=BLUE)
    ax.hlines(r["wc"][i], i - 0.38, i + 0.38, color=ORANGE, linewidth=2.5)
    ax.scatter([i], [r["planned"][i]], color=INK, s=28, zorder=3)
    ax.scatter([i], [route.arrival_m.values[i]], marker="x", color=AQUA, s=60, zorder=3, linewidths=2.5)
    ax.text(i, r["wc"][i] + 1, f"P(late) {(a > r['wc'][i]).mean():.2f}", color=INK2, fontsize=8, va="bottom", ha="center")
ax.set_xticks(range(len(r["seq"]))); ax.set_xticklabels([f"stop {s + 1}" for s in r["seq"]])
ax.yaxis.set_major_locator(plt.MultipleLocator(30))
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: to_clock(v))); ax.set_ylabel("arrival time")
ax.plot([], [], color=BLUE, alpha=0.5, linewidth=8, label="500 simulated arrivals")
ax.plot([], [], color=ORANGE, label="window closes"); ax.scatter([], [], color=INK, s=28, label="planned arrival")
ax.scatter([], [], marker="x", color=AQUA, s=60, label="actual arrival")
ax.legend(loc="upper left", ncol=4); ax.set_title(f"Route {rid}: delays build up stop by stop")
savefig("07_route_simulation.png")
''')

# ------------------------------------------------------------------------------------------
H("## 12. Compare with other models")
C(r'''
o_rate, o_med = dev.groupby("outlet_id", observed=True).late.mean(), dev.groupby("outlet_id", observed=True).svc.median()
base_s = hold.outlet_id.map(o_med).astype(float).fillna(dev.svc.median()).values
base_p = hold.outlet_id.map(o_rate).astype(float).fillna(dev.late.mean()).values

prev = pd.read_csv(PKG + "significance_rows.csv")        # saved holdout predictions of the earlier models
assert (prev.delivery_id.values == hold.delivery_id.values).all()

models = {"Statistical baseline": (base_s, base_p),
          "Single LightGBM": (p_hold.lgb_svc.values, p_hold.lgb_late.values),
          "Sequential (simulator → LightGBM)": (prev.ours_svc.values, prev.ours_late.values),
          "2-pipeline blend (heaviest)": (prev.blend_svc.values, prev.blend_late.values),
          "PARALLEL (ours)": (p_hold.svc.values, p_hold.late.values)}
comp = pd.DataFrame({k: plain(s, p) for k, (s, p) in models.items()}).T
comp.round(3)
''')
C(r'''
show = ["avg service error (min)", "service within ±5 min (%)", "late/on-time correct (%)",
        f"false alarms"]
fig, axes = plt.subplots(1, 4, figsize=(17, 4))
better = {"avg service error (min)": "lower", "service within ±5 min (%)": "higher",
          "late/on-time correct (%)": "higher", "false alarms": "lower"}
for a, col in zip(axes, show):
    dotplot(a, comp[col], f"{col} ({better[col]} is better)", fmt="{:.0f}" if col == "false alarms" else "{:.2f}")
    if a is not axes[0]: a.set_yticklabels([])
savefig("08_model_comparison.png")
''')

# ------------------------------------------------------------------------------------------
H("## 13. Hypothesis test: 2-pipeline blend vs parallel")
C(r'''
rng = np.random.default_rng(2026); B = 10000
days = hold.date.values; uniq = np.unique(days); day_rows = [np.where(days == d)[0] for d in uniq]
ps, pl = p_hold.svc.values, p_hold.late.values
bs, bl = prev.blend_svc.values, prev.blend_late.values
is_late = yh_l == 1

def boot_mean(d, mask=None):
    m = np.ones(len(d), bool) if mask is None else mask
    s = np.array([d[i][m[i]].sum() for i in day_rows]); c = np.array([m[i].sum() for i in day_rows])
    pick = rng.integers(0, len(uniq), (B, len(uniq)))
    return s[pick].sum(1) / np.maximum(c[pick].sum(1), 1)

def ll(p): p = np.clip(p, 1e-3, 1 - 1e-3); return -(yh_l * np.log(p) + (1 - yh_l) * np.log(1 - p))

# positive = blend better
tests = {"avg service error (min)":   (np.abs(ps - yh_s) - np.abs(bs - yh_s), None, 1.0),
         "service within ±5 min (pts)": (100 * ((np.abs(bs - yh_s) <= 5).astype(float) - (np.abs(ps - yh_s) <= 5)), None, 1.0),
         "late/on-time correct (pts)": (100 * (((bl >= .5) == is_late).astype(float) - ((pl >= .5) == is_late)), None, 1.0),
         "late caught (pts of late)":  (100 * ((bl >= .5).astype(float) - (pl >= .5)), is_late, 1.0),
         "late log-loss":              (ll(pl) - ll(bl), None, None)}
rows, boots = [], {}
for name, (d, mask, margin) in tests.items():
    bt = boot_mean(d, mask); boots[name] = (bt, margin)
    est = d[mask].mean() if mask is not None else d.mean()
    p = min(1.0, 2 * min((bt <= 0).mean(), (bt >= 0).mean()))
    lo90, hi90 = np.percentile(bt, [5, 95])
    equiv = None if margin is None else (lo90 > -margin) and (hi90 < margin)
    verdict = ("not significant" if p >= .05 else
               "significant, but inside the ±%g margin (negligible)" % margin if equiv else
               "significant")
    rows.append({"measure": name, "blend advantage": est, "95% CI": "[%.3f, %.3f]" % tuple(np.percentile(bt, [2.5, 97.5])),
                 "p-value": p, "practical margin": "—" if margin is None else f"±{margin:g}",
                 "within margin (TOST 5%)": "—" if equiv is None else ("yes" if equiv else "no"), "verdict": verdict})
htab = pd.DataFrame(rows).set_index("measure")
htab.round(4)
''')
C(r'''
fig, axes = plt.subplots(1, len(boots), figsize=(18, 3.6))
for a, (name, (bt, margin)) in zip(axes, boots.items()):
    a.hist(bt, bins=60, color=GRAY, edgecolor=SURF, linewidth=0.5)
    a.axvline(0, color=INK, linewidth=1.2)
    a.axvline(bt.mean(), color=BLUE, linewidth=2)
    lo, hi = min(bt.min(), 0), max(bt.max(), 0); pad = 0.1 * (hi - lo)
    a.set_xlim(lo - pad, hi + pad)
    if margin is not None:
        a.axvspan(-margin, margin, color=AQUA, alpha=0.12)
        a.annotate(f"margin ±{margin:g}" + (" (beyond view)" if margin > hi + pad else ""), (0.02, 0.92),
                   xycoords="axes fraction", color=INK2, fontsize=8)
    a.set_title(name, fontsize=10); a.set_yticks([])
    a.set_xlabel("blend advantage  (0 = no difference)")
savefig("09_hypothesis_test.png")
for name, r in htab.iterrows():
    print(f"{name:32s} → {r['verdict']}  (p = {r['p-value']:.3f})")
''')

# ------------------------------------------------------------------------------------------
H("## 14. Fallback model without road conditions")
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
p_hold_fb = predict_parallel(sim_dev_fb, lgb_dev_fb, hold, w_late_fb, w_svc_fb, iso_fb)
print(f"done in {(time.time() - t) / 60:.1f} min | weights late {w_late_fb:.2f}, service {w_svc_fb:.2f} | isotonic {use_iso_fb}")
pd.DataFrame({"with road conditions (primary)": plain(p_hold.svc.values, p_hold.late.values),
              "without road conditions (fallback)": plain(p_hold_fb.svc.values, p_hold_fb.late.values)}).T.round(3)
''')

# ------------------------------------------------------------------------------------------
H("## 15. Final model on all training data → joblib")
C(r'''
t = time.time()
final = ParallelModel(ctx, N_DRAWS)
final.add("primary", Simulator(ctx, N_DRAWS, seed=123).fit(x), LGBBranch().fit(x), w_late, w_svc, iso)
final.add("fallback", Simulator(ctx, N_DRAWS, seed=123, use_road=False).fit(x), LGBBranch(use_road=False).fit(x),
          w_late_fb, w_svc_fb, iso_fb)
train_min = (time.time() - t) / 60
MODEL_PATH = OUT + "task1_parallel_model.joblib"
joblib.dump(final, MODEL_PATH, compress=3)
print(f"trained in {train_min:.1f} min  |  saved {MODEL_PATH}  ({os.path.getsize(MODEL_PATH) / 1e6:.1f} MB)")
''')

# ------------------------------------------------------------------------------------------
H("## 16. Predict the test set + inference time")
C(r'''
times = []
for _ in range(3):
    t = time.time(); model = joblib.load(MODEL_PATH); pred = model.predict(orders_test, legs_test); times.append(time.time() - t)
tmpl = pd.read_csv(DATA + "Submission Templates/submission_task1.csv")
sub = tmpl[["delivery_id"]].merge(pred, on="delivery_id", how="left")
assert (sub.delivery_id.values == tmpl.delivery_id.values).all() and sub.notna().all().all()
sub = sub.round({"pred_service_min": 2, "pred_late_prob": 4})
sub.to_csv(OUT + "submission_task1.csv", index=False)
print(f"load + predict {len(sub):,} test orders: {np.median(times):.2f} s  ({1000 * np.median(times) / len(sub):.2f} ms per order)")
one = legs_test.route_id.iloc[0]
t = time.time(); model.predict(orders_test[orders_test.route_id == one], legs_test[legs_test.route_id == one])
print(f"one route ({(legs_test.route_id == one).sum()} stops): {1000 * (time.time() - t):.0f} ms")
t = time.time(); model.predict(orders_test, legs_test, use_fallback=True)
print(f"fallback (no road conditions), all test orders: {time.time() - t:.2f} s")
sub.head()
''')
C(r'''
show_inputs = orders_test.head(5)[["delivery_id", "outlet_id", "brand", "order_units", "planned_arrival_time",
                                   "window_open_time", "window_close_time"]]
show_inputs.merge(sub, on="delivery_id")
''')

# ------------------------------------------------------------------------------------------
H("## 17. Summary")
C(r'''
prac_prev = pd.read_csv(PKG + "comparison_practical.csv", index_col=0)
seq_path = PKG + "task1_mc_model.joblib"
t = time.time(); joblib.load(seq_path).predict(orders_test, legs_test); seq_s = time.time() - t
summary = comp[["avg service error (min)", "late/on-time correct (%)", "false alarms", "late log-loss"]].copy()
summary["file size (MB)"] = [0.0, np.nan, os.path.getsize(seq_path) / 1e6,
                             prac_prev.loc["4. 2-pipeline blend", "Model file size (MB)"], os.path.getsize(MODEL_PATH) / 1e6]
summary["predict test set (s)"] = [np.nan, np.nan, seq_s,
                                   prac_prev.loc["4. 2-pipeline blend", "Predict 5,014 test orders (s)"], np.median(times)]
summary["libraries"] = ["pandas", "LightGBM", "LightGBM", "LightGBM + XGBoost + CatBoost", "LightGBM"]
json.dump({"weights": {"late_sim": w_late, "service_sim": w_svc}, "isotonic": bool(USE_ISO),
           "holdout": comp.to_dict(), "fit": fit_tab.to_dict(), "tests": htab.reset_index().to_dict("records")},
          open(OUT + "results.json", "w"), indent=2, default=float)
print(f"notebook run time {(time.time() - T0) / 60:.1f} min")
summary.round(3)
''')

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                                "language": "python"}})
nbf.write(nb, "Task1_Parallel_Model.ipynb")
print(len(cells), "cells")
