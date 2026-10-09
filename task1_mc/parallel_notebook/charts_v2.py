"""New chart code for the Task 1 notebook: one shared style cell + one replacement per chart cell.
Each chart cell is matched by the image file it saves."""

STYLE = r'''
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#1d1d1b", "#55544f", "#8f8d86", "#e9e8e3"
BLUE, ORANGE, AQUA, GRAY, LIGHT = "#2a78d6", "#eb6834", "#1baf7a", "#bdbbb3", "#a8c8ef"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "figure.dpi": 110, "savefig.dpi": 200,
    "font.family": ["Inter", "Segoe UI", "DejaVu Sans"], "font.size": 10,
    "axes.edgecolor": GRID, "axes.linewidth": 1, "axes.labelcolor": INK2, "axes.labelsize": 10, "axes.labelpad": 6,
    "axes.titlesize": 13, "axes.titleweight": "semibold", "axes.titlecolor": INK, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False, "legend.fontsize": 9.5,
    "lines.linewidth": 2.2, "lines.solid_capstyle": "round"})


def title(ax, text, sub=None):
    """Left-aligned title stating the finding, with a smaller context line underneath."""
    ax.set_title(text, pad=24 if sub else 10)
    if sub:
        ax.text(0, 1.025, sub, transform=ax.transAxes, color=INK2, fontsize=9.5, va="bottom", ha="left")


def bar_labels(ax, pos, vals, fmt="{:.0f}", horizontal=False):
    for p, v in zip(pos, vals):
        if horizontal:
            ax.annotate(fmt.format(v), (v, p), xytext=(5, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
        else:
            ax.annotate(fmt.format(v), (p, v), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9, color=INK)


def value_axis(ax, axis="y"):
    ax.grid(False)
    (ax.yaxis if axis == "y" else ax.xaxis).grid(True)


def lollipop(ax, series, text, sub=None, fmt="{:.2f}", highlight="PARALLEL"):
    """Close values: dot + stem, highlighted model in blue, others gray."""
    names, vals = list(series.index)[::-1], np.asarray(series.values, float)[::-1]
    ys = np.arange(len(names))
    lo, hi = vals.min(), vals.max(); pad = (hi - lo) * 0.18 or 0.05
    cols = [BLUE if highlight.lower() in n.lower() else GRAY for n in names]
    ax.hlines(ys, lo - pad, vals, color=cols, linewidth=2.4, alpha=0.55)
    ax.scatter(vals, ys, s=100, color=cols, zorder=3, edgecolor=SURF, linewidth=1.5)
    for y, v in zip(ys, vals):
        ax.annotate(fmt.format(v), (v, y), xytext=(9, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.set_xlim(lo - pad, hi + pad * 1.8); ax.set_ylim(-0.6, len(names) - 0.4)
    ax.set_yticks(ys); ax.set_yticklabels(names); value_axis(ax, "x")
    title(ax, text, sub)


def savefig(name):
    plt.tight_layout(); plt.savefig(OUT + name, bbox_inches="tight"); plt.show()
'''

CHARTS = {}

CHARTS["eda_01_waiting.png"] = r'''
early = df.arrival_m < df.wo
dwell = df.leave_outlet_m - df.arrival_m
fig, ax = plt.subplots(figsize=(10, 4.3))
bins = np.arange(0, 91, 2)
ax.hist(dwell[early], bins=bins, color=GRAY, alpha=0.65, label="time at outlet  (leave − arrival)")
ax.hist(df.svc[early], bins=bins, color=BLUE, alpha=0.85, label="service label  (leave − max(arrival, window open))")
top = ax.get_ylim()[1]
for v, t, dy in [(dwell[early].median(), "median time at outlet", 0.62), (df.svc[early].median(), "median service", 0.92)]:
    ax.axvline(v, color=INK2, linestyle=(0, (4, 3)), linewidth=1.2)
    ax.annotate(f"{t}: {v:.0f} min", (v, top * dy), xytext=(6, 0), textcoords="offset points", fontsize=9, color=INK)
ax.set_xlabel("minutes"); ax.set_ylabel("deliveries"); ax.legend(loc="center right")
title(ax, "Waiting is not unloading", f"{early.sum():,} deliveries that arrived before the window opened")
savefig("eda_01_waiting.png")
print(f"early arrivals: {early.sum():,} | median time at outlet {dwell[early].median():.0f} min | median service {df.svc[early].median():.0f} min"
      f" | trucks that left before the window opened: {(df.leave_outlet_m < df.wo).sum()}")
'''

CHARTS["eda_02_labels.png"] = r'''
brands, cols = ["Fresh", "Style", "Tech"], [BLUE, ORANGE, AQUA]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.3), gridspec_kw={"width_ratios": [1.5, 1]})
data = [df.svc[df.brand == b].values for b in brands]
bp = ax[0].boxplot(data, vert=False, widths=0.5, showfliers=False, patch_artist=True,
                   medianprops=dict(color=INK, linewidth=2), whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED))
for patch, c in zip(bp["boxes"], cols):
    patch.set(facecolor=c, alpha=0.35, edgecolor=c, linewidth=1.5)
for i, d in enumerate(data):
    ax[0].annotate(f"median {np.median(d):.0f} min", (np.median(d), i + 1), xytext=(0, 24), textcoords="offset points",
                   ha="center", fontsize=9, color=INK)
ax[0].set_yticks([1, 2, 3]); ax[0].set_yticklabels(brands); ax[0].invert_yaxis(); value_axis(ax[0], "x")
ax[0].set_xlabel("service time (min)")
title(ax[0], "Style and Tech take 3× longer to unload", "Service time by brand · box = middle 50%, whiskers = typical range")
lr = df.groupby("brand").late.mean().reindex(brands) * 100
ax[1].barh(range(3), lr.values, color=cols, height=0.55); bar_labels(ax[1], range(3), lr.values, "{:.1f}%", horizontal=True)
ax[1].set_yticks(range(3)); ax[1].set_yticklabels(brands); ax[1].invert_yaxis(); value_axis(ax[1], "x")
ax[1].set_xlim(0, lr.max() * 1.25); ax[1].set_xlabel("% late")
title(ax[1], "Lateness is mostly a Fresh problem", "Share of deliveries arriving after the window closed")
savefig("eda_02_labels.png")
'''

CHARTS["eda_03_delay_buildup.png"] = r'''
L = df.sort_values(["route_id", "seq"])
same = (L.actual_depart_m == L.groupby("route_id").leave_outlet_m.shift())[L.seq > 0].mean()
f = df[df.brand == "Fresh"]
behind = (f.arrival_m - f.planned_arrival_m).groupby(f.seq.clip(upper=7)).mean()
late_by_stop = 100 * f.late.groupby(f.seq.clip(upper=7)).mean()
labels = [str(s + 1) if s < 7 else "8+" for s in behind.index]
xs = np.arange(len(labels))
fig, ax = plt.subplots(1, 2, figsize=(13, 4.3))
ax[0].bar(xs, behind.values, color=BLUE, width=0.62); bar_labels(ax[0], xs, behind.values, "{:.0f}")
ax[0].set_xticks(xs); ax[0].set_xticklabels(labels); ax[0].set_ylim(0, behind.max() * 1.15)
ax[0].set_xlabel("stop number on the route"); ax[0].set_ylabel("minutes behind plan")
title(ax[0], "Delay builds up stop by stop", "Average minutes behind the planned arrival · Fresh")
ax[1].fill_between(xs, late_by_stop.values, color=ORANGE, alpha=0.12)
ax[1].plot(xs, late_by_stop.values, color=ORANGE, marker="o", markersize=8, markeredgecolor=SURF, markeredgewidth=1.5)
for i in [0, len(xs) - 1]:
    ax[1].annotate(f"{late_by_stop.values[i]:.0f}%", (xs[i], late_by_stop.values[i]), xytext=(0, 10), textcoords="offset points",
                   ha="center", fontsize=9.5, color=INK, fontweight="semibold")
ax[1].set_xticks(xs); ax[1].set_xticklabels(labels); ax[1].set_ylim(0, 100)
ax[1].set_xlabel("stop number on the route"); ax[1].set_ylabel("% late")
title(ax[1], "So lateness climbs along the route", "Share of Fresh deliveries arriving late, by stop number")
savefig("eda_03_delay_buildup.png")
print(f"the next leg departs exactly when the previous stop finishes: {100 * same:.1f}% of legs")
'''

CHARTS["eda_04_late_unload.png"] = r'''
lateby = pd.cut(f.arrival_m - f.wc, [-999, -30, 0, 30, 999], labels=["early >30", "early ≤30", "late ≤30", "late >30"])
m = f.groupby(lateby, observed=True).svc.median()
xs = np.arange(len(m))
fig, ax = plt.subplots(figsize=(8.5, 4.3))
ax.bar(xs, m.values, color=[GRAY, GRAY, ORANGE, ORANGE], width=0.6); bar_labels(ax, xs, m.values, "{:.0f} min")
ax.set_xticks(xs); ax.set_xticklabels(["> 30 min early", "0–30 min early", "0–30 min late", "> 30 min late"])
ax.set_ylim(0, m.max() * 1.18); ax.set_xlabel("arrival compared with window close"); ax.set_ylabel("median service (min)")
title(ax, "Late trucks unload about 5 minutes slower", "Median service time by arrival status · Fresh")
savefig("eda_04_late_unload.png")
'''

CHARTS["eda_05_travel.png"] = r'''
ratio = df.actual_travel_duration_min / df.planned_travel_duration_min.clip(lower=1)
a = ratio.groupby(pd.cut(df.speed_plan, [0, 70, 80, 90, 101], labels=["≤70", "70–80", "80–90", "90–100"]), observed=True).median()
b = ratio.groupby(pd.cut(df.disruption_index, [0, 50, 70, 85, 99, 100], labels=["≤50", "50–70", "70–85", "85–99", "100"]), observed=True).median()
fig, ax = plt.subplots(1, 2, figsize=(13, 4.3))
for axis, s, col, xl, t, sub in [
        (ax[0], a, BLUE, "traffic speed index (100 = free flow)", "Congestion stretches travel time",
         "Actual ÷ planned travel time · dashed line = as planned"),
        (ax[1], b, ORANGE, "road disruption index (100 = clear roads)", "Disrupted roads stretch it far more",
         "Actual ÷ planned travel time · dashed line = as planned")]:
    xs = np.arange(len(s))
    axis.bar(xs, s.values, color=col, width=0.6); bar_labels(axis, xs, s.values, "{:.1f}×")
    axis.axhline(1, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    axis.set_xticks(xs); axis.set_xticklabels(s.index.astype(str)); axis.set_xlabel(xl); axis.set_ylim(0, s.max() * 1.18)
    title(axis, t, sub)
ax[0].set_ylabel("actual ÷ planned")
savefig("eda_05_travel.png")
'''

CHARTS["eda_06_calendar.png"] = r'''
f = df[df.brand == "Fresh"]
p = f.svc.groupby(f.pay_lag.clip(upper=5)).median()
r = f.svc.groupby(pd.cut(f.festival_ramp, [-.1, 0, .5, 1], labels=["no festival", "build-up", "final days"]), observed=True).median()
fig, ax = plt.subplots(1, 2, figsize=(13, 4.3))
xs = np.arange(len(p))
ax[0].bar(xs, p.values, color=[ORANGE] + [LIGHT] * (len(p) - 1), width=0.6); bar_labels(ax[0], xs, p.values, "{:.0f}")
ax[0].set_xticks(xs); ax[0].set_xticklabels(["payday", "+1", "+2", "+3", "+4", "+5 or more"]); ax[0].set_ylim(0, p.max() * 1.18)
ax[0].set_xlabel("days since payday"); ax[0].set_ylabel("median service (min)")
title(ax[0], "Payday means bigger, slower deliveries", "Median service time · Fresh")
xs = np.arange(len(r))
ax[1].bar(xs, r.values, color=[LIGHT, BLUE, ORANGE], width=0.6); bar_labels(ax[1], xs, r.values, "{:.0f}")
ax[1].set_xticks(xs); ax[1].set_xticklabels(r.index.astype(str)); ax[1].set_ylim(0, r.max() * 1.18)
ax[1].set_xlabel("days before a festival")
title(ax[1], "Festival build-up slows unloading", "Median service time · Fresh")
savefig("eda_06_calendar.png")
'''

CHARTS["eda_07_outlets.png"] = r'''
fr = df[(df.brand == "Fresh") & (df.dock_type == "rear_dock")]
om = fr.groupby("outlet_id", observed=True).svc.median().sort_values()
med = fr.svc.median(); xs = np.arange(len(om))
fig, ax = plt.subplots(figsize=(11.5, 4.3))
ax.vlines(xs, med, om.values, color=GRAY, linewidth=1.2)
ax.scatter(xs, om.values, s=42, color=BLUE, zorder=3, edgecolor=SURF, linewidth=1)
ax.axhline(med, color=INK2, linewidth=1.2)
ax.annotate(f"all Fresh rear-dock deliveries: {med:.0f} min", (xs[2], med), xytext=(0, 6), textcoords="offset points", fontsize=9, color=INK2)
for i, off in [(0, (8, -4)), (len(om) - 1, (-8, -4))]:
    ax.annotate(f"{om.index[i]}: {om.values[i]:.0f} min", (xs[i], om.values[i]), xytext=off, textcoords="offset points",
                ha="left" if i == 0 else "right", va="top", fontsize=9, color=INK, fontweight="semibold")
ax.set_xticks([]); ax.set_xlabel(f"{len(om)} outlets, sorted by median service time"); ax.set_ylabel("median service (min)")
title(ax, "Same dock type, very different outlets", "Median service time of each Fresh outlet with a rear dock")
savefig("eda_07_outlets.png")
'''

CHARTS["eda_08_slack.png"] = r'''
s = 100 * df.late.groupby(pd.cut(df.plan_slack, [-999, 0, 30, 60, 90, 120, 999],
                                 labels=["≤ 0", "0–30", "30–60", "60–90", "90–120", "> 120"]), observed=True).mean()
xs = np.arange(len(s))
fig, ax = plt.subplots(figsize=(9.5, 4.3))
ax.fill_between(xs, s.values, color=ORANGE, alpha=0.12)
ax.plot(xs, s.values, color=ORANGE, marker="o", markersize=8, markeredgecolor=SURF, markeredgewidth=1.5)
for x_, v in zip(xs, s.values):
    ax.annotate(f"{v:.0f}%", (x_, v), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=9.5, color=INK)
ax.set_xticks(xs); ax.set_xticklabels(s.index.astype(str)); ax.set_ylim(0, 112)
ax.set_xlabel("planned slack before the window closes (min)"); ax.set_ylabel("% late")
title(ax, "Less slack in the plan, more lateness", "Share of deliveries arriving late, by planned slack")
savefig("eda_08_slack.png")
'''

CHARTS["02_weight_search.png"] = r'''
w_late, w_svc, wtab = search_weights(oof, dev.late.values, dev.svc.values)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.3))
for a, col, w, t, sub in [
        (ax[0], "late_logloss", w_late, "P(late): a mix beats either branch alone", "Log-loss on out-of-fold predictions · lower is better"),
        (ax[1], "service_MAE", w_svc, "Service time: the same story", "Average error (min) on out-of-fold predictions · lower is better")]:
    xs, ys = 100 * wtab.simulator_share.values, wtab[col].values
    a.plot(xs, ys, color=BLUE)
    yb = ys[np.isclose(wtab.simulator_share.values, w)][0]
    a.scatter([100 * w], [yb], s=90, color=ORANGE, zorder=3, edgecolor=SURF, linewidth=1.5)
    a.set_ylim(ys.min() - 0.18 * (ys.max() - ys.min()), ys.max() + 0.05 * (ys.max() - ys.min()))
    a.annotate(f"chosen: {100 * w:.0f}% simulator", (100 * w, yb), xytext=(0, -12), textcoords="offset points",
               ha="center", va="top", fontsize=9.5, color=INK, fontweight="semibold")
    a.annotate("LightGBM only", (xs[0], ys[0]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK2)
    a.annotate("simulator only", (xs[-1], ys[-1]), xytext=(-6, 0), textcoords="offset points", ha="right", va="center", fontsize=9, color=INK2)
    a.set_xlabel("simulator share of the blend (%)"); title(a, t, sub)
savefig("02_weight_search.png")
print(f"P(late): {100 * w_late:.0f}% simulator / {100 * (1 - w_late):.0f}% LightGBM")
print(f"service: {100 * w_svc:.0f}% simulator / {100 * (1 - w_svc):.0f}% LightGBM")
'''

CHARTS["03_training_curves.png"] = r'''
fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6)); axes = axes.ravel()
for a, (name, (c, best)) in zip(axes, curves.items()):
    it = np.arange(1, len(c["train"]) + 1)
    for k, col in [("train", BLUE), ("validation", ORANGE), ("holdout", AQUA)]:
        a.plot(it, c[k], color=col, linewidth=1.8)
    a.axvline(best, color=INK2, linestyle=(0, (4, 3)), linewidth=1.1)
    lo = min(min(c[k][5:]) for k in c); hi = max(max(c[k][5:]) for k in c); pad = 0.06 * (hi - lo)
    a.set_ylim(lo - pad, hi + pad)
    a.annotate(f"{best} trees", (best, hi + pad), xytext=(5, -13), textcoords="offset points", fontsize=8.5, color=INK2)
    model, metric = name.split("  [")
    title(a, model, metric.rstrip("]") + " by number of trees")
    a.set_xlabel("trees")
leg = axes[-1]; leg.axis("off")
for i, (k, col, txt) in enumerate([("train", BLUE, "data the model learns from"),
                                    ("validation", ORANGE, "latest 15% of development dates"),
                                    ("holdout", AQUA, "6 future weeks, never trained on")]):
    y = 0.78 - 0.15 * i
    leg.plot([0.04, 0.16], [y, y], color=col, linewidth=3, transform=leg.transAxes)
    leg.text(0.2, y, f"{k}: {txt}", transform=leg.transAxes, va="center", fontsize=10, color=INK)
leg.plot([0.04, 0.16], [0.33, 0.33], color=INK2, linestyle=(0, (4, 3)), linewidth=1.5, transform=leg.transAxes)
leg.text(0.2, 0.33, "chosen number of trees (early stopping)", transform=leg.transAxes, va="center", fontsize=10, color=INK)
leg.text(0.04, 0.95, "How to read", transform=leg.transAxes, fontsize=12, fontweight="semibold", color=INK)
savefig("03_training_curves.png")
'''

CHARTS["04_overfitting_check.png"] = r'''
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.3))
for a, col, t in [(ax[0], "service MAE (min)", "Service error"), (ax[1], "late log-loss", "Lateness log-loss")]:
    v, xs = fit_tab[col].values, np.arange(3)
    a.bar(xs, v, color=[BLUE, ORANGE, AQUA], width=0.55); bar_labels(a, xs, v, "{:.3f}")
    a.set_xticks(xs); a.set_xticklabels(["train\n(seen data)", "cross-validation\n(unseen blocks)", "holdout\n(unseen future)"])
    a.set_ylim(0, v.max() * 1.2)
    title(a, f"{t}: no large gap", "Lower is better")
savefig("04_overfitting_check.png")
'''

CHARTS["05_error_reduction_steps.png"] = r'''
fig, ax = plt.subplots(1, 2, figsize=(13.5, 4))
lollipop(ax[0], steps["avg service error (min)"], "Service error (min)", "Holdout · lower is better", fmt="{:.3f}", highlight="final")
lollipop(ax[1], steps["late log-loss"], "Lateness log-loss", "Holdout · lower is better", fmt="{:.3f}", highlight="final")
ax[1].set_yticklabels([])
savefig("05_error_reduction_steps.png")
'''

CHARTS["06_calibration.png"] = r'''
bins = [0, .02, .05, .1, .2, .4, .6, .8, .95, 1]
fig, ax = plt.subplots(figsize=(6.4, 6))
ax.grid(True)
ax.plot([0, 1], [0, 1], color=GRAY, linewidth=1.5, linestyle=(0, (4, 3)))
ax.annotate("perfect calibration", (0.7, 0.7), xytext=(6, -14), textcoords="offset points", rotation=45, fontsize=9, color=INK2)
for col, c, lab in ([("raw_late", GRAY, "before calibration")] if USE_ISO else []) + [("late", BLUE, FINAL)]:
    g = pd.DataFrame({"p": p_hold[col], "y": yh_l}).groupby(pd.cut(p_hold[col], bins, include_lowest=True), observed=True)
    pm, ym, n = g.p.mean(), g.y.mean(), g.size()
    ax.plot(pm, ym, color=c, linewidth=1.4, alpha=0.6)
    ax.scatter(pm, ym, s=30 + 300 * n / n.max(), color=c, edgecolor=SURF, linewidth=1.2, zorder=3, label=lab)
ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.set_aspect("equal")
ax.set_xlabel("predicted chance of being late"); ax.set_ylabel("actual share late")
ax.legend(loc="upper left", markerscale=0.5)
title(ax, "Predicted risk matches reality", "Holdout · dot size = number of deliveries")
savefig("06_calibration.png")
pd.DataFrame({"predicted": p_hold.late.groupby(pd.cut(p_hold.late, bins, include_lowest=True), observed=True).mean(),
              "observed": pd.Series(yh_l, index=hold.index).groupby(pd.cut(p_hold.late, bins, include_lowest=True), observed=True).mean(),
              "deliveries": p_hold.late.groupby(pd.cut(p_hold.late, bins, include_lowest=True), observed=True).size()}).round(3)
'''

CHARTS["07_route_simulation.png"] = r'''
cand = hold.groupby("route_id").agg(n=("seq", "size"), late=("late", "sum"), brand=("brand_i", "first"))
rid = cand[(cand.n >= 5) & (cand.late >= 1) & (cand.late < cand.n) & (cand.brand == 0)].index[0]
route = hold[hold.route_id == rid]
_, kept = sim_dev.simulate(route, keep_draws_for=[rid]); r = kept[rid]
to_clock = lambda m: f"{int(m // 60):02d}:{int(m % 60):02d}"
fig, ax = plt.subplots(figsize=(12.5, 5))
for i in range(len(r["seq"])):
    a = r["arrivals"][i]; pl = (a > r["wc"][i]).mean()
    body = ax.violinplot(a, positions=[i], widths=0.75, showextrema=False)["bodies"][0]
    body.set(facecolor=BLUE, alpha=0.28, edgecolor=BLUE, linewidth=1)
    ax.hlines(r["wc"][i], i - 0.4, i + 0.4, color=ORANGE, linewidth=2.6)
    ax.scatter([i], [r["planned"][i]], color=INK, s=30, zorder=3)
    ax.scatter([i], [route.arrival_m.values[i]], marker="X", color=AQUA, s=90, zorder=4, edgecolor=SURF, linewidth=0.8)
    ax.annotate(f"{100 * pl:.0f}% late", (i, max(a.max(), r["wc"][i])), xytext=(0, 6), textcoords="offset points",
                ha="center", fontsize=9.5, color=INK, fontweight="semibold" if pl >= 0.5 else "normal")
ax.set_xticks(range(len(r["seq"]))); ax.set_xticklabels([f"stop {s + 1}" for s in r["seq"]])
ax.yaxis.set_major_locator(plt.MultipleLocator(30))
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: to_clock(v))); ax.set_ylabel("arrival time")
ax.legend(handles=[Patch(facecolor=BLUE, alpha=0.35, label="500 simulated arrivals"),
                   Line2D([], [], color=ORANGE, linewidth=2.6, label="window closes"),
                   Line2D([], [], marker="o", color=INK, linestyle="", label="planned arrival"),
                   Line2D([], [], marker="X", color=AQUA, linestyle="", markersize=9, label="actual arrival")],
          loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4)
title(ax, "Delay piles up stop by stop", f"Route {rid} · {len(r['seq'])} Fresh stops · holdout · each stop simulated 500 times")
savefig("07_route_simulation.png")
'''

CHARTS["08_model_comparison.png"] = r'''
show = ["avg service error (min)", "service within ±5 min (%)", "late/on-time correct (%)", "false alarms"]
nice = {"avg service error (min)": ("Service error (min)", "lower is better", "{:.2f}"),
        "service within ±5 min (%)": ("Service within ±5 min (%)", "higher is better", "{:.1f}"),
        "late/on-time correct (%)": ("Late/on-time correct (%)", "higher is better", "{:.1f}"),
        "false alarms": ("False alarms", "lower is better", "{:.0f}")}
fig, axes = plt.subplots(1, 4, figsize=(19, 4.4))
for a, col in zip(axes, show):
    t, sub, fmt = nice[col]
    lollipop(a, comp[col], t, f"Holdout · {sub}", fmt=fmt)
    if a is not axes[0]:
        a.set_yticklabels([])
savefig("08_model_comparison.png")
'''

CHARTS["09_hypothesis_test.png"] = r'''
fig, axes = plt.subplots(1, len(boots), figsize=(20, 4.5))
for a, (name, (bt, margin)) in zip(axes, boots.items()):
    lo95, hi95 = np.percentile(bt, [2.5, 97.5])
    lo, hi = min(bt.min(), 0), max(bt.max(), 0); pad = 0.12 * (hi - lo)
    if margin is not None:
        a.axvspan(-margin, margin, color=AQUA, alpha=0.10, zorder=0)
    a.hist(bt, bins=50, color=GRAY, alpha=0.9)
    a.axvline(0, color=INK, linewidth=1.3)
    a.axvline(bt.mean(), color=BLUE, linewidth=2)
    a.hlines(a.get_ylim()[1] * 0.04, lo95, hi95, color=BLUE, linewidth=5, alpha=0.5)
    a.set_xlim(lo - pad, hi + pad); a.set_yticks([]); a.grid(False)
    v = htab.loc[name, "verdict"]
    short = "not significant" if v.startswith("not") else ("significant, but negligible" if "inside" in v else "significant")
    title(a, name[0].upper() + name[1:], f"{short} · p = {htab.loc[name, 'p-value']:.3f}")
fig.legend(handles=[Line2D([], [], color=INK, linewidth=1.3, label="no difference"),
                    Line2D([], [], color=BLUE, linewidth=2, label="observed advantage"),
                    Line2D([], [], color=BLUE, linewidth=5, alpha=0.5, label="95% range (resampling days)"),
                    Patch(facecolor=AQUA, alpha=0.25, label="practical margin (±1 min / ±1 pt)")],
           loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.08))
savefig("09_hypothesis_test.png")
for name, r in htab.iterrows():
    print(f"{name:32s} → {r['verdict']}  (p = {r['p-value']:.3f})")
'''
