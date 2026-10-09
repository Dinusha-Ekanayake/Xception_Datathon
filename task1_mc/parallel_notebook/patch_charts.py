p = "build_notebook.py"; s = open(p, encoding="utf-8").read()


def rep(a, b):
    global s
    assert a in s, a[:80]
    s = s.replace(a, b)


# global: grid behind marks + dot-plot helper
rep('''"legend.frameon": False, "font.size": 10, "lines.linewidth": 2})''',
    '''"legend.frameon": False, "font.size": 10, "lines.linewidth": 2, "axes.axisbelow": True})''')
rep('''def savefig(name):''', '''def dotplot(ax, series, title, fmt="{:.3f}", highlight="PARALLEL"):
    names, vals = list(series.index)[::-1], np.asarray(series.values, float)[::-1]
    ys = np.arange(len(names))
    ax.scatter(vals, ys, s=110, zorder=3, color=[BLUE if highlight in n else GRAY for n in names])
    for y, v in zip(ys, vals):
        ax.annotate(fmt.format(v), (v, y), textcoords="offset points", xytext=(0, 10), ha="center", color=INK, fontsize=9)
    pad = (vals.max() - vals.min()) * 0.15 or 0.05
    ax.set_xlim(vals.min() - pad, vals.max() + pad); ax.set_ylim(-0.6, len(names) - 0.3)
    ax.set_yticks(ys); ax.set_yticklabels(names); ax.set_title(title, fontsize=10)

def savefig(name):''')

# 01: replace the single 100% bar with delay build-up by stop
rep('''ax[1].bar(["next departure = previous leave"], [100 * same], color=BLUE, width=0.4)
ax[1].set_ylim(0, 105); ax[1].set_title("Delays carry along the route"); ax[1].set_ylabel("% of legs")
ax[1].text(0, 100 * same + 1, f"{100 * same:.0f}%", ha="center", color=INK)''',
    '''d = (x.arrival_m - x.planned_arrival_m).groupby(x.seq).mean().loc[:7]
ax[1].bar([str(s + 1) for s in d.index], d.values, color=BLUE, width=0.6)
ax[1].set_title("Delays build up along the route"); ax[1].set_xlabel("stop number")
ax[1].set_ylabel("avg minutes behind plan")
print(f"next leg departs exactly when the previous stop finishes: {100 * same:.1f}% of legs")''')

# 03: legend in every panel, no direct labels (they collided)
rep('''        a.plot(it, c[k], color=col, label=k)
        a.annotate(k, (it[-1], c[k][-1]), textcoords="offset points", xytext=(-4, 6), ha="right", color=col, fontsize=9)''',
    '''        a.plot(it, c[k], color=col, label=k)''')
rep('''    a.set_title(name, fontsize=10); a.set_xlabel("boosting rounds (trees)")
axes[0].legend(loc="upper right")''',
    '''    a.set_title(name, fontsize=10); a.set_xlabel("boosting rounds (trees)"); a.legend(loc="upper right", fontsize=9)''')

# 07: labels follow the calibration decision
rep('''iso = IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds="clip").fit(raw_oof, dev.late.values) if USE_ISO else None''',
    '''iso = IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds="clip").fit(raw_oof, dev.late.values) if USE_ISO else None
FINAL = "parallel + calibration (final)" if USE_ISO else "parallel (final)"
print("isotonic calibration used:", USE_ISO)''')

# 10
rep('''                      "parallel blend": plain(p_hold.svc.values, p_hold.raw_late.values),
                      "parallel + calibration (final)": plain(p_hold.svc.values, p_hold.late.values)}).T''',
    '''                      **({"parallel blend (before calibration)": plain(p_hold.svc.values, p_hold.raw_late.values)} if USE_ISO else {}),
                      FINAL: plain(p_hold.svc.values, p_hold.late.values)}).T''')
rep('''for a, col in [(ax[0], "avg service error (min)"), (ax[1], "late log-loss")]:
    v = steps[col]
    a.barh(v.index[::-1], v.values[::-1], color=[BLUE, GRAY, GRAY, GRAY], height=0.55)
    for i, val in enumerate(v.values[::-1]):
        a.text(val, i, f" {val:.3f}", va="center", color=INK)
    a.set_xlim(v.min() * 0.9, v.max() * 1.06); a.set_title(col + " (holdout)")''',
    '''for a, col in [(ax[0], "avg service error (min)"), (ax[1], "late log-loss")]:
    dotplot(a, steps[col], col + " (holdout, lower is better)", highlight="final")
ax[1].set_yticklabels([])''')
rep('''for col, c, lab in [("raw_late", GRAY, "before calibration"), ("late", BLUE, "final (calibrated)")]:''',
    '''for col, c, lab in ([("raw_late", GRAY, "before calibration")] if USE_ISO else []) + [("late", BLUE, FINAL)]:''')

# 12: dot plots (bars on a cut axis exaggerate small gaps)
rep('''for a, col in zip(axes, show):
    v = comp[col]
    colors = [BLUE if k.startswith("PARALLEL") else GRAY for k in v.index]
    a.barh(v.index[::-1], v.values[::-1], color=colors[::-1], height=0.6)
    for i, val in enumerate(v.values[::-1]):
        a.text(val, i, f" {val:.2f}" if val < 100 else f" {val:.0f}", va="center", color=INK, fontsize=9)
    lo = v.min(); a.set_xlim(lo * 0.85 if "%" not in col else lo - 3, v.max() * 1.08 if "%" not in col else 100)
    a.set_title(col, fontsize=10)
    if a is not axes[0]: a.set_yticklabels([])''',
    '''better = {"avg service error (min)": "lower", "service within ±5 min (%)": "higher",
          "late/on-time correct (%)": "higher", "false alarms": "lower"}
for a, col in zip(axes, show):
    dotplot(a, comp[col], f"{col} ({better[col]} is better)", fmt="{:.0f}" if col == "false alarms" else "{:.2f}")
    if a is not axes[0]: a.set_yticklabels([])''')

# 13: readable x range
rep('''    a.axvline(bt.mean(), color=BLUE, linewidth=2)
    if margin is not None:
        a.axvspan(-margin, margin, color=AQUA, alpha=0.12)''',
    '''    a.axvline(bt.mean(), color=BLUE, linewidth=2)
    lo, hi = min(bt.min(), 0), max(bt.max(), 0); pad = 0.1 * (hi - lo)
    a.set_xlim(lo - pad, hi + pad)
    if margin is not None:
        a.axvspan(-margin, margin, color=AQUA, alpha=0.12)
        a.annotate(f"margin ±{margin:g}" + (" (beyond view)" if margin > hi + pad else ""), (0.02, 0.92),
                   xycoords="axes fraction", color=INK2, fontsize=8)''')
rep('''axes[0].annotate("shaded = ±practical margin", (0.02, 0.92), xycoords="axes fraction", color=INK2, fontsize=9)
''', '')

# 11: half-hour ticks
rep('''ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: to_clock(v))); ax.set_ylabel("arrival time")''',
    '''ax.yaxis.set_major_locator(plt.MultipleLocator(30))
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: to_clock(v))); ax.set_ylabel("arrival time")''')
open(p, "w", encoding="utf-8").write(s)
print("patched")
