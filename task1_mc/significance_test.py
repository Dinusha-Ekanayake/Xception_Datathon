"""Paired significance tests: Monte Carlo + ML (ours) vs 2-pipeline blend.

Same 5,173 unseen deliveries (2026-01-03..2026-02-14) for both models.

Deliveries on the same day share traffic, road conditions and calendar, so they
are not independent. The main tests therefore resample whole DAYS (cluster
bootstrap); the classic per-delivery tests are reported alongside for reference.

Two questions are asked:
  1. Difference test  - is the blend's advantage different from zero?
  2. Equivalence test - is the advantage smaller than a practical margin (TOST)?
     Margins: service 1.0 min (labels are recorded in whole minutes, so a gap
     below 1 min is below the data's own resolution); late/on-time accuracy and
     late-caught rate 1 percentage point.
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from mc_task1 import Context, build_frame, Task1Model, oof_sim_features

DATA = os.path.join(HERE, "..", "data") + "/"
OUT = os.path.join(HERE, "Xception_Task1_MonteCarlo")
B = 10000
rng = np.random.default_rng(2026)

# ------------------------------------------------------------------ per-row predictions
rows_path = os.path.join(OUT, "significance_rows.csv")
if os.path.exists(rows_path):
    df = pd.read_csv(rows_path)
else:
    ctx = Context(DATA)
    x = build_frame(pd.read_csv(DATA + "Training Data/deliveries_train.csv"),
                    pd.read_csv(DATA + "Training Data/route_legs_train.csv"), ctx)
    dev, hold = x[x.date < "2026-01-03"], x[(x.date >= "2026-01-03") & (x.date <= "2026-02-14")]
    m = Task1Model(n_draws=100).fit(dev, ctx, log=lambda *a: None,
                                     sim_oof=oof_sim_features(dev, ctx, k=5, n_draws=100, log=lambda *a: None))
    ph = m.predict_parts(hold)
    bl = pd.read_csv(os.path.join(HERE, "..", "datathon_final", "models", "validation_task1_rows.csv"))
    bl = bl[bl.fold == "F_last6w_2026"].set_index("delivery_id").loc[hold.delivery_id]
    df = pd.DataFrame({"delivery_id": hold.delivery_id.values, "date": hold.date.values,
                       "route_id": hold.route_id.values, "y_svc": hold.svc.values, "y_late": hold.late.values,
                       "ours_svc": ph.pred_service_min.values, "ours_late": ph.pred_late_prob.values,
                       "blend_svc": bl.final_svc.values, "blend_late": bl.final_late.values})
    df.to_csv(rows_path, index=False)

y, yl = df.y_svc.values, df.y_late.values
ae_o, ae_b = np.abs(df.ours_svc - y).values, np.abs(df.blend_svc - y).values
ok_o = ((df.ours_late >= .5) == (yl == 1)).values.astype(float)
ok_b = ((df.blend_late >= .5) == (yl == 1)).values.astype(float)
w5_o, w5_b = (ae_o <= 5).astype(float), (ae_b <= 5).astype(float)
late = yl == 1
caught_o, caught_b = (df.ours_late >= .5).values & late, (df.blend_late >= .5).values & late

# per-row "blend advantage" (positive = blend better)
metrics = {
    "Avg service error (min)":        dict(d=ae_o - ae_b, unit="min", margin=1.0, scale=1),
    "Service within ±5 min (pts)":    dict(d=w5_b - w5_o, unit="pts", margin=1.0, scale=100),
    "Late/on-time correct (pts)":     dict(d=ok_b - ok_o, unit="pts", margin=1.0, scale=100),
    "Late deliveries caught (pts)":   dict(d=(caught_b.astype(float) - caught_o)[late], unit="pts", margin=1.0,
                                           scale=100, mask=late),
}

days = df.date.values
uniq = np.unique(days)
day_idx = [np.where(days == d)[0] for d in uniq]


def day_bootstrap(d, mask=None):
    """Cluster bootstrap over days of the mean blend advantage."""
    full = np.zeros(len(df)); m = np.ones(len(df), bool) if mask is None else mask
    full[m] = d
    sums = np.array([full[i].sum() for i in day_idx]); cnts = np.array([m[i].sum() for i in day_idx])
    pick = rng.integers(0, len(uniq), size=(B, len(uniq)))
    return sums[pick].sum(1) / np.maximum(cnts[pick].sum(1), 1)


res = []
for name, s in metrics.items():
    d, k = s["d"], s["scale"]
    mean = d.mean() * k
    boot = day_bootstrap(d, s.get("mask")) * k
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p_boot = min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))   # two-sided, H0: no difference
    lo90, hi90 = np.percentile(boot, [5, 95])                              # TOST at 5% uses the 90% CI
    equiv = (lo90 > -s["margin"]) and (hi90 < s["margin"])
    # classic per-delivery tests (assume independence)
    if name.startswith("Avg service"):
        p_classic = stats.ttest_rel(ae_o, ae_b).pvalue; classic = "paired t-test"
        p_wil = stats.wilcoxon(ae_o, ae_b).pvalue
    else:
        a, b = {"Service within ±5 min (pts)": (w5_o, w5_b), "Late/on-time correct (pts)": (ok_o, ok_b),
                "Late deliveries caught (pts)": (caught_o[late].astype(float), caught_b[late].astype(float))}[name]
        n01, n10 = int(((a == 0) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum())
        p_classic = stats.binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
        classic = f"exact McNemar (blend-only right {n01}, ours-only right {n10})"
        p_wil = np.nan
    res.append({"Measure": name, "Blend advantage": round(mean, 3), "95% CI (day bootstrap)": f"[{lo:.3f}, {hi:.3f}]",
                "p-value (day bootstrap)": round(p_boot, 4), "Significant at 5%?": "yes" if p_boot < .05 else "no",
                "Classic test": classic, "p-value (classic)": float(f"{p_classic:.3g}"),
                "Wilcoxon p": None if np.isnan(p_wil) else float(f"{p_wil:.3g}"),
                "Equivalence margin": f"±{s['margin']} {s['unit']}", "90% CI": f"[{lo90:.3f}, {hi90:.3f}]",
                "Practically equivalent (TOST 5%)?": "yes" if equiv else "no"})

r = pd.DataFrame(res)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print(f"n = {len(df)} deliveries on {len(uniq)} days, late = {int(late.sum())}, bootstrap B = {B}")
print(f"ours MAE {ae_o.mean():.3f}  blend MAE {ae_b.mean():.3f}")
print(r.to_string(index=False))
r.to_csv(os.path.join(OUT, "significance_results.csv"), index=False)
json.dump(res, open(os.path.join(OUT, "significance_results.json"), "w"), indent=2, default=str)
