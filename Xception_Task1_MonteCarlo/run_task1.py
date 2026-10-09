"""Train, validate and package the Task 1 Monte Carlo + ML model.

Steps
 1. Forward hold-out: develop on dates < 2026-01-03, test on the last 6 weeks of
    training data (2026-01-03 .. 2026-02-14), which is right before the real test period.
 2. Baselines vs simulator-only vs final model on the hold-out.
 3. Overfitting checks: train vs time-blocked CV vs hold-out for the corrector,
    in-sample vs out-of-fold for the simulator components, calibration table.
 4. Refit on all training data, predict the test set, time the inference, save.
"""
import json, os, sys, time
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score, brier_score_loss, mean_absolute_error, mean_squared_error

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mc_task1 import (Context, build_frame, Task1Model, oof_sim_features, time_blocks, fit_es, lgbm,
                      STATIC, CORR_F)

DATA = os.path.join(HERE, "..", "data") + "/"
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, "run_log.txt"), "w", encoding="utf-8")


def log(*a):
    s = " ".join(str(v) for v in a)
    print(s, flush=True)
    LOG.write(s + "\n"); LOG.flush()


def metrics(name, y_late, p, y_svc, s):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return dict(model=name, n=len(y_late), svc_MAE=mean_absolute_error(y_svc, s),
                svc_RMSE=mean_squared_error(y_svc, s) ** 0.5,
                late_logloss=log_loss(y_late, p), late_brier=brier_score_loss(y_late, p),
                late_AUC=roc_auc_score(y_late, p) if len(np.unique(p)) > 1 else 0.5)


t_all = time.time()
ctx = Context(DATA)
d = pd.read_csv(DATA + "Training Data/deliveries_train.csv")
L = pd.read_csv(DATA + "Training Data/route_legs_train.csv")
x = build_frame(d, L, ctx)
log(f"training stops: {len(x)}  dates {x.date.min()}..{x.date.max()}  late rate {x.late.mean():.4f}  "
    f"service mean {x.svc.mean():.2f} median {x.svc.median():.1f}")

HOLD_START = "2026-01-03"
dev, hold = x[x.date < HOLD_START], x[x.date >= HOLD_START]
log(f"dev {len(dev)} rows ({dev.date.min()}..{dev.date.max()}), hold-out {len(hold)} rows "
    f"({hold.date.min()}..{hold.date.max()})")

# ------------------------------------------------------------------ 1. development fit
log("\n[1] Development model (fit on dev only)")
t0 = time.time()
dev_oof = oof_sim_features(dev, ctx, k=5, n_draws=100, log=log)
m_dev = Task1Model(n_draws=100).fit(dev, ctx, log=log, sim_oof=dev_oof)
log(f"   dev fit time {time.time() - t0:.0f}s")
ph = m_dev.predict_parts(hold)

# ------------------------------------------------------------------ 2. baselines + scores on hold-out
log("\n[2] Hold-out scores (2026-01-03..2026-02-14, never used for fitting)")
yl, ys = hold.late.values, hold.svc.values
rows = []
rows.append(metrics("B0 base rate + service allowance", yl, np.full(len(yl), dev.late.mean()),
                    ys, hold.service_allowance_min.values))
o_rate = dev.groupby("outlet_id").late.mean(); o_med = dev.groupby("outlet_id").svc.median()
rows.append(metrics("B1 outlet late rate + outlet median service", yl,
                    hold.outlet_id.map(o_rate).fillna(dev.late.mean()).values,
                    ys, hold.outlet_id.map(o_med).fillna(dev.svc.median()).values))
# B2: one-shot LightGBM on static features only (no simulator) - the "plain ML" baseline
b2l = fit_es(lgbm("binary", learning_rate=0.03, num_leaves=31, min_child_samples=100), dev[STATIC], dev.late.values, dev.date.values)
b2s = fit_es(lgbm("regression_l1", learning_rate=0.03), dev[STATIC], dev.svc.values, dev.date.values)
rows.append(metrics("B2 plain LightGBM (no simulator)", yl, b2l.predict_proba(hold[STATIC])[:, 1],
                    ys, b2s.predict(hold[STATIC])))
rows.append(metrics("M1 Monte Carlo simulator only", yl, ph.sim_p_late.values, ys, ph.sim_svc_med.values))
rows.append(metrics("M2 simulator + ML corrector (svc L2)", yl, ph.pred_late_prob.values, ys, ph.svc_l2.values))
rows.append(metrics("M2 simulator + ML corrector (svc L1)", yl, ph.pred_late_prob.values, ys, ph.svc_l1.values))
rows.append(metrics("FINAL simulator + ML corrector (svc L1/L2 blend)", yl, ph.pred_late_prob.values,
                    ys, ph.pred_service_min.values))
res = pd.DataFrame(rows)
log(res.round(4).to_string(index=False))
res.to_csv(os.path.join(OUT, "holdout_scores.csv"), index=False)

# ------------------------------------------------------------------ 3. overfitting checks
log("\n[3] Overfitting checks")
Zdev = pd.concat([dev[STATIC], dev_oof], axis=1)
ins = metrics("corrector in-sample (dev, train fit)", dev.late.values,
              m_dev.late_model.predict_proba(Zdev[CORR_F])[:, 1], dev.svc.values,
              0.5 * m_dev.svc_l2.predict(Zdev[CORR_F]) + 0.5 * m_dev.svc_l1.predict(Zdev[CORR_F]))
# time-blocked CV of the corrector on dev
blk = time_blocks(dev.date, 5)
cvp, cvs = np.zeros(len(dev)), np.zeros(len(dev))
for b in range(5):
    tr, va = blk != b, blk == b
    ml = fit_es(lgbm("binary", learning_rate=0.03, num_leaves=31, min_child_samples=100),
                Zdev[CORR_F][tr], dev.late.values[tr], dev.date.values[tr])
    s2 = fit_es(lgbm("regression", learning_rate=0.03), Zdev[CORR_F][tr], dev.svc.values[tr], dev.date.values[tr])
    s1 = fit_es(lgbm("regression_l1", learning_rate=0.03), Zdev[CORR_F][tr], dev.svc.values[tr], dev.date.values[tr])
    cvp[va] = ml.predict_proba(Zdev[CORR_F][va])[:, 1]
    cvs[va] = 0.5 * s2.predict(Zdev[CORR_F][va]) + 0.5 * s1.predict(Zdev[CORR_F][va])
cv = metrics("corrector 5-fold time-blocked CV (dev)", dev.late.values, cvp, dev.svc.values, cvs)
ho = [r for r in rows if r["model"].startswith("FINAL")][0].copy(); ho["model"] = "hold-out (forward, unseen)"
ov = pd.DataFrame([ins, cv, ho])
log(ov.round(4).to_string(index=False))
ov.to_csv(os.path.join(OUT, "overfit_check.csv"), index=False)
per_fold = pd.DataFrame([metrics(f"CV fold {b + 1}", dev.late.values[blk == b], cvp[blk == b],
                                 dev.svc.values[blk == b], cvs[blk == b]) for b in range(5)])
log(per_fold.round(4).to_string(index=False))

# simulator component fit: in-sample vs out-of-fold residual spread
comp_rows = []
for nm, c in [("departure delay", m_dev.simulator.dep), ("travel time", m_dev.simulator.trv),
              ("service time", m_dev.simulator.svc)]:
    oof_sd = float(np.sqrt(np.mean(np.concatenate([p for p in c.pools.values()]) ** 2)))
    comp_rows.append(dict(component=nm, trees=c.model.n_estimators,
                          oof_within_route_resid_sd=oof_sd, route_effect_sd=c.sig_u))
log(pd.DataFrame(comp_rows).to_string(index=False))

# calibration of P(late) on the hold-out
cal = pd.DataFrame({"p": ph.pred_late_prob.values, "y": yl, "ps": ph.sim_p_late.values})
cal["bin"] = pd.cut(cal.p, [0, .02, .05, .1, .2, .4, .6, .8, .95, 1], include_lowest=True)
calt = cal.groupby("bin", observed=True).agg(n=("y", "size"), mean_pred=("p", "mean"), observed=("y", "mean"))
log("\nCalibration of final P(late) on hold-out:\n" + calt.round(3).to_string())
calt.to_csv(os.path.join(OUT, "calibration_holdout.csv"))
by_brand = pd.DataFrame([metrics(b, yl[hold.brand.values == i], ph.pred_late_prob.values[hold.brand.values == i],
                                 ys[hold.brand.values == i], ph.pred_service_min.values[hold.brand.values == i])
                         for i, b in enumerate(ctx.vocab["brand"])])
log("\nHold-out by brand:\n" + by_brand.round(4).to_string(index=False))

# feature importance of the corrector (gain)
imp = pd.DataFrame({"feature": CORR_F,
                    "late_gain": m_dev.late_model.booster_.feature_importance("gain"),
                    "svc_gain": m_dev.svc_l1.booster_.feature_importance("gain")})
imp["late_share"] = imp.late_gain / imp.late_gain.sum(); imp["svc_share"] = imp.svc_gain / imp.svc_gain.sum()
imp = imp.sort_values("late_share", ascending=False)
log("\nTop corrector features (share of gain):\n" + imp.head(15)[["feature", "late_share", "svc_share"]].round(3).to_string(index=False))
imp.to_csv(os.path.join(OUT, "feature_importance.csv"), index=False)

# ------------------------------------------------------------------ 4. final model on all training data
log("\n[4] Final model: refit on all training data (2024-01-01..2026-02-14)")
t0 = time.time()
final = Task1Model(n_draws=100, k_oof=6).fit(x, ctx, log=log)
fit_s = time.time() - t0
log(f"   final fit time {fit_s:.0f}s")
final.sim_oof_ = None                     # training artefact, not needed for inference
path = os.path.join(OUT, "task1_mc_model.joblib")
joblib.dump(final, path, compress=3)
log(f"   saved {path} ({os.path.getsize(path) / 1e6:.1f} MB)")

# inference timing: cold load + predict the full test set, repeated
to = pd.read_csv(DATA + "Test Data/task1_test_inputs.csv")
tl = pd.read_csv(DATA + "Test Data/route_legs_test.csv")
times = []
for i in range(3):
    t0 = time.time()
    mdl = joblib.load(path)
    t1 = time.time()
    pred = mdl.predict(to, tl)
    t2 = time.time()
    times.append((t1 - t0, t2 - t1))
load_s = np.median([a for a, _ in times]); pred_s = np.median([b for _, b in times])
log(f"   inference: load {load_s:.2f}s, predict {len(to)} orders / {tl.route_id.nunique()} routes in "
    f"{pred_s:.2f}s  -> {1000 * pred_s / len(to):.2f} ms per order (median of 3 runs, "
    f"{final.n_draws} Monte Carlo draws per route)")
# single-route latency
one = tl.route_id.iloc[0]
t0 = time.time(); mdl.predict(to[to.route_id == one], tl[tl.route_id == one]); one_s = time.time() - t0
log(f"   single route ({(tl.route_id == one).sum()} stops): {1000 * one_s:.0f} ms")

# submission, in template order
tmpl = pd.read_csv(DATA + "Submission Templates/submission_task1.csv")
sub = tmpl[["delivery_id"]].merge(pred, on="delivery_id", how="left")
assert len(sub) == len(tmpl) and (sub.delivery_id.values == tmpl.delivery_id.values).all()
assert sub.pred_service_min.notna().all() and sub.pred_late_prob.between(0, 1).all()
sub["pred_service_min"] = sub.pred_service_min.round(2)
sub["pred_late_prob"] = sub.pred_late_prob.round(4)
sub.to_csv(os.path.join(OUT, "submission_task1.csv"), index=False)
log(f"   submission: {len(sub)} rows, mean service {sub.pred_service_min.mean():.2f}, "
    f"mean P(late) {sub.pred_late_prob.mean():.4f}")
log("\n" + sub.head().to_string(index=False))

json.dump(dict(holdout=rows, overfit=[ins, cv, ho], components=comp_rows,
               inference=dict(load_s=load_s, predict_s=pred_s, n_orders=len(to),
                              ms_per_order=1000 * pred_s / len(to), single_route_ms=1000 * one_s),
               final_fit_s=fit_s, total_s=time.time() - t_all),
          open(os.path.join(OUT, "metrics.json"), "w"), indent=2, default=float)
log(f"\nTotal run time {time.time() - t_all:.0f}s")
