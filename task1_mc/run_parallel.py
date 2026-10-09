"""Build the PARALLEL model and compare it with the SEQUENTIAL model (task1_mc_model.joblib).

1. Development period (< 2026-01-03): out-of-fold predictions of both branches
   (5 time blocks) -> choose the combination weights. The hold-out is not touched.
2. Hold-out 2026-01-03..2026-02-14: parallel (fit on dev) vs sequential (fit on dev,
   predictions saved in significance_rows.csv) on the same 5,173 deliveries.
3. Paired day-level bootstrap tests of the difference.
4. Final parallel model on all training data -> joblib, test predictions, timing.
"""
import os, sys, time, json
import numpy as np, pandas as pd, joblib
from sklearn.metrics import log_loss, roc_auc_score, mean_absolute_error as mae, mean_squared_error as mse

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from mc_task1 import Context, build_frame, oof_sim_features, time_blocks
from parallel_task1 import ParallelTask1Model, LGBBranch, choose_weights, SIM_SVC

DATA = os.path.join(HERE, "..", "data") + "/"
PKG = os.path.join(HERE, "Xception_Task1_MonteCarlo")
OUT = os.path.join(PKG, "parallel_vs_sequential"); os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, "parallel_log.txt"), "w", encoding="utf-8")


def log(*a):
    s = " ".join(map(str, a)); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


ctx = Context(DATA)
x = build_frame(pd.read_csv(DATA + "Training Data/deliveries_train.csv"),
                pd.read_csv(DATA + "Training Data/route_legs_train.csv"), ctx)
dev, hold = x[x.date < "2026-01-03"], x[(x.date >= "2026-01-03") & (x.date <= "2026-02-14")]

# ---------------------------------------------------------------- 1. weights from dev OOF
log("[1] Out-of-fold predictions on the development period")
sim_oof = oof_sim_features(dev, ctx, k=5, n_draws=100, log=log)
blk = time_blocks(dev.date, 5)
lp, ls = np.zeros(len(dev)), np.zeros(len(dev))
for b in range(5):
    tr, va = blk != b, blk == b
    br = LGBBranch().fit(dev[tr])
    lp[va], ls[va] = br.predict(dev[va])
w_late, w_svc, grid = choose_weights(sim_oof.sim_p_late.values, sim_oof[SIM_SVC].values, lp, ls,
                                     dev.late.values, dev.svc.values)
grid.to_csv(os.path.join(OUT, "weight_search_dev.csv"), index=False)
log(f"   chosen weights (share given to the simulator): late {w_late:.2f}, service {w_svc:.2f}")
log(grid.round(4).to_string(index=False))

# ---------------------------------------------------------------- 2. hold-out comparison
log("\n[2] Hold-out 2026-01-03..2026-02-14")
t0 = time.time()
par_dev = ParallelTask1Model(w_late, w_svc).fit(dev, ctx)
log(f"   parallel dev fit {time.time() - t0:.0f}s")
pp = par_dev.predict_parts(hold)
seq = pd.read_csv(os.path.join(PKG, "significance_rows.csv"))
assert (seq.delivery_id.values == hold.delivery_id.values).all()
y, yl = hold.svc.values, hold.late.values


def plain(name, s, p):
    flag = p >= .5
    return {"Model": name,
            "Avg service error (min)": mae(y, s), "Service RMSE (min)": mse(y, s) ** .5,
            "Service within ±5 min (%)": 100 * (np.abs(s - y) <= 5).mean(),
            "Late/on-time correct (%)": 100 * (flag == (yl == 1)).mean(),
            "Late caught (of %d)" % yl.sum(): int((flag & (yl == 1)).sum()),
            "False alarms": int((flag & (yl == 0)).sum()),
            "Predicted late count": p.sum(),
            "Late log-loss": log_loss(yl, np.clip(p, 1e-3, 1 - 1e-3)), "Late AUC": roc_auc_score(yl, p)}


res = pd.DataFrame([
    plain("Branch A alone: simulator", pp.sim_svc.values, pp.sim_late.values),
    plain("Branch B alone: LightGBM", pp.lgb_svc.values, pp.lgb_late.values),
    plain("PARALLEL (A and B averaged)", pp.pred_service_min.values, pp.pred_late_prob.values),
    plain("SEQUENTIAL (ours, A feeds B)", seq.ours_svc.values, seq.ours_late.values),
])
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
log(res.round(4).to_string(index=False))
res.to_csv(os.path.join(OUT, "holdout_comparison.csv"), index=False)

# ---------------------------------------------------------------- 3. paired tests (day bootstrap)
rng = np.random.default_rng(7); B = 10000
days = hold.date.values; ud = np.unique(days); idx = [np.where(days == d)[0] for d in ud]


def boot(d):
    s = np.array([d[i].sum() for i in idx]); c = np.array([len(i) for i in idx])
    pick = rng.integers(0, len(ud), (B, len(ud)))
    return s[pick].sum(1) / c[pick].sum(1)


def ll_row(p):
    p = np.clip(p, 1e-3, 1 - 1e-3); return -(yl * np.log(p) + (1 - yl) * np.log(1 - p))


ps, pl = pp.pred_service_min.values, pp.pred_late_prob.values
ss, sl = seq.ours_svc.values, seq.ours_late.values
tests = {"Avg service error (min)": np.abs(ps - y) - np.abs(ss - y),
         "Service within ±5 min (pts)": 100 * ((np.abs(ss - y) <= 5).astype(float) - (np.abs(ps - y) <= 5)),
         "Late/on-time correct (pts)": 100 * (((sl >= .5) == (yl == 1)).astype(float) - ((pl >= .5) == (yl == 1))),
         "Late log-loss": ll_row(pl) - ll_row(sl)}
trows = []
for k, d in tests.items():
    bs = boot(d); lo, hi = np.percentile(bs, [2.5, 97.5])
    p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    trows.append({"Measure": k, "Sequential advantage": d.mean(), "95% CI (by day)": f"[{lo:.4f}, {hi:.4f}]",
                  "p-value": p, "Significant at 5%?": "yes" if p < .05 else "no"})
tt = pd.DataFrame(trows)
log("\nPaired tests (positive = sequential better):\n" + tt.round(4).to_string(index=False))
tt.to_csv(os.path.join(OUT, "significance_parallel_vs_sequential.csv"), index=False)

# ---------------------------------------------------------------- 4. final parallel model + timing
log("\n[4] Final parallel model on all training data")
t0 = time.time(); par = ParallelTask1Model(w_late, w_svc).fit(x, ctx); fit_s = time.time() - t0
path = os.path.join(OUT, "task1_parallel_model.joblib"); joblib.dump(par, path, compress=3)
log(f"   final fit {fit_s:.0f}s (+ dev out-of-fold weight search, done once), saved {os.path.getsize(path) / 1e6:.1f} MB")

to = pd.read_csv(DATA + "Test Data/task1_test_inputs.csv"); tl = pd.read_csv(DATA + "Test Data/route_legs_test.csv")
timing = {}
for name, f in [("parallel", path), ("sequential", os.path.join(PKG, "task1_mc_model.joblib"))]:
    ts = []
    for _ in range(3):
        t0 = time.time(); m = joblib.load(f); pred = m.predict(to, tl); ts.append(time.time() - t0)
    timing[name] = float(np.median(ts))
    if name == "parallel":
        tmpl = pd.read_csv(DATA + "Submission Templates/submission_task1.csv")
        sub = tmpl[["delivery_id"]].merge(pred, on="delivery_id", how="left")
        assert (sub.delivery_id.values == tmpl.delivery_id.values).all() and sub.notna().all().all()
        sub.round({"pred_service_min": 2, "pred_late_prob": 4}).to_csv(
            os.path.join(OUT, "submission_task1_parallel.csv"), index=False)
        log(f"   parallel test predictions: mean service {sub.pred_service_min.mean():.2f}, "
            f"mean P(late) {sub.pred_late_prob.mean():.4f}")
log(f"   load + predict 5,014 test orders (median of 3): parallel {timing['parallel']:.2f}s, "
    f"sequential {timing['sequential']:.2f}s")
prac = pd.DataFrame({"Model": ["PARALLEL", "SEQUENTIAL (ours)"],
                     "Trained LightGBM models": [6, 6],
                     "Model file size (MB)": [os.path.getsize(path) / 1e6,
                                              os.path.getsize(os.path.join(PKG, "task1_mc_model.joblib")) / 1e6],
                     "Final training (min)": [fit_s / 60, 227 / 60],
                     "Load + predict test set (s)": [timing["parallel"], timing["sequential"]]})
log(prac.round(2).to_string(index=False))
prac.to_csv(os.path.join(OUT, "practical_comparison.csv"), index=False)
json.dump(dict(w_late=w_late, w_svc=w_svc, holdout=res.to_dict("records"), tests=trows,
               practical=prac.to_dict("records")), open(os.path.join(OUT, "parallel_results.json"), "w"),
          indent=2, default=float)
