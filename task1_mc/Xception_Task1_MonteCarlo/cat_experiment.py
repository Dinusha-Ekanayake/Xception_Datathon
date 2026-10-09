"""Does treating id-like columns as LightGBM categoricals (instead of integer codes) help?
Same dev fit / hold-out as run_task1.py; compares with the current numeric-code model."""
import os, sys, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mc_task1 as M
from sklearn.metrics import log_loss, roc_auc_score, mean_absolute_error as mae, mean_squared_error as mse

DATA = os.path.join(HERE, "..", "data") + "/"
ctx = M.Context(DATA)
x = M.build_frame(pd.read_csv(DATA + "Training Data/deliveries_train.csv"),
                  pd.read_csv(DATA + "Training Data/route_legs_train.csv"), ctx)
dev, hold = x[x.date < "2026-01-03"], x[(x.date >= "2026-01-03") & (x.date <= "2026-02-14")]
num = pd.read_csv(os.path.join(HERE, "Xception_Task1_MonteCarlo", "significance_rows.csv"))
assert (num.delivery_id.values == hold.delivery_id.values).all()


def report(name, s, p, y=hold.svc.values, yl=hold.late.values):
    flag = p >= .5
    return dict(model=name, svc_MAE=mae(y, s), svc_RMSE=mse(y, s) ** .5, within5=100 * (np.abs(s - y) <= 5).mean(),
                late_logloss=log_loss(yl, np.clip(p, 1e-3, 1 - 1e-3)), late_AUC=roc_auc_score(yl, p),
                correct=100 * (flag == (yl == 1)).mean(), caught=int((flag & (yl == 1)).sum()),
                false_alarms=int((flag & (yl == 0)).sum()))


rows = [report("numeric codes (current)", num.ours_svc.values, num.ours_late.values)]
M.USE_CAT = True
t = time.time()
m = M.Task1Model(n_draws=100).fit(dev, ctx, log=lambda *a: None,
                                   sim_oof=M.oof_sim_features(dev, ctx, k=5, n_draws=100, log=lambda *a: None))
ph = m.predict_parts(hold)
rows.append(report("native categoricals", ph.pred_service_min.values, ph.pred_late_prob.values))
sim_only = [report("  simulator only, numeric", np.nan_to_num(num.ours_svc.values), num.ours_late.values)]
print(f"cat fit {time.time() - t:.0f}s")
r = pd.DataFrame(rows); pd.set_option("display.width", 200)
print(r.round(4).to_string(index=False))
r.to_csv(os.path.join(HERE, "Xception_Task1_MonteCarlo", "categorical_experiment.csv"), index=False)
pd.DataFrame({"delivery_id": hold.delivery_id.values, "cat_svc": ph.pred_service_min.values,
              "cat_late": ph.pred_late_prob.values}).to_csv(os.path.join(HERE, "out", "cat_rows.csv"), index=False)
