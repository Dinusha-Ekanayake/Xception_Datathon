"""Choose the service-time corrector objective (L2 vs L1 vs blend) using
time-blocked CV on the development period only, then report the matching
in-sample / CV / hold-out rows for the overfitting table."""
import os, sys, json
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from mc_task1 import Context, build_frame, oof_sim_features, time_blocks, fit_es, lgbm, STATIC, CORR_F
from sklearn.metrics import mean_absolute_error as mae, mean_squared_error as mse
DATA = os.path.join(HERE, "..", "data") + "/"
ctx = Context(DATA)
x = build_frame(pd.read_csv(DATA + "Training Data/deliveries_train.csv"), pd.read_csv(DATA + "Training Data/route_legs_train.csv"), ctx)
dev = x[x.date < "2026-01-03"]
oof = oof_sim_features(dev, ctx, k=5, n_draws=100)          # same seeds as run_task1.py -> identical features
Z = pd.concat([dev[STATIC], oof], axis=1)[CORR_F]; y = dev.svc.values
blk = time_blocks(dev.date, 5); p2 = np.zeros(len(y)); p1 = np.zeros(len(y))
for b in range(5):
    tr, va = blk != b, blk == b
    p2[va] = fit_es(lgbm("regression", learning_rate=0.03), Z[tr], y[tr], dev.date.values[tr]).predict(Z[va])
    p1[va] = fit_es(lgbm("regression_l1", learning_rate=0.03), Z[tr], y[tr], dev.date.values[tr]).predict(Z[va])
m2 = fit_es(lgbm("regression", learning_rate=0.03), Z, y, dev.date.values)
rows = []
for nm, p in [("L2", p2), ("L1", p1), ("blend", (p1 + p2) / 2)]:
    rows.append(dict(objective=nm, cv_MAE=mae(y, p), cv_RMSE=mse(y, p) ** .5))
r = pd.DataFrame(rows); print(r.round(4).to_string(index=False))
ins = m2.predict(Z)
out = dict(cv=rows, l2_in_sample=dict(MAE=mae(y, ins), RMSE=mse(y, ins) ** .5),
           l2_cv=dict(MAE=mae(y, p2), RMSE=mse(y, p2) ** .5))
print(out["l2_in_sample"], out["l2_cv"])
r.to_csv(os.path.join(HERE, "out", "svc_objective_cv.csv"), index=False)
json.dump(out, open(os.path.join(HERE, "out", "svc_objective_cv.json"), "w"), indent=2, default=float)
