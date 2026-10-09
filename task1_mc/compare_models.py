"""Four-model comparison for Task 1 on one shared, unseen evaluation set.

Models
  1. Statistical baseline   - each outlet's historical late rate and median service time
  2. Single LightGBM        - one LightGBM for lateness, one for service, same static features
  3. Monte Carlo + ML (ours)- task1_mc_model architecture (simulator + corrector)
  4. 2-pipeline blend       - datathon_final (pipelines A + B, LightGBM/XGBoost/CatBoost)

Evaluation rows: 2026-01-03 .. 2026-02-14. Models 1-3 are fitted on dates < 2026-01-03;
model 4's saved validation predictions were fitted on dates < 2026-01-01. Every row is
therefore unseen by every model.

Measures are kept plain-language: minutes of error, % within 5 minutes, % of late
deliveries caught, false alarms, predicted vs actual number of late deliveries, speed, size.
"""
import os, sys, time, json, pickle, subprocess
import numpy as np, pandas as pd, joblib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
from mc_task1 import Context, build_frame, Task1Model, oof_sim_features, fit_es, lgbm, STATIC

DATA = os.path.join(ROOT, "data") + "/"
BLEND_DIR = os.path.join(ROOT, "datathon_final")
# the blend was built with Python 3.12 + pinned libraries (catboost, xgboost 3.2); run it in that env
BLEND_PY = os.environ.get("BLEND_PY", sys.executable)
OUT = os.path.join(HERE, "Xception_Task1_MonteCarlo")
HOLD_START, HOLD_END = "2026-01-03", "2026-02-14"

ctx = Context(DATA)
x = build_frame(pd.read_csv(DATA + "Training Data/deliveries_train.csv"),
                pd.read_csv(DATA + "Training Data/route_legs_train.csv"), ctx)
dev, hold = x[x.date < HOLD_START], x[(x.date >= HOLD_START) & (x.date <= HOLD_END)]

# ---------------------------------------------------------------- predictions on the hold-out
P = {}
t0 = time.time()
o_rate, o_med = dev.groupby("outlet_id").late.mean(), dev.groupby("outlet_id").svc.median()
P["1. Statistical baseline"] = (hold.outlet_id.map(o_med).fillna(dev.svc.median()).values,
                                hold.outlet_id.map(o_rate).fillna(dev.late.mean()).values)
train_s = {"1. Statistical baseline": time.time() - t0}

t0 = time.time()
lg_late = fit_es(lgbm("binary", learning_rate=0.03, num_leaves=31, min_child_samples=100),
                 dev[STATIC], dev.late.values, dev.date.values)
lg_svc = fit_es(lgbm("regression_l1", learning_rate=0.03), dev[STATIC], dev.svc.values, dev.date.values)
train_s["2. Single LightGBM"] = time.time() - t0
P["2. Single LightGBM"] = (lg_svc.predict(hold[STATIC]), lg_late.predict_proba(hold[STATIC])[:, 1])

t0 = time.time()
mc = Task1Model(n_draws=100).fit(dev, ctx, log=lambda *a: None,
                                  sim_oof=oof_sim_features(dev, ctx, k=5, n_draws=100, log=lambda *a: None))
train_s["3. Monte Carlo + ML (ours)"] = time.time() - t0
ph = mc.predict_parts(hold)
P["3. Monte Carlo + ML (ours)"] = (ph.pred_service_min.values, ph.pred_late_prob.values)

bl = pd.read_csv(os.path.join(BLEND_DIR, "models", "validation_task1_rows.csv"))
bl = bl[bl.fold == "F_last6w_2026"].set_index("delivery_id")
keep = hold.delivery_id.isin(bl.index).values
print(f"hold-out rows {len(hold)}, also scored by the blend: {keep.sum()}")
P["4. 2-pipeline blend"] = (bl.loc[hold.delivery_id, "final_svc"].values if keep.all() else None,
                            bl.loc[hold.delivery_id, "final_late"].values if keep.all() else None)
assert keep.all(), "blend predictions missing for some hold-out rows"
assert np.allclose(bl.loc[hold.delivery_id, "y_svc"].values, hold.svc.values), "label mismatch"
assert (bl.loc[hold.delivery_id, "y_late"].values == hold.late.values).all(), "label mismatch"


# ---------------------------------------------------------------- plain-language scores
def score(svc, p, y_svc, y_late):
    err = np.abs(svc - y_svc)
    flag = p >= 0.5
    tp = (flag & (y_late == 1)).sum()
    return {
        "Avg service error (min)": err.mean(),
        "Service within ±5 min (%)": 100 * (err <= 5).mean(),
        "Service within ±10 min (%)": 100 * (err <= 10).mean(),
        "Late/on-time correct (%)": 100 * (flag == (y_late == 1)).mean(),
        "Late deliveries caught (%)": 100 * tp / max(1, (y_late == 1).sum()),
        "False alarms (% of flags)": 100 * (flag.sum() - tp) / max(1, flag.sum()),
        "Expected late count": p.sum(),
    }


y_s, y_l = hold.svc.values, hold.late.values
rows = {k: score(s, p, y_s, y_l) for k, (s, p) in P.items()}
tab = pd.DataFrame(rows).T
actual_late = int(y_l.sum())

# per-brand average service error (business view)
brand_names = np.array(ctx.vocab["brand"])[hold.brand.values]
brand_tab = pd.DataFrame({k: {b: np.abs(s[brand_names == b] - y_s[brand_names == b]).mean()
                              for b in ["Fresh", "Style", "Tech"]} for k, (s, _) in P.items()}).T

# ---------------------------------------------------------------- practical: speed, size, complexity
to = pd.read_csv(DATA + "Test Data/task1_test_inputs.csv")
tl = pd.read_csv(DATA + "Test Data/route_legs_test.csv")
infer_s, size_mb, n_models, libs = {}, {}, {}, {}

xt = build_frame(to, tl, ctx)
t0 = time.time(); xt.outlet_id.map(o_rate); xt.outlet_id.map(o_med); infer_s["1. Statistical baseline"] = time.time() - t0
size_mb["1. Statistical baseline"] = len(pickle.dumps((o_rate, o_med))) / 1e6
n_models["1. Statistical baseline"], libs["1. Statistical baseline"] = 0, "pandas (2 lookup tables)"

t0 = time.time(); xt2 = build_frame(to, tl, ctx); lg_late.predict_proba(xt2[STATIC]); lg_svc.predict(xt2[STATIC])
infer_s["2. Single LightGBM"] = time.time() - t0
_tmp = os.path.join(OUT, "_single_lgbm.joblib"); joblib.dump((lg_late, lg_svc), _tmp, compress=3)
size_mb["2. Single LightGBM"] = os.path.getsize(_tmp) / 1e6; os.remove(_tmp)   # same compression as ours
n_models["2. Single LightGBM"], libs["2. Single LightGBM"] = 2, "LightGBM"

ours = os.path.join(OUT, "task1_mc_model.joblib")
t0 = time.time(); m = joblib.load(ours); m.predict(to, tl); infer_s["3. Monte Carlo + ML (ours)"] = time.time() - t0
size_mb["3. Monte Carlo + ML (ours)"] = os.path.getsize(ours) / 1e6
n_models["3. Monte Carlo + ML (ours)"], libs["3. Monte Carlo + ML (ours)"] = 6, "LightGBM"

# blend: time it (and count its trained estimators) in its own environment
code = r"""
import time, sys, os, pandas as pd, joblib
sys.path.insert(0, '.')
t = time.time()
from src import inference as I
M = I.load_models(); o = pd.read_csv(sys.argv[1]); l = pd.read_csv(sys.argv[2])
I.predict_task1(o, l, models=M)
print('SECONDS', time.time() - t)
def cnt(obj, seen):
    if id(obj) in seen: return 0
    seen.add(id(obj))
    if type(obj).__module__.split('.')[0] in ('lightgbm', 'xgboost', 'catboost') and (hasattr(obj, 'fit') or type(obj).__name__ == 'Booster'): return 1
    if isinstance(obj, dict): return sum(cnt(v, seen) for v in obj.values())
    if isinstance(obj, (list, tuple)): return sum(cnt(v, seen) for v in obj)
    if hasattr(obj, '__dict__'): return sum(cnt(v, seen) for v in vars(obj).values())
    return 0
print('MODELS', cnt(M['A'], set()) + cnt(M['B'], set()))
"""
r = subprocess.run([BLEND_PY, "-c", code, DATA + "Test Data/task1_test_inputs.csv",
                    DATA + "Test Data/route_legs_test.csv"], cwd=BLEND_DIR, capture_output=True, text=True)
got = dict(l.split() for l in r.stdout.splitlines() if l.startswith(("SECONDS", "MODELS")))
if "SECONDS" not in got:
    print("blend run failed:", r.stderr[-2000:])
infer_s["4. 2-pipeline blend"] = float(got.get("SECONDS", "nan"))
n_models["4. 2-pipeline blend"] = int(got.get("MODELS", 0))
size_mb["4. 2-pipeline blend"] = sum(os.path.getsize(os.path.join(BLEND_DIR, "models", f)) for f in
                                     ["task1_A.joblib", "task1_B.joblib"]) / 1e6
libs["4. 2-pipeline blend"] = "LightGBM + XGBoost + CatBoost"


def count_estimators(obj, seen=None):
    seen = seen if seen is not None else set()
    if id(obj) in seen: return 0
    seen.add(id(obj))
    if type(obj).__module__.split(".")[0] in ("lightgbm", "xgboost", "catboost") and (hasattr(obj, "fit") or type(obj).__name__ == "Booster"): return 1
    if isinstance(obj, dict): return sum(count_estimators(v, seen) for v in obj.values())
    if isinstance(obj, (list, tuple)): return sum(count_estimators(v, seen) for v in obj)
    if hasattr(obj, "__dict__"): return sum(count_estimators(v, seen) for v in vars(obj).values())
    return 0


n_models["3. Monte Carlo + ML (ours)"] = count_estimators(m)

prac = pd.DataFrame({"Trained models": n_models, "Libraries": libs, "Model file size (MB)": size_mb,
                     "Predict 5,014 test orders (s)": infer_s})
train_s["4. 2-pipeline blend"] = np.nan
prac["Training time (min)"] = pd.Series(train_s) / 60
prac.loc["4. 2-pipeline blend", "Training time (min)"] = np.nan   # reported range from its README

pd.set_option("display.width", 200)
print(f"\nEvaluation: {len(hold)} deliveries, {HOLD_START}..{HOLD_END}, actual late = {actual_late}")
print(tab.round(2).to_string()); print(brand_tab.round(2).to_string()); print(prac.round(2).to_string())
json.dump(dict(n=len(hold), actual_late=actual_late, accuracy=tab.to_dict(), brand_mae=brand_tab.to_dict(),
               practical=prac.to_dict()), open(os.path.join(OUT, "comparison_results.json"), "w"),
          indent=2, default=float)
tab.to_csv(os.path.join(OUT, "comparison_accuracy.csv")); prac.to_csv(os.path.join(OUT, "comparison_practical.csv"))
brand_tab.to_csv(os.path.join(OUT, "comparison_by_brand.csv"))
