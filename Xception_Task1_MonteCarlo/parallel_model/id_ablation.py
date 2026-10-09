"""Ablation: parallel model with vs without outlet_id / vehicle_id.
Fitted on development data (< 2026-01-03), scored on the hold-out (2026-01-03..2026-02-14),
same weights as the notebook (results.json). Paired day-bootstrap tests on the difference."""
import os, sys, json, time
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import parallel_model as P

DATA = os.path.join(HERE, "..", "..", "data") + "/"
OUT = os.path.join(HERE, "..", "Xception_Task1_MonteCarlo", "parallel_model")
cfg = json.load(open(os.path.join(OUT, "results.json")))
WL, WS = cfg["weights"]["late_sim"], cfg["weights"]["service_sim"]
IDS = ["outlet_id", "vehicle_id"]

ctx = P.Context(DATA)
x = P.prepare(pd.read_csv(DATA + "Training Data/deliveries_train.csv"),
              pd.read_csv(DATA + "Training Data/route_legs_train.csv"), ctx)
dev, hold = x[x.date < "2026-01-03"], x[(x.date >= "2026-01-03") & (x.date <= "2026-02-14")]
y, yl = hold.svc.values, hold.late.values
FULL_STATIC, FULL_DEP = list(P.STATIC_ALL), list(P.DEP_ALL)


def run(drop):
    P.STATIC_ALL = [f for f in FULL_STATIC if f not in drop]
    P.DEP_ALL = [f for f in FULL_DEP if f not in drop]
    t = time.time()
    sim, br = P.Simulator(ctx, 500, seed=123).fit(dev), P.LGBBranch().fit(dev)
    s = sim.simulate(hold); pl, ps = br.predict(hold)
    svc = WS * s.sim_svc.values + (1 - WS) * ps
    late = np.clip(P.mix_late(s.sim_p_late.values, pl, WL), 0.001, 0.999)
    print(f"  fitted + predicted in {time.time() - t:.0f}s")
    return svc, late, ps, pl


def ll(p):
    p = np.clip(p, 1e-3, 1 - 1e-3); return -(yl * np.log(p) + (1 - yl) * np.log(1 - p))


res = {}
for name, drop in [("with IDs (current)", []), ("without outlet_id / vehicle_id", IDS)]:
    print(name); res[name] = run(drop)

brand = np.array(ctx.vocab["brand"])[hold.brand_i.values]
rows = []
for name, (s, p, ps, pl) in res.items():
    flag = p >= .5
    r = {"model": name, "avg service error (min)": np.abs(s - y).mean(),
         "service within ±5 min (%)": 100 * (np.abs(s - y) <= 5).mean(),
         "late/on-time correct (%)": 100 * (flag == (yl == 1)).mean(),
         "late caught (of %d)" % yl.sum(): int((flag & (yl == 1)).sum()), "false alarms": int((flag & (yl == 0)).sum()),
         "late log-loss": ll(p).mean(), "late AUC": roc_auc_score(yl, p),
         "LightGBM branch alone: service error": np.abs(ps - y).mean(), "LightGBM branch alone: log-loss": ll(pl).mean()}
    for b in ["Fresh", "Style", "Tech"]:
        r[f"{b} service error"] = np.abs(s[brand == b] - y[brand == b]).mean()
    rows.append(r)
tab = pd.DataFrame(rows).set_index("model").T

# paired day-bootstrap: positive = keeping IDs is better
(s1, p1, _, _), (s0, p0, _, _) = res.values()
days = hold.date.values; uniq = np.unique(days); idx = [np.where(days == d)[0] for d in uniq]
rng = np.random.default_rng(5); B = 10000
def boot(d):
    sm = np.array([d[i].sum() for i in idx]); c = np.array([len(i) for i in idx])
    pick = rng.integers(0, len(uniq), (B, len(uniq))); return sm[pick].sum(1) / c[pick].sum(1)
tests = []
for name, d in {"avg service error (min)": np.abs(s0 - y) - np.abs(s1 - y),
                "late/on-time correct (pts)": 100 * (((p1 >= .5) == (yl == 1)).astype(float) - ((p0 >= .5) == (yl == 1))),
                "late log-loss": ll(p0) - ll(p1)}.items():
    bt = boot(d); p = min(1.0, 2 * min((bt <= 0).mean(), (bt >= 0).mean()))
    tests.append({"measure": name, "advantage of keeping IDs": d.mean(),
                  "95% CI (by day)": "[%.4f, %.4f]" % tuple(np.percentile(bt, [2.5, 97.5])), "p-value": p,
                  "significant?": "yes" if p < .05 else "no"})
pd.set_option("display.width", 220)
print("\n" + tab.round(4).to_string())
print("\nPaired tests (positive = keeping IDs is better):\n" + pd.DataFrame(tests).round(4).to_string(index=False))
tab.to_csv(os.path.join(OUT, "id_ablation.csv")); pd.DataFrame(tests).to_csv(os.path.join(OUT, "id_ablation_tests.csv"), index=False)
