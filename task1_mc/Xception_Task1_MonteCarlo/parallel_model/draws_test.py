"""Does 500 Monte Carlo draws give a significantly different error than 100 draws?

Parallel model fitted on the development period only (dates < 2026-01-03), with the weights the
notebook chose on development out-of-fold data (results.json). Hold-out 2026-01-03..2026-02-14,
5,173 deliveries with real outcomes. The same fitted model is run with 100 and with 500 draws;
the only difference between the two predictions is the number of draws.

Paired tests per measure (positive = 500 draws better), resampling whole days (10,000 resamples),
plus an equivalence check against practical margins (service ±1 min, accuracy ±1 pt).
Repeated for 3 random seeds.
"""
import os, sys, json, time
import numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from parallel_model import Context, prepare, Simulator, LGBBranch, mix_late

DATA = os.path.join(HERE, "..", "..", "data") + "/"
OUT = os.path.join(HERE, "..", "Xception_Task1_MonteCarlo", "parallel_model")
cfg = json.load(open(os.path.join(OUT, "results.json")))
W_LATE, W_SVC = cfg["weights"]["late_sim"], cfg["weights"]["service_sim"]
assert not cfg["isotonic"]

ctx = Context(DATA)
x = prepare(pd.read_csv(DATA + "Training Data/deliveries_train.csv"),
            pd.read_csv(DATA + "Training Data/route_legs_train.csv"), ctx)
dev, hold = x[x.date < "2026-01-03"], x[(x.date >= "2026-01-03") & (x.date <= "2026-02-14")]
t0 = time.time()
sim, branch = Simulator(ctx, 500, seed=123).fit(dev), LGBBranch().fit(dev)
pl_lgb, ps_lgb = branch.predict(hold)
print(f"dev model fitted in {time.time() - t0:.0f}s | weights late {W_LATE}, service {W_SVC}")

y, yl = hold.svc.values, hold.late.values
days = hold.date.values; uniq = np.unique(days); idx = [np.where(days == d)[0] for d in uniq]
rng = np.random.default_rng(99); B = 10000


def predict(n, seed):
    sim.n, sim.seed = n, seed
    s = sim.simulate(hold)
    return (W_SVC * s.sim_svc.values + (1 - W_SVC) * ps_lgb,
            np.clip(mix_late(s.sim_p_late.values, pl_lgb, W_LATE), 0.001, 0.999))


def ll(p):
    p = np.clip(p, 1e-3, 1 - 1e-3); return -(yl * np.log(p) + (1 - yl) * np.log(1 - p))


def boot(d):
    s = np.array([d[i].sum() for i in idx]); c = np.array([len(i) for i in idx])
    pick = rng.integers(0, len(uniq), (B, len(uniq)))
    return s[pick].sum(1) / c[pick].sum(1)


rows, levels = [], []
for seed in [123, 1, 2]:
    s100, p100 = predict(100, seed)
    s500, p500 = predict(500, seed)
    for n, s, p in [(100, s100, p100), (500, s500, p500)]:
        levels.append({"seed": seed, "draws": n, "avg service error (min)": np.abs(s - y).mean(),
                       "late/on-time correct (%)": 100 * ((p >= .5) == (yl == 1)).mean(),
                       "late log-loss": ll(p).mean()})
    tests = {"avg service error (min)": (np.abs(s100 - y) - np.abs(s500 - y), 1.0),
             "service within ±5 min (pts)": (100 * ((np.abs(s500 - y) <= 5).astype(float) - (np.abs(s100 - y) <= 5)), 1.0),
             "late/on-time correct (pts)": (100 * (((p500 >= .5) == (yl == 1)).astype(float) - ((p100 >= .5) == (yl == 1))), 1.0),
             "late log-loss": (ll(p100) - ll(p500), None)}
    for name, (d, margin) in tests.items():
        bt = boot(d)
        p_boot = min(1.0, 2 * min((bt <= 0).mean(), (bt >= 0).mean()))
        p_wil = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        lo90, hi90 = np.percentile(bt, [5, 95])
        equiv = None if margin is None else bool(lo90 > -margin and hi90 < margin)
        rows.append({"seed": seed, "measure": name, "500-draw advantage": d.mean(),
                     "95% CI (by day)": "[%.4f, %.4f]" % tuple(np.percentile(bt, [2.5, 97.5])),
                     "p (day bootstrap)": p_boot, "p (Wilcoxon, per delivery)": p_wil,
                     "significant at 5%?": "yes" if p_boot < .05 else "no",
                     "equivalent within margin?": "—" if equiv is None else ("yes" if equiv else "no")})

lv = pd.DataFrame(levels); res = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print("\nHold-out error by number of draws:\n" + lv.round(4).to_string(index=False))
print("\nPaired tests (positive = 500 draws better):\n" + res.round(4).to_string(index=False))
lv.to_csv(os.path.join(OUT, "draws_100_vs_500_levels.csv"), index=False)
res.to_csv(os.path.join(OUT, "draws_100_vs_500_tests.csv"), index=False)
