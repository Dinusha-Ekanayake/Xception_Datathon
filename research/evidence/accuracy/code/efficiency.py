"""Training/inference cost of each candidate on the full training set (to 2026-02-14) and the 5,014 test stops.
usage: py -3.13 efficiency.py   (cwd = package folder)"""
import os, sys, time, tracemalloc, gc
os.environ.setdefault('OMP_NUM_THREADS', '2'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '2'); os.environ.setdefault('MKL_NUM_THREADS', '2')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.getcwd())
import numpy as np
import pandas as pd
import joblib
import psutil
from src import data, features_b
import candidates as K

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'out')
MDIR = os.path.join(OUT, 'models_tmp'); os.makedirs(MDIR, exist_ok=True)
N_SIM_PRED = 1000            # the package default for predict (task1_b.predict n_sim=1000); 300 also timed
DAY = '2026-02-16'
proc = psutil.Process()


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


g = data.load_general(); t = data.load_task1(); fests = features_b.festivals(g['calendar'])
XB = features_b.build([('train', t['dtr'], t['ltr']), ('test', t['dte'], t['lte'])], g)
cats = K.task1_b.categories(XB); outlets = sorted(XB.outlet_id.unique())
tr = XB[XB.part == 'train']
dte, lte = t['dte'], t['lte']
dday = dte[dte.route_id.isin(lte[lte.date == DAY].route_id)]; lday = lte[lte.date == DAY]
log('train rows', len(tr), 'day stops', len(dday))


def timed(f, reps=1):
    ts = []
    for _ in range(reps):
        gc.collect(); t0 = time.perf_counter(); r = f(); ts.append(time.perf_counter() - t0)
    return r, float(np.median(ts))


def peak_mem(f):
    """(tracemalloc peak of Python/numpy allocations, peak RSS increase sampled every 5 ms incl. native LightGBM memory)"""
    import threading
    gc.collect(); rss0 = proc.memory_info().rss; mx = [rss0]; stop = [False]
    def samp():
        while not stop[0]:
            mx[0] = max(mx[0], proc.memory_info().rss); time.sleep(0.005)
    th = threading.Thread(target=samp); th.start()
    tracemalloc.start(); f(); cur, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
    stop[0] = True; th.join()
    return peak / 2 ** 20, (mx[0] - rss0) / 2 ** 20


def build(d, l):
    return features_b.build([('test', d, l)], g)


# ---------------------------------------------------------------- training
fits = {}
fits['M0a'], tt = timed(lambda: K.fit_m0a(tr)); T = {'M0a': tt}
fits['M0b'], T['M0b'] = timed(lambda: K.fit_m0b(tr))
fits['M1'], T['M1'] = timed(lambda: K.fit_m1(tr, outlets, g, fests))
log('M1 fitted', T['M1'])
# M2 = the simulator alone (OLS service model + travel residual tables); no simulation needed at training
from src.simulator import RouteSimulator, SpeedTable
fits['M2'], T['M2'] = timed(lambda: RouteSimulator(outlets, fests, SpeedTable(g['traffic_speed'])).fit(tr))
log('M2 fitted', T['M2'])
fits['M3'], T['M3'] = timed(lambda: K.fit_m3(tr, cats))
log('M3 fitted', T['M3'])
fits['M4'], T['M4'] = timed(lambda: K.fit_b(tr, cats, outlets, g, fests))
log('M4 fitted', T['M4'])


def predictor(name, nsim):
    m = fits[name]
    if name in ('M0a', 'M0b'):
        f = K.pred_m0a if name == 'M0a' else K.pred_m0b
        return lambda d, l: f(m, build(d, l))
    if name == 'M1':
        return lambda d, l: K.pred_m1(m, build(d, l))
    if name == 'M2':
        return lambda d, l: m.run(build(d, l), nsim, seed=7)
    if name == 'M3':
        return lambda d, l: K.pred_m3(m, build(d, l))
    if name == 'M4':
        def f(d, l):
            x = build(d, l); return K.pred_m4(m, x, K.run_sim(m, x, nsim))
        return f


N_MODELS = {'M0a': '2 lookup rules (no fitted model)', 'M0b': '2 lookup tables', 'M1': '2 (OLS + logistic)',
            'M2': '1 simulator (OLS + empirical residual tables)', 'M3': '3 LightGBM', 'M4': '1 simulator + 4 LightGBM',
            'A': 'documented: CatBoost/XGBoost/LightGBM ensemble + own simulator', 'M5': 'A + B'}
LIBS = {'M0a': 'numpy, pandas', 'M0b': 'numpy, pandas', 'M1': 'numpy, pandas, scikit-learn', 'M2': 'numpy, pandas',
        'M3': 'numpy, pandas, lightgbm', 'M4': 'numpy, pandas, lightgbm', 'A': 'numpy, pandas, lightgbm, xgboost, catboost, scikit-learn',
        'M5': 'numpy, pandas, lightgbm, xgboost, catboost, scikit-learn'}
rows = []
for name in ['M0a', 'M0b', 'M1', 'M2', 'M3', 'M4']:
    for nsim in ([N_SIM_PRED, 300] if name in ('M2', 'M4') else [None]):
        p = predictor(name, nsim)
        _, t_day = timed(lambda: p(dday, lday), reps=3)
        _, t_all = timed(lambda: p(dte, lte), reps=1)
        mem, rss = peak_mem(lambda: p(dte, lte))
        path = os.path.join(MDIR, f'{name}.joblib'); joblib.dump(fits[name], path); size = os.path.getsize(path) / 2 ** 20
        rows.append(dict(candidate=name, n_sim_predict=nsim, train_s=T[name], infer_day_s=t_day, day_stops=len(dday),
                         infer_test_s=t_all, test_stops=len(dte), peak_tracemalloc_MB=mem, peak_rss_increase_MB=rss, serialized_MB=size,
                         fitted_models=N_MODELS[name], libraries=LIBS[name], source='measured (2 LightGBM threads, shared 16-thread machine)'))
        log(rows[-1])
saved = {'M4 (saved package task1_B.joblib)': 'task1_B.joblib', 'A (saved package task1_A.joblib)': 'task1_A.joblib'}
for k, f in saved.items():
    rows.append(dict(candidate=k, serialized_MB=os.path.getsize(os.path.join(os.getcwd(), 'models', f)) / 2 ** 20, source='file size of saved package model'))
rows.append(dict(candidate='A', train_s=16.7 * 60, fitted_models=N_MODELS['A'], libraries=LIBS['A'],
                 source='documented, not re-measured (A 16.7 min vs B 1.3 min on a 4-thread laptop)'))
rows.append(dict(candidate='M5', train_s=38.5 * 60, fitted_models=N_MODELS['M5'], libraries=LIBS['M5'],
                 source='documented, not re-measured (train.py total for all tasks incl. 2A/2B and B fallback: 38.5 min)'))
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'efficiency.csv'), index=False)
log('done')
