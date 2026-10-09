"""Fit M0a..M4 on every fold/origin and save per-row predictions.
usage: py -3.13 run_folds.py <fold_name> [<fold_name> ...]   (cwd = package folder)"""
import os, sys, time
os.environ.setdefault('OMP_NUM_THREADS', '2'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '2'); os.environ.setdefault('MKL_NUM_THREADS', '2')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.getcwd())
import numpy as np
import pandas as pd
from src import data, features_b
import candidates as K

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'out')
N_SIM = 300
FOLDS = {'F_same_season_2025': ('2025-02-17', '2025-03-29'), 'F_last6w_2026': ('2026-01-01', '2026-02-14')}
ORIGINS = ['2024-10-01', '2025-01-01', '2025-04-07', '2025-06-02', '2025-08-04', '2025-10-06', '2025-12-01']
for o in ORIGINS:
    FOLDS['O_' + o] = (o, (pd.Timestamp(o) + pd.Timedelta(days=27)).strftime('%Y-%m-%d'))   # next 4 weeks


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def run(name, XB, g, cats, outlets, fests):
    a, b = FOLDS[name]
    tr = XB[(XB.part == 'train') & (XB.date < a)]; va = XB[(XB.part == 'train') & (XB.date >= a) & (XB.date <= b)]
    log(name, 'train', len(tr), 'test', len(va))
    P = pd.DataFrame({'fold': name, 'delivery_id': va.delivery_id.values, 'route_id': va.route_id.values, 'date': va.date.values,
                      'brand': va.brand.values, 'y_svc': va.svc.values, 'y_late': va.late.values})
    P['M0a_svc'], P['M0a_late'] = K.pred_m0a(K.fit_m0a(tr), va)
    P['M0b_svc'], P['M0b_late'] = K.pred_m0b(K.fit_m0b(tr), va)
    m1 = K.fit_m1(tr, outlets, g, fests)
    P['M1_svc'], P['M1med_svc'], P['M1_late'] = K.pred_m1(m1, va)
    t0 = time.time(); mb = K.fit_b(tr, cats, outlets, g, fests); log(name, 'B fit', round(time.time() - t0))
    s = K.run_sim(mb, va, N_SIM)
    P['M2_svc'], P['M2med_svc'], P['M2_late'] = K.pred_m2(s)
    P['M4_svc'], P['M4_late'] = K.pred_m4(mb, va, s)
    m3 = K.fit_m3(tr, cats, late_direct=mb['late_direct'])   # identical direct classifier (same data/params/seed)
    P['M3_svc'], P['M3_late'] = K.pred_m3(m3, va)
    P.to_csv(os.path.join(OUT, f'rows_{name}.csv'), index=False)
    log(name, 'done')


if __name__ == '__main__':
    g = data.load_general(); t = data.load_task1(); fests = features_b.festivals(g['calendar'])
    XB = features_b.build([('train', t['dtr'], t['ltr']), ('test', t['dte'], t['lte'])], g)
    cats = K.task1_b.categories(XB); outlets = sorted(XB.outlet_id.unique())
    for n in sys.argv[1:]:
        run(n, XB, g, cats, outlets, fests)
