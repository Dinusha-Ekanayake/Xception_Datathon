"""End-to-end training + inference for all Datathon tasks.

    DATA_DIR=/path/to/data python train.py            # everything
    python train.py --tasks 2a 2b                     # subset
Writes models/*.joblib and submissions/submission_task{1,2a,2b}.csv (+ Task 1 no-road_conditions fallback predictions).
"""
import argparse
import json
import sys
import time
import numpy as np
import pandas as pd
import joblib

from src import config as C
from src import data, features_a, features_b, task1_a, task1_b, task2a, task2b, check_allocation


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# ---------------------------------------------------------------------------------------------------------- Task 1
def task1_b_side(g, t, no_rc=False):
    X = features_b.build([('train', t['dtr'], t['ltr']), ('test', t['dte'], t['lte'])], g, no_road_conditions=no_rc)
    cats = task1_b.categories(X); outlets = sorted(X.outlet_id.unique()); fests = features_b.festivals(g['calendar'])
    T, TE = X[X.part == 'train'], X[X.part == 'test']
    m = task1_b.fit(T, cats, outlets, g, fests)
    p = task1_b.predict(m, TE)
    out = TE[['delivery_id']].join(p)
    return m, out


def task1_a_side(g, t):
    df = features_a.build([('train', t['ltr']), ('test', t['lte'])], [t['dtr'], t['dte']], g)
    cats = features_a.categories(df); df = features_a.set_categories(df, cats)
    trn, tst = df[df.split == 'train'].copy(), df[df.split == 'test'].copy()
    m = task1_a.fit(trn, g['traffic_speed'], log=log)
    m['cats'] = cats
    return m, task1_a.predict(m, tst, g['traffic_speed'])


def run_task1(g):
    t = data.load_task1()
    tmpl = pd.read_csv(C.TEMPLATES / 'submission_task1.csv')[['delivery_id']]
    log('Task 1 / B side (simulator + LightGBM hybrids)')
    mb, pb = task1_b_side(g, t)
    b = tmpl.merge(pb, on='delivery_id', how='left')
    b_svc, b_late = b.svc.round(2), b.late.round(4)
    log('Task 1 / A side (stage-1 + simulator + LGBM/XGB/CatBoost)')
    ma, pa = task1_a_side(g, t)
    a = tmpl.merge(pa, on='delivery_id', how='left')
    a_svc, a_late = a.svc.round(2), a.late.round(4)
    sub = tmpl.copy()
    sub['pred_service_min'] = (C.W_A_SVC * a_svc + (1 - C.W_A_SVC) * b_svc).round(2)
    sub['pred_late_prob'] = np.clip(C.W_A_LATE * a_late + (1 - C.W_A_LATE) * b_late, 5e-4, 1 - 5e-4).round(4)
    assert sub.notna().all().all() and len(sub) == len(tmpl)
    sub.to_csv(C.SUB_DIR / 'submission_task1.csv', index=False)
    pd.DataFrame({'delivery_id': tmpl.delivery_id, 'A_svc': a_svc, 'A_late': a_late, 'B_svc': b_svc, 'B_late': b_late}).to_csv(
        C.SUB_DIR / 'task1_components.csv', index=False)
    joblib.dump(mb, C.MODELS_DIR / 'task1_B.joblib'); joblib.dump(ma, C.MODELS_DIR / 'task1_A.joblib')
    log('Task 1 fallback: B pipeline without road_conditions')
    mf, pf = task1_b_side(g, t, no_rc=True)
    f = tmpl.merge(pf, on='delivery_id', how='left')
    pd.DataFrame({'delivery_id': f.delivery_id, 'pred_service_min': f.svc.round(2), 'pred_late_prob': f.late.round(4)}).to_csv(
        C.SUB_DIR / 'fallback_task1_no_road_conditions.csv', index=False)
    joblib.dump(mf, C.MODELS_DIR / 'task1_B_no_road_conditions.joblib')
    json.dump(dict(w_A_late=C.W_A_LATE, w_A_svc=C.W_A_SVC, clip=[5e-4, 1 - 5e-4]), open(C.MODELS_DIR / 'task1_blend.json', 'w'))
    log('Task 1 written')


# ---------------------------------------------------------------------------------------------------------- Task 2A
def prepare_2a(g):
    t = data.load_task1()
    o = task2a.orders_history(t['dtr'], t['dte'])
    c, wk, fests = task2a.calendar_features(g['calendar'])
    daily = task2a.daily_panel(o, c)
    W = task2a.weekly_actuals(o, c)
    return o, c, wk, fests, daily, W


def run_task2a(g):
    log('Task 2A: A-fest total + B GLM chilled share')
    o, c, wk, fests, daily, W = prepare_2a(g)
    t2 = pd.read_csv(C.TEST / 'task2a_test_inputs.csv').merge(wk[['iso_year', 'iso_week', 'widx']], on=['iso_year', 'iso_week'])
    origin = int(W.widx.max()) + 1
    assert t2.widx.min() == origin, 'forecast must start the week after the last history week'
    m = task2a.fit(daily, fests, origin)
    f = task2a.forecast(m, c, sorted(t2.widx.unique()))
    x = t2.merge(f, on=['widx', 'depot', 'brand', 'iso_year', 'iso_week'], how='left')
    x['pred_total_volume_m3'] = x.total.round(2)
    x['pred_chilled_volume_m3'] = np.where(x.brand == 'Fresh', x.chilled, 0.0).round(2)
    tmpl = pd.read_csv(C.TEMPLATES / 'submission_task2a.csv')[['row_id']]
    sub = tmpl.merge(x[['row_id', 'pred_total_volume_m3', 'pred_chilled_volume_m3']], on='row_id', how='left')
    assert sub.notna().all().all() and (sub.pred_chilled_volume_m3 <= sub.pred_total_volume_m3).all()
    sub.to_csv(C.SUB_DIR / 'submission_task2a.csv', index=False)
    m['origin_widx'] = origin
    joblib.dump(m, C.MODELS_DIR / 'task2a.joblib')
    log('Task 2A written')


# ---------------------------------------------------------------------------------------------------------- Task 2B
def run_task2b(g):
    log('Task 2B: lexicographic CP-SAT (deterministic)')
    inp = task2b.load_inputs(C)
    sol, info = task2b.solve(inp, C, log=log)
    sub = task2b.to_template(sol, C)
    sub.to_csv(C.SUB_DIR / 'submission_task2b.csv', index=False)
    err, T = check_allocation.check(str(C.SUB_DIR / 'submission_task2b.csv'), C)
    assert not err, err
    T.to_csv(C.MODELS_DIR / 'task2b_trips.csv', index=False)
    json.dump({'stages': {k: {s: list(v) for s, v in d.items()} for k, d in info['vals'].items()},
               'forbidden_slots': info['forbidden'], 'served': int((sub.decision == 'served').sum()),
               'trips': len(T), 'vehicles': int(T.vehicle_id.nunique())}, open(C.MODELS_DIR / 'task2b_solution_info.json', 'w'), indent=1)
    log(f'Task 2B written: {int((sub.decision == "served").sum())} served, {len(T)} trips, {T.vehicle_id.nunique()} vehicles, checker OK')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--tasks', nargs='*', default=['1', '2a', '2b'])
    a = ap.parse_args()
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True); C.SUB_DIR.mkdir(parents=True, exist_ok=True)
    g = data.load_general(); t0 = time.time()
    if '2a' in a.tasks: run_task2a(g)
    if '2b' in a.tasks: run_task2b(g)
    if '1' in a.tasks: run_task1(g)
    log(f'done in {(time.time() - t0) / 60:.1f} min')
