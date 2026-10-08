"""Inference from saved model files (used by the notebook's final cell and for deployment).

    from src import inference
    t1 = inference.predict_task1(orders_df, legs_df)          # planned routes -> pred_service_min, pred_late_prob
    t2 = inference.predict_task2a(task2a_inputs_df)           # depot/brand/iso week rows -> total & chilled m3

    python -m src.inference --check                           # rebuild the submission files from the saved models
    python -m src.inference --check --format pkl              # the same from the standard-pickle copies

Outlets and vehicles that did not occur in the training routes (for example a new outlet, or one of the 16 ambient
trucks that never ran a training route) are scored with the identity of a similar known outlet or vehicle; their own
windows, dock type and capacities are kept. A district without traffic and travel data in training stops with an error.
"""
import argparse
import json
import pickle
import sys
import warnings
import numpy as np
import pandas as pd
import joblib

from . import config as C, data, features_a, features_b, task1_a, task1_b, task2a_demand


def _load(path):
    # joblib and pickle files can run code when loaded: load only the model files of this package (trusted source)
    if path.suffix == '.pkl':
        with open(path, 'rb') as fh:
            return pickle.load(fh)
    return joblib.load(path)


def load_models(models_dir=None, fmt='joblib'):
    """fmt: 'joblib' (files written by train.py) or 'pkl' (standard-pickle copies written by src.export_pickle)."""
    d = C.MODELS_DIR if models_dir is None else models_dir
    with open(d / 'task1_blend.json', encoding='utf-8') as fh:
        blend = json.load(fh)
    return dict(A=_load(d / f'task1_A.{fmt}'), B=_load(d / f'task1_B.{fmt}'), blend=blend,
                t2a=_load(d / f'task2a_demand.{fmt}'))


# ------------------------------------------------------------------ outlets, vehicles and districts unseen in training
def _outlet_stand_ins(outlet_ids, sim, outlets):
    """Unseen outlet -> the known outlet with the median outlet effect of the route simulator among outlets of the same
    brand, dock type and district (then brand and dock type, then brand)."""
    known = list(sim.outlets)
    effect = pd.Series(sim.beta[:len(known)], index=known)
    o = outlets.set_index('outlet_id')
    out = {}
    for new in sorted(set(outlet_ids) - set(known)):
        if new not in o.index:
            raise ValueError(f'outlet {new} is not in outlets.csv')
        for keys in (['brand', 'dock_type', 'district'], ['brand', 'dock_type'], ['brand']):
            cand = [k for k in known if k in o.index and all(o.at[k, c] == o.at[new, c] for c in keys)]
            if cand:
                e = effect[cand].sort_values()
                out[new] = e.index[(len(e) - 1) // 2]
                break
        else:
            raise ValueError(f'outlet {new}: no known outlet of brand {o.at[new, "brand"]}')
    return out


def _vehicle_stand_ins(vehicle_ids, known, vehicles):
    """Unseen vehicle -> the known vehicle of the same depot, type and temperature class with the nearest volume limit
    (then the same type and temperature class at any depot)."""
    v = vehicles.set_index('vehicle_id')
    out = {}
    for new in sorted(set(vehicle_ids) - set(known)):
        if new not in v.index:
            raise ValueError(f'vehicle {new} is not in vehicles.csv')
        same = lambda k, cols: k in v.index and all(v.at[k, c] == v.at[new, c] for c in cols)
        cand = [k for k in known if same(k, ['depot', 'type', 'temp'])] or [k for k in known if same(k, ['type', 'temp'])]
        if not cand:
            raise ValueError(f'vehicle {new}: no known vehicle of type {v.at[new, "type"]} and class {v.at[new, "temp"]}')
        out[new] = min(cand, key=lambda k: (abs(v.at[k, 'volume_cap_m3'] - v.at[new, 'volume_cap_m3']), k))
    return out


def stand_ins(legs, models, g):
    """Map unseen outlet and vehicle ids to known ones; stop on a district the models have no travel data for."""
    sim = models['B']['sim']
    new_d = sorted(set(legs.district) - set(sim.st.DI))
    if new_d:
        raise ValueError(f'district(s) {new_d} have no traffic or travel data in the trained models; add them to the '
                         'reference tables and retrain (train.py) before scoring')
    m = {**_outlet_stand_ins(legs.to_outlet, sim, g['outlets']),
         **_vehicle_stand_ins(legs.vehicle_id, models['B']['cats']['vehicle_id'], g['vehicles'])}
    for new, old in m.items():
        warnings.warn(f'{new} does not occur in the training routes; it is scored with the identity of {old}', stacklevel=3)
    return m


def _use_stand_ins(x, m):
    if m:
        for c in ['outlet_id', 'vehicle_id']:
            x[c] = x[c].replace(m)
    return x


# ------------------------------------------------------------------ predictions
def predict_task1(orders, legs, models=None, g=None, use_fallback=False, fallback_model=None):
    """orders: rows like task1_test_inputs.csv; legs: the matching route legs (complete routes, planned times only).
    Both paths return one row per order in the row order of `orders`."""
    g = g or data.load_general(); models = models or load_models()
    m_ids = stand_ins(legs, models, g)
    if use_fallback:
        mb = fallback_model if fallback_model is not None else joblib.load(C.MODELS_DIR / 'task1_B_no_road_conditions.joblib')
        xb = _use_stand_ins(features_b.build([('test', orders, legs)], g, no_road_conditions=True), m_ids)
        pb = task1_b.predict(mb, xb)
        fb = xb[['delivery_id']].join(pb).rename(columns={'svc': 'pred_service_min', 'late': 'pred_late_prob'})[
            ['delivery_id', 'pred_service_min', 'pred_late_prob']].round({'pred_service_min': 2, 'pred_late_prob': 4})
        return orders[['delivery_id']].merge(fb, on='delivery_id', how='left', validate='1:1')     # rows in the order of `orders`
    xb = _use_stand_ins(features_b.build([('test', orders, legs)], g), m_ids)
    pb = xb[['delivery_id']].join(task1_b.predict(models['B'], xb))
    xa = _use_stand_ins(features_a.build([('test', legs)], [orders], g), m_ids)
    xa = features_a.set_categories(xa, models['A']['cats'])
    pa = task1_a.predict(models['A'], xa, g['traffic_speed'])
    m = orders[['delivery_id']].merge(pa[['delivery_id', 'svc', 'late']], on='delivery_id').merge(
        pb[['delivery_id', 'svc', 'late']], on='delivery_id', suffixes=('_A', '_B'))
    wl, ws = models['blend']['w_A_late'], models['blend']['w_A_svc']
    a_s, a_l, b_s, b_l = m.svc_A.round(2), m.late_A.round(4), m.svc_B.round(2), m.late_B.round(4)
    m['pred_service_min'] = (ws * a_s + (1 - ws) * b_s).round(2)
    m['pred_late_prob'] = np.clip(wl * a_l + (1 - wl) * b_l, 5e-4, 1 - 5e-4).round(4)
    return m[['delivery_id', 'pred_service_min', 'pred_late_prob', 'svc_A', 'svc_B', 'late_A', 'late_B']]


def predict_task2a(rows, models=None, g=None):
    """rows: depot, brand, iso_year, iso_week (like task2a_test_inputs.csv). Uses calendar.csv and outlets.csv for the
    order schedule of the requested weeks."""
    g = g or data.load_general(); models = models or load_models()
    return task2a_demand.predict_rows(models['t2a'], rows, g['calendar'], g['outlets'])


# ------------------------------------------------------------------ check against the submitted files
def _compare(name, sub, pred, key, cols):
    s = sub.merge(pred[[key] + cols], on=key, how='left', suffixes=('_sub', ''), validate='1:1')
    diff = max(float((s[c] - s[c + '_sub']).abs().max()) for c in cols)
    same = len(pred) == len(sub) and s[cols].notna().all().all() and diff == 0
    print(f'{name}: {len(sub):,} rows, largest difference {diff:.4f}: {"identical" if same else "DIFFERENT"}')
    return same


def check(models=None, fallback_model=None, g=None):
    """Rebuild submission_task1.csv, submission_task2a.csv and the fallback file from the saved models and compare them
    with the files in submissions/. All test orders are scored in one batch, as in train.py."""
    g = g or data.load_general(); models = models or load_models(); t = data.load_task1()
    cols1 = ['pred_service_min', 'pred_late_prob']
    ok = _compare('submission_task1.csv', pd.read_csv(C.SUB_DIR / 'submission_task1.csv'),
                  predict_task1(t['dte'], t['lte'], models, g), 'delivery_id', cols1)
    ok &= _compare('fallback_task1_no_road_conditions.csv', pd.read_csv(C.SUB_DIR / 'fallback_task1_no_road_conditions.csv'),
                   predict_task1(t['dte'], t['lte'], models, g, use_fallback=True, fallback_model=fallback_model), 'delivery_id', cols1)
    rows = pd.read_csv(C.TEST / 'task2a_test_inputs.csv')
    ok &= _compare('submission_task2a.csv', pd.read_csv(C.SUB_DIR / 'submission_task2a.csv'), predict_task2a(rows, models, g),
                   'row_id', ['pred_total_volume_m3', 'pred_chilled_volume_m3'])
    print('saved models reproduce the submitted files:', 'yes' if ok else 'NO')
    return ok


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Inference from the saved model files.')
    ap.add_argument('--check', action='store_true', help='rebuild the submission files from the saved models and compare')
    ap.add_argument('--format', choices=['joblib', 'pkl'], default='joblib', help='model files to load (default: joblib)')
    a = ap.parse_args()
    if not a.check:
        ap.print_help(); sys.exit(0)
    fb = _load(C.MODELS_DIR / f'task1_B_no_road_conditions.{a.format}')
    sys.exit(0 if check(load_models(fmt=a.format), fb) else 1)
