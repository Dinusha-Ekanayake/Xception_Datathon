"""Inference from saved model files (used by the notebook's final cell and for deployment).

    from src import inference
    t1 = inference.predict_task1(orders_df, legs_df)          # planned routes -> pred_service_min, pred_late_prob
    t2 = inference.predict_task2a(task2a_inputs_df)           # depot/brand/iso week rows -> total & chilled m3
"""
import json
import numpy as np
import pandas as pd
import joblib

from . import config as C, data, features_a, features_b, task1_a, task1_b, task2a_demand


def load_models(models_dir=None):
    d = C.MODELS_DIR if models_dir is None else models_dir
    with open(d / 'task1_blend.json', encoding='utf-8') as fh:
        blend = json.load(fh)
    return dict(A=joblib.load(d / 'task1_A.joblib'), B=joblib.load(d / 'task1_B.joblib'), blend=blend,
                t2a=joblib.load(d / 'task2a_demand.joblib'))


def predict_task1(orders, legs, models=None, g=None, use_fallback=False):
    """orders: rows like task1_test_inputs.csv; legs: the matching route legs (complete routes, planned times only).
    Both paths return one row per order in the row order of `orders`."""
    g = g or data.load_general(); models = models or load_models()
    if use_fallback:
        mb = joblib.load(C.MODELS_DIR / 'task1_B_no_road_conditions.joblib')
        xb = features_b.build([('test', orders, legs)], g, no_road_conditions=True)
        pb = task1_b.predict(mb, xb)
        fb = xb[['delivery_id']].join(pb).rename(columns={'svc': 'pred_service_min', 'late': 'pred_late_prob'})[
            ['delivery_id', 'pred_service_min', 'pred_late_prob']].round({'pred_service_min': 2, 'pred_late_prob': 4})
        return orders[['delivery_id']].merge(fb, on='delivery_id', how='left', validate='1:1')     # rows in the order of `orders`
    xb = features_b.build([('test', orders, legs)], g)
    pb = xb[['delivery_id']].join(task1_b.predict(models['B'], xb))
    xa = features_a.build([('test', legs)], [orders], g)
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
