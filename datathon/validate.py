"""Time-based validation for Task 1 (two folds) and rolling-origin backtest for Task 2A.
    python validate.py --task 1      # heavy: fits A and B pipelines per fold (+ no-road_conditions fallback)
    python validate.py --task 2a     # 17 origins x 10 weeks
Writes models/validation_task1.csv, models/validation_task1_rows.csv, models/validation_task2a.csv.
"""
import argparse
import time
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score

from src import config as C, data, features_a, features_b, task1_a, task1_b, task2a

FOLDS = {'F_same_season_2025': ('2025-02-17', '2025-03-29'), 'F_last6w_2026': ('2026-01-01', '2026-02-14')}


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def metrics(y_svc, p_svc, y_late, p_late):
    p = np.clip(p_late, 1e-4, 1 - 1e-4)
    return dict(svc_MAE=np.abs(p_svc - y_svc).mean(), svc_RMSE=np.sqrt(((p_svc - y_svc) ** 2).mean()),
                late_logloss=log_loss(y_late, p), late_brier=brier_score_loss(y_late, p), late_AUC=roc_auc_score(y_late, p))


def validate_task1(n_sim=300):
    g = data.load_general(); t = data.load_task1(); fests = features_b.festivals(g['calendar'])
    XB = features_b.build([('train', t['dtr'], t['ltr']), ('test', t['dte'], t['lte'])], g)
    XBn = features_b.build([('train', t['dtr'], t['ltr']), ('test', t['dte'], t['lte'])], g, no_road_conditions=True)
    cats = task1_b.categories(XB); outlets = sorted(XB.outlet_id.unique())
    DA = features_a.build([('train', t['ltr']), ('test', t['lte'])], [t['dtr'], t['dte']], g)
    DA = features_a.set_categories(DA, features_a.categories(DA))
    rows, per_row = [], []
    for name, (a, b) in FOLDS.items():
        log('fold', name)
        tr = XB[(XB.part == 'train') & (XB.date < a)]; va = XB[(XB.part == 'train') & (XB.date >= a) & (XB.date <= b)]
        ys, yl = va.svc.values, va.late.values
        R = {}
        R['baseline: service allowance / base rate'] = (va.service_allowance_min.values, np.full(len(va), tr.late.mean()))
        om = tr.groupby('outlet_id').svc.median(); orate = (tr.groupby('outlet_id').late.sum() + tr.late.mean() * 20) / (tr.groupby('outlet_id').size() + 20)
        R['baseline: outlet median / outlet rate'] = (va.outlet_id.map(om).values, va.outlet_id.map(orate).fillna(tr.late.mean()).values)
        mb = task1_b.fit(tr, cats, outlets, g, fests); pb = task1_b.predict(mb, va, n_sim=n_sim)
        R['B simulator only'] = (pb.svc_sim.values, pb.p_sim.values)
        R['B final'] = (pb.svc.values, pb.late.values)
        log('  B done')
        trn = XBn[(XBn.part == 'train') & (XBn.date < a)]; van = XBn[(XBn.part == 'train') & (XBn.date >= a) & (XBn.date <= b)]
        mbn = task1_b.fit(trn, cats, outlets, g, fests); pbn = task1_b.predict(mbn, van, n_sim=n_sim)
        R['B fallback (no road_conditions)'] = (pbn.svc.values, pbn.late.values)
        log('  B no-RC done')
        dtr = DA[(DA.split == 'train') & (DA.date < a)].copy(); dva = DA[(DA.split == 'train') & (DA.date >= a) & (DA.date <= b)].copy()
        ma = task1_a.fit(dtr, g['traffic_speed'], log=log); pa = task1_a.predict(ma, dva, g['traffic_speed'])
        pa = va[['delivery_id']].merge(pa, on='delivery_id', how='left')
        R['A simulator P(late) only (svc = A final)'] = (pa.svc.values, pa.p_sim.values)
        R['A final'] = (pa.svc.values, pa.late.values)
        R['FINAL blend (late 0.4A+0.6B, svc 0.3A+0.7B)'] = (C.W_A_SVC * pa.svc.values + (1 - C.W_A_SVC) * pb.svc.values,
                                                           np.clip(C.W_A_LATE * pa.late.values + (1 - C.W_A_LATE) * pb.late.values, 5e-4, 1 - 5e-4))
        for k, (ps, pl) in R.items():
            rows.append(dict(fold=name, model=k, n=len(va), **metrics(ys, ps, yl, pl)))
        per_row.append(pd.DataFrame({'fold': name, 'delivery_id': va.delivery_id.values, 'y_svc': ys, 'y_late': yl,
                                     'final_svc': R['FINAL blend (late 0.4A+0.6B, svc 0.3A+0.7B)'][0],
                                     'final_late': R['FINAL blend (late 0.4A+0.6B, svc 0.3A+0.7B)'][1],
                                     'A_late': pa.late.values, 'B_late': pb.late.values, 'A_svc': pa.svc.values, 'B_svc': pb.svc.values}))
        pd.DataFrame(rows).to_csv(C.MODELS_DIR / 'validation_task1.csv', index=False)
    pd.concat(per_row).to_csv(C.MODELS_DIR / 'validation_task1_rows.csv', index=False)
    return pd.DataFrame(rows)


def backtest_origins(wk, W):
    last = int(W.widx.max()); mirror = int(wk[(wk.iso_year == 2025) & (wk.iso_week == 14)].widx.iloc[0])
    a = set([mirror] + list(range(last - 9, last - 60, -5)))
    b = set(int(wk[wk.start == s].widx.iloc[0]) for s in ['2024-09-30', '2024-12-02', '2025-02-03', '2025-03-31', '2025-06-02',
                                                          '2025-08-04', '2025-10-06', '2025-12-01', '2026-01-19'])
    return sorted(a | b), mirror


def validate_task2a():
    g = data.load_general(); t = data.load_task1()
    o = task2a.orders_history(t['dtr'], t['dte']); c, wk, fests = task2a.calendar_features(g['calendar'])
    daily = task2a.daily_panel(o, c); W = task2a.weekly_actuals(o, c)
    origins, mirror = backtest_origins(wk, W)
    r = task2a.backtest(daily, W, c, fests, origins)
    # naive baselines: seasonal naive (same ISO week last year) and recent-8-week mean x operating days
    Wi = W.set_index(['widx', 'depot', 'brand'])
    op = c.groupby('widx').is_operating.sum()
    r['snaive'] = [Wi.v.get((w - 52, d, b), np.nan) for w, d, b in r[['widx', 'depot', 'brand']].values]
    rec = []
    for org in origins:
        h = W[(W.widx < org) & (W.widx >= org - 8)].copy(); h['per_op'] = h.v / h.widx.map(op)
        rec.append(h.groupby(['depot', 'brand']).per_op.mean().rename('per_op').reset_index().assign(origin=org))
    r = r.merge(pd.concat(rec), on=['origin', 'depot', 'brand'], how='left'); r['recent8'] = r.per_op * r.widx.map(op)
    r['mirror'] = r.origin == mirror
    r.to_csv(C.MODELS_DIR / 'validation_task2a.csv', index=False)
    return r


def summarise_2a(r):
    W_ = lambda g, p, a: (g[p] - g[a]).abs().sum() / g[a].sum()
    out = {}
    for lab, g in [('all origins', r), ('mirror origin 2025-03-31', r[r.mirror])]:
        f = g[g.brand == 'Fresh']
        out[lab] = {'FINAL total (A-fest)': W_(g, 'total', 'v'), 'B GLM total': W_(g, 'b_total', 'v'),
                    'seasonal naive total': W_(g.dropna(subset=['snaive']), 'snaive', 'v'), 'recent-8w x op-days total': W_(g, 'recent8', 'v'),
                    'FINAL chilled (A-fest x B share)': W_(f, 'chilled', 'ch'), 'B GLM chilled': W_(f, 'b_chilled', 'ch')}
    return pd.DataFrame(out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--task', default='all'); a = ap.parse_args()
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if a.task in ('2a', 'all'):
        r = validate_task2a(); print(summarise_2a(r).round(4))
    if a.task in ('1', 'all'):
        print(validate_task1().round(4).to_string(index=False))
