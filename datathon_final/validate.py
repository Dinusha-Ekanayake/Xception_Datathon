"""Time-based validation for Task 1 (two folds) and rolling-origin backtest for Task 2A.
    python validate.py --task 1      # heavy: fits A and B pipelines per fold (+ no-road_conditions fallback)
    python validate.py --task 2a     # 25 origins x 10 weeks; final model and benchmark scored with the same formulas
Writes models/validation_task1.csv, models/validation_task1_rows.csv, models/validation_task2a.csv,
models/validation_task2a_summary.csv and models/validation_task2a_by_origin.csv.
"""
import argparse
import time
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score

from src import config as C, data, features_a, features_b, task1_a, task1_b, task2a_benchmark, task2a_demand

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


# ---------------------------------------------------------------------------------------------------------- Task 2A
# Rolling origins: every second Monday of 2025 from 01-06 to 12-08 (25 origins). Each origin is fitted on orders dated
# strictly before it and scored on the next 10 ISO weeks (60 depot x brand x week rows). The mirror origin 2025-03-31
# covers ISO weeks 14-23 of 2025, the same weeks of the year as the 2026 test horizon.
ORIGINS_2A = [d.strftime('%Y-%m-%d') for d in pd.date_range('2025-01-06', '2025-12-08', freq='14D')]
MIRROR_2A = '2025-03-31'
HORIZON_2A = 10
MODELS_2A = {'final': 'FINAL bottom-up demand model', 'bench': 'benchmark (earlier schedule x volume-per-order regression, GLM chilled share)'}
KEYS_2A = ['depot', 'brand', 'iso_year', 'iso_week']
ROWS_PER_ORIGIN_2A = 60


def wape(actual, pred):
    """Pooled weighted absolute percentage error: sum |pred - actual| / sum actual."""
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    return float(np.abs(pred - actual).sum() / actual.sum())


def validate_task2a():
    g = data.load_general(); t = data.load_task1(); cal = g['calendar']
    assert MIRROR_2A in ORIGINS_2A
    # actuals: every order with a known volume, by calendar ISO week of order_date
    hist = task2a_demand.build_history(t['dtr'], t['dte'], g['outlets'])
    act = task2a_demand.weekly_actuals(hist, cal)
    # final model
    f = task2a_demand.backtest(hist, cal, g['outlets'], ORIGINS_2A, HORIZON_2A).rename(
        columns={'total': 'final_total', 'chilled': 'final_chilled'})
    # benchmark, fitted on the same cut-offs (week index of each origin Monday)
    o = task2a_benchmark.orders_history(t['dtr'], t['dte']); c, wk, fests = task2a_benchmark.calendar_features(cal)
    daily = task2a_benchmark.daily_panel(o, c); W = task2a_benchmark.weekly_actuals(o, c)
    widx = {s: int(wk[wk.start == s].widx.iloc[0]) for s in ORIGINS_2A}
    b = task2a_benchmark.backtest(daily, W, c, fests, [widx[s] for s in ORIGINS_2A], H=HORIZON_2A)
    b['origin'] = b.origin.map({v: k for k, v in widx.items()})
    b = b.rename(columns={'total': 'bench_total', 'chilled': 'bench_chilled'})[['origin'] + KEYS_2A + ['widx', 'bench_total', 'bench_chilled']]
    r = b.merge(f, on=['origin'] + KEYS_2A, how='left').merge(act[KEYS_2A + ['v', 'ch']], on=KEYS_2A, how='left')
    r = r.fillna({'final_total': 0.0, 'final_chilled': 0.0, 'v': 0.0, 'ch': 0.0})       # no order in a cell = 0 m3
    assert len(r) == len(ORIGINS_2A) * ROWS_PER_ORIGIN_2A and r[['final_total', 'bench_total']].notna().all().all()
    # every scored week ends before the test period, so the never-run orders recovered for Feb-Mar 2026 (volume
    # unknown) cannot enter any backtest fit or any actual
    last_scored_day = pd.to_datetime(r.origin).max() + pd.Timedelta(days=7 * HORIZON_2A - 1)
    assert last_scored_day < pd.Timestamp(t['dte'].order_date.min())
    # naive baselines: seasonal naive (52 weeks earlier) and recent-8-week mean per operating day x operating days
    Wi = W.set_index(['widx', 'depot', 'brand'])
    op = c.groupby('widx').is_operating.sum()
    r['snaive'] = [Wi.v.get((w - 52, d, br), np.nan) for w, d, br in r[['widx', 'depot', 'brand']].values]
    rec = []
    for s in ORIGINS_2A:
        h = W[(W.widx < widx[s]) & (W.widx >= widx[s] - 8)].copy(); h['per_op'] = h.v / h.widx.map(op)
        rec.append(h.groupby(['depot', 'brand']).per_op.mean().rename('per_op').reset_index().assign(origin=s))
    r = r.merge(pd.concat(rec), on=['origin', 'depot', 'brand'], how='left'); r['recent8'] = r.per_op * r.widx.map(op)
    r['mirror'] = r.origin == MIRROR_2A
    r = r.drop(columns=['per_op']).sort_values(['origin', 'widx', 'depot', 'brand']).reset_index(drop=True)
    r.to_csv(C.MODELS_DIR / 'validation_task2a.csv', index=False)
    summarise_2a(r).to_csv(C.MODELS_DIR / 'validation_task2a_summary.csv')
    by_origin_2a(r).to_csv(C.MODELS_DIR / 'validation_task2a_by_origin.csv', index=False)
    return r


def _scores_2a(g, k):
    """Metrics for model k on a block of backtest rows; each is one pooled WAPE over the rows named."""
    fr = g[g.brand == 'Fresh']
    out = {'total, all rows': wape(g.v, g[k + '_total']), 'Fresh chilled': wape(fr.ch, fr[k + '_chilled'])}
    for br in ['Fresh', 'Style', 'Tech']:
        out[f'total, {br} only'] = wape(g[g.brand == br].v, g[g.brand == br][k + '_total'])
    return out


def by_origin_2a(r):
    """One row per origin: pooled WAPE over that origin's 60 rows (total) and its 20 Fresh rows (chilled)."""
    rows = []
    for org, g in r.groupby('origin'):
        fr = g[g.brand == 'Fresh']
        rows.append(dict(origin=org, final_total=wape(g.v, g.final_total), bench_total=wape(g.v, g.bench_total),
                         final_chilled=wape(fr.ch, fr.final_chilled), bench_chilled=wape(fr.ch, fr.bench_chilled),
                         recent8_total=wape(g.v, g.recent8), mirror=bool(g.mirror.iloc[0])))
    return pd.DataFrame(rows)


def summarise_2a(r):
    """The same formulas for both models. 'pooled' = one WAPE over the rows of all origins; 'mean over origins' = the
    average of the per-origin WAPEs; 'mirror' = the single origin 2025-03-31. Values are fractions (0.03 = 3%)."""
    po = by_origin_2a(r); n = len(po); out = {}
    for k, lab in MODELS_2A.items():
        col = {f'pooled over {n} origins | {name}': val for name, val in _scores_2a(r, k).items()}
        col[f'mean over {n} origins | total, all rows'] = po[k + '_total'].mean()
        col[f'mean over {n} origins | Fresh chilled'] = po[k + '_chilled'].mean()
        col.update({f'mirror origin {MIRROR_2A} | {name}': val for name, val in _scores_2a(r[r.mirror], k).items()})
        out[lab] = col
    s = pd.DataFrame(out)
    fin, ben = MODELS_2A['final'], MODELS_2A['bench']
    s.loc[f'origins won, of {n} | total, all rows'] = {fin: (po.final_total < po.bench_total).sum(), ben: (po.bench_total < po.final_total).sum()}
    s.loc[f'origins won, of {n} | Fresh chilled'] = {fin: (po.final_chilled < po.bench_chilled).sum(), ben: (po.bench_chilled < po.final_chilled).sum()}
    sn = r.dropna(subset=['snaive']); n8, nly = 'naive: recent 8 weeks x operating days', 'naive: same week last year'
    s[n8] = np.nan; s[nly] = np.nan
    s.loc[f'pooled over {n} origins | total, all rows', n8] = wape(r.v, r.recent8)
    s.loc[f'pooled over {n} origins | total, all rows', nly] = wape(sn.v, sn.snaive)
    s.loc[f'mirror origin {MIRROR_2A} | total, all rows', n8] = wape(r[r.mirror].v, r[r.mirror].recent8)
    s.index.name = 'metric'
    return s


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--task', default='all'); a = ap.parse_args()
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if a.task in ('2a', 'all'):
        r = validate_task2a(); print(summarise_2a(r).round(4).to_string()); print(by_origin_2a(r).round(4).to_string(index=False))
    if a.task in ('1', 'all'):
        print(validate_task1().round(4).to_string(index=False))
