"""Task 1: Monte-Carlo route simulator + ML correction. Pre-publish checks, final training, and deliverables.

    py -3.13 publish_checks.py --data-dir D:/datathon_xpection/Xception_Datathon/data

Checks (all written to checks/):
  1. overfitting       train-vs-unseen gap of the final model and of each component; stability over 7 rolling origins;
                       generalisation to outlets never seen in training
  2. baselines         final model vs planner allowance / base rate, outlet history, LightGBM without the simulator,
                       simulator alone -- on the held-out test period, with route-clustered paired tests
  3. test score        held-out test period 2026-01-01 .. 2026-02-14 (latest labelled data, next to the competition test
                       window; the competition test file has no labels), trained only on data before it
  4. inference time    load time, single-route latency, one day, the full 5,014-stop competition test set, training time
Deliverables: task1_mc_ml_model.joblib (+ .pkl copy), submission_task1.csv (template order).
"""
import argparse, json, shutil, sys, time
from pathlib import Path

import joblib, lightgbm as lgb, numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from final_model import data_io, features                                    # noqa: E402
from final_model.pipeline_b import Task1PipelineB, CAT, NUM, LGB_PARAMS, VERSION   # noqa: E402

TEST = ('2026-01-01', '2026-02-14')
ORIGINS = ['2024-10-01', '2025-01-01', '2025-04-07', '2025-06-02', '2025-08-04', '2025-10-06', '2025-12-01']
MARGIN = dict(late=0.003, svc=0.10)
OUT = HERE / 'checks'; OUT.mkdir(exist_ok=True)
LOG = []


def log(s=''):
    print(s, flush=True); LOG.append(str(s))


def ll(y, p):
    p = np.clip(p, 1e-4, 1 - 1e-4); return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def metrics(ys, ps, yl, pl):
    return dict(svc_MAE=np.abs(ys - ps).mean(), svc_RMSE=np.sqrt(((ys - ps) ** 2).mean()), svc_bias=(ys - ps).mean(),
                late_logloss=ll(yl, pl).mean(), late_brier=((yl - pl) ** 2).mean(), late_AUC=roc_auc_score(yl, pl),
                mean_pred=np.mean(pl), late_rate=np.mean(yl))


def paired(diff, groups, margin, B=4000):
    g = pd.Series(diff).groupby(groups).agg(['sum', 'count']); s, n = g['sum'].values, g['count'].values; G = len(n)
    est = s.sum() / n.sum(); u = s - est * n; se = np.sqrt(G / (G - 1) * (u ** 2).sum()) / n.sum()
    idx = np.random.default_rng(0).integers(0, G, (B, G)); boot = s[idx].sum(1) / n[idx].sum(1)
    return dict(diff=est, ci_lo=np.quantile(boot, .025), ci_hi=np.quantile(boot, .975),
                p=2 * stats.t.sf(abs(est / se), G - 1),
                p_tost=max(stats.t.sf((est + margin) / se, G - 1), stats.t.cdf((est - margin) / se, G - 1)), routes=G)


def sim_only(p, n):
    k = np.rint(p.p_sim.values * n); return p.svc_sim_mean.values, (k + 0.5) / (n + 1)


def plain_gbm(tr):
    """LightGBM on the same planned features, no simulator (the strongest pure-ML baseline)."""
    cats = {c: sorted(tr[c].dropna().unique()) for c in CAT}
    def Z(d):
        z = d[CAT + NUM].copy()
        for c in CAT: z[c] = pd.Categorical(z[c], categories=cats[c])
        return z
    p = dict(LGB_PARAMS, num_threads=4); zt = Z(tr)
    m = [lgb.train(dict(p, objective=o), lgb.Dataset(zt, tr[y].values), r)
         for o, y, r in [('regression_l1', 'svc', 600), ('regression', 'svc', 600), ('binary', 'late', 500)]]
    return lambda d: (0.5 * (m[0].predict(Z(d)) + m[1].predict(Z(d))), m[2].predict(Z(d)))


def main(data_dir):
    g = data_io.load_general(data_dir); t = data_io.load_task1(data_dir)
    X = features.build([('train', t['dtr'], t['ltr'])], g)
    XN = features.build([('train', t['dtr'], t['ltr'])], g, no_road_conditions=True)
    X = X[X.svc.notna() & (X.svc > 0)]; XN = XN[XN.delivery_id.isin(X.delivery_id)]
    log(f'# Task 1 MC simulator + ML correction v{VERSION} | {len(X)} labelled legs {X.date.min()}..{X.date.max()}')

    # ======================================================== 3 + 2. held-out TEST period: final model vs baselines
    a, b = TEST
    tr, te = X[X.date < a], X[(X.date >= a) & (X.date <= b)]
    m = Task1PipelineB().fit(tr, XN[XN.date < a], g, with_fallback=False)
    p = m.predict_frame(te.assign(disr_imputed=0))
    ss, sl = sim_only(p, m.n_sim)
    gbm = plain_gbm(tr); gs, gl = gbm(te)
    base = tr.late.mean()
    o_rate = tr.groupby('outlet_id').late.agg(['sum', 'count']); o_rate = (o_rate['sum'] + 20 * base) / (o_rate['count'] + 20)
    o_med = tr.groupby('outlet_id').svc.median()
    C = {'B0 planner allowance / base rate': (te.service_allowance_min.values, np.full(len(te), base)),
         'B1 outlet median / outlet late rate': (te.outlet_id.map(o_med).fillna(tr.svc.median()).values,
                                                 te.outlet_id.map(o_rate).fillna(base).values),
         'B2 LightGBM without simulator': (gs, gl),
         'B3 Monte-Carlo simulator alone': (ss, sl),
         'FINAL simulator + ML correction': (p.pred_service_min.values, p.pred_late_prob.values)}
    T = pd.DataFrame([dict(model=k, n=len(te), **metrics(te.svc.values, v[0], te.late.values, v[1])) for k, v in C.items()])
    T.to_csv(OUT / 'test_score_and_baselines.csv', index=False)
    tests = []
    fs, fl = C['FINAL simulator + ML correction']
    for k, (bs, bl) in C.items():
        if k.startswith('FINAL'): continue
        tests.append(dict(vs=k, target='late', **paired(ll(te.late.values, fl) - ll(te.late.values, bl), te.route_id.values, MARGIN['late'])))
        tests.append(dict(vs=k, target='svc', **paired(np.abs(te.svc.values - fs) - np.abs(te.svc.values - bs), te.route_id.values, MARGIN['svc'])))
    P = pd.DataFrame(tests); P.to_csv(OUT / 'baseline_paired_tests.csv', index=False)
    log('\n## Check 3 + 2: held-out test period 2026-01-01..2026-02-14 (trained only on earlier data)')
    log(T.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    log('\npaired tests, final minus baseline (negative = final better):')
    log(P.to_string(index=False, float_format=lambda v: f'{v:.4g}'))
    # calibration by decile
    dec = pd.qcut(p.pred_late_prob.values, 10, duplicates='drop')
    cal = pd.DataFrame({'bin': dec, 'y': te.late.values, 'p': p.pred_late_prob.values}).groupby('bin', observed=True).agg(
        n=('y', 'size'), observed=('y', 'mean'), predicted=('p', 'mean'))
    cal.to_csv(OUT / 'test_calibration_bins.csv'); log('\ncalibration on the test period:\n' + cal.round(4).to_string())

    # ======================================================== 1. OVERFITTING
    rng = np.random.default_rng(0); rs = rng.choice(tr.route_id.unique(), 1500, replace=False); trs = tr[tr.route_id.isin(rs)]
    pin = m.predict_frame(trs.assign(disr_imputed=0)); sin_s, sin_l = sim_only(pin, m.n_sim); gin_s, gin_l = gbm(trs)
    rows = []
    for name, d, pp, s_s, s_l, g_s, g_l in [('train (in-sample)', trs, pin, sin_s, sin_l, gin_s, gin_l),
                                             ('test (unseen)', te, p, ss, sl, gs, gl)]:
        for comp, sv, lv in [('FINAL', pp.pred_service_min.values, pp.pred_late_prob.values),
                             ('simulator layer', s_s, s_l), ('LightGBM without simulator', g_s, g_l)]:
            rows.append(dict(data=name, model=comp, logloss=ll(d.late.values, lv).mean(), AUC=roc_auc_score(d.late, lv),
                             MAE=np.abs(d.svc.values - sv).mean()))
        for comp, lv in [('tree: late_direct', pp.p_lgb_direct.values), ('tree: late_hybrid', pp.p_lgb_hybrid.values)]:
            rows.append(dict(data=name, model=comp, logloss=ll(d.late.values, lv).mean(), AUC=roc_auc_score(d.late, lv), MAE=np.nan))
        for comp, sv in [('tree: svc_l1', pp.svc_lgb_l1.values), ('tree: svc_l2', pp.svc_lgb_l2.values)]:
            rows.append(dict(data=name, model=comp, logloss=np.nan, AUC=np.nan, MAE=np.abs(d.svc.values - sv).mean()))
    O = pd.DataFrame(rows); O.to_csv(OUT / 'overfitting_train_vs_test.csv', index=False)
    log('\n## Check 1a: overfitting (train in-sample vs unseen test)')
    log(O.pivot_table(index='model', columns='data', values=['logloss', 'MAE']).round(4).to_string())
    # rolling-origin stability
    st = []
    for o in ORIGINS:
        e = (pd.Timestamp(o) + pd.Timedelta(days=27)).strftime('%Y-%m-%d')
        mo = Task1PipelineB().fit(X[X.date < o], XN[XN.date < o], g, with_fallback=False)
        va = X[(X.date >= o) & (X.date <= e)]; po = mo.predict_frame(va.assign(disr_imputed=0)); so_s, so_l = sim_only(po, mo.n_sim)
        st.append(dict(origin=o, n=len(va), **{f'final_{k}': v for k, v in metrics(va.svc.values, po.pred_service_min.values, va.late.values, po.pred_late_prob.values).items() if k in ('svc_MAE', 'late_logloss', 'late_AUC')},
                       **{f'sim_{k}': v for k, v in metrics(va.svc.values, so_s, va.late.values, so_l).items() if k in ('svc_MAE', 'late_logloss')}))
    S = pd.DataFrame(st); S.to_csv(OUT / 'overfitting_rolling_origins.csv', index=False)
    log('\n## Check 1b: stability over 7 rolling origins (each trained only on earlier data, test = next 4 weeks)')
    log(S.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    log(f'final log-loss mean {S.final_late_logloss.mean():.4f} sd {S.final_late_logloss.std():.4f}; '
        f'MAE mean {S.final_svc_MAE.mean():.3f} sd {S.final_svc_MAE.std():.3f}; final MAE < simulator MAE in '
        f'{int((S.final_svc_MAE < S.sim_svc_MAE).sum())}/7 origins')
    # unseen outlets (generalisation beyond memorised IDs)
    ob = X.drop_duplicates('outlet_id')[['outlet_id', 'brand']]
    held = set(ob.groupby('brand').outlet_id.apply(lambda s: list(np.random.default_rng(1).choice(s, max(1, round(.2 * len(s))), replace=False))).sum())
    # routes are kept WHOLE: the simulator needs every earlier stop of a route to propagate delays. Training drops every
    # route that visits a held-out outlet; the test period is predicted route by route and scored on held-out stops only.
    bad = set(X.loc[X.outlet_id.isin(held), 'route_id'])
    trc = X[(X.date < '2025-10-01') & ~X.route_id.isin(bad)]
    tev = X[(X.date >= '2025-10-01')]
    mc = Task1PipelineB().fit(trc, XN[XN.delivery_id.isin(trc.delivery_id)], g, with_fallback=False)
    pall = mc.predict_frame(tev.assign(disr_imputed=0)); gall_s, gall_l = plain_gbm(trc)(tev)
    sel = tev.outlet_id.isin(held).values
    tec, pc = tev[sel], pall[sel]; cs, cl = sim_only(pc, mc.n_sim); gcs, gcl = gall_s[sel], gall_l[sel]
    assert pc.flag_new_outlet.all(), 'held-out outlets must be unseen by the model'
    CO = pd.DataFrame([dict(model=k, n=len(tec), **metrics(tec.svc.values, v[0], tec.late.values, v[1])) for k, v in
                       {'FINAL': (pc.pred_service_min.values, pc.pred_late_prob.values), 'simulator layer': (cs, cl),
                        'LightGBM without simulator': (gcs, gcl)}.items()])
    CO.to_csv(OUT / 'overfitting_unseen_outlets.csv', index=False)
    log(f'\n## Check 1c: 20% of outlets ({len(held)}) never seen in training; test 2025-10-01..2026-02-14 on those outlets')
    log(CO.to_string(index=False, float_format=lambda v: f'{v:.4f}'))

    # ======================================================== FINAL model on all data + deliverables + 4. timing
    t0 = time.time(); final = Task1PipelineB().fit(X, XN, g); fit_s = time.time() - t0
    jp = HERE / 'task1_mc_ml_model.joblib'; joblib.dump(final, jp, compress=3); shutil.copyfile(jp, HERE / 'task1_mc_ml_model.pkl')
    t0 = time.time(); fm = joblib.load(jp); load_s = time.time() - t0
    t0 = time.time(); pred = fm.predict(t['dte'], t['lte'], g); full_s = time.time() - t0
    tmpl = pd.read_csv(Path(data_dir) / 'Submission Templates' / 'submission_task1.csv')
    sub = tmpl[['delivery_id']].merge(pred[['delivery_id', 'pred_service_min', 'pred_late_prob']], on='delivery_id', how='left', validate='1:1')
    assert list(sub.delivery_id) == list(tmpl.delivery_id) and sub.notna().all().all()
    assert sub.pred_late_prob.between(0, 1).all() and (sub.pred_service_min > 0).all()
    sub.to_csv(HERE / 'submission_task1.csv', index=False)
    tmpl[['delivery_id']].merge(pred, on='delivery_id').to_csv(OUT / 'submission_details_components.csv', index=False)
    d0 = sorted(t['lte'].date.unique())[0]; lte1 = t['lte'][t['lte'].date == d0]; dte1 = t['dte'][t['dte'].route_id.isin(lte1.route_id)]
    day = min(_timed(lambda: fm.predict(dte1, lte1, g)) for _ in range(3))
    xa = features.build([('test', t['dte'], t['lte'])], g, disr_fill=fm.disr_fill)
    lat_e2e, lat_model = [], []
    for r in t['lte'].route_id.unique()[:100]:
        lr, dr = t['lte'][t['lte'].route_id == r], t['dte'][t['dte'].route_id == r]
        lat_e2e.append(_timed(lambda: fm.predict(dr, lr, g))); xr = xa[xa.route_id == r]
        lat_model.append(_timed(lambda: fm.predict_frame(xr)))
    TM = dict(train_seconds_main_plus_fallback=round(fit_s, 1), model_file_MB=round(jp.stat().st_size / 1e6, 2),
              load_seconds=round(load_s, 3), full_test_5014_stops_seconds=round(full_s, 2),
              one_day_seconds=round(day, 3), one_day_stops=len(lte1),
              single_route_model_ms_median=round(1000 * np.median(lat_model), 1), single_route_model_ms_p95=round(1000 * np.quantile(lat_model, .95), 1),
              single_route_end_to_end_ms_median=round(1000 * np.median(lat_e2e), 1), single_route_end_to_end_ms_p95=round(1000 * np.quantile(lat_e2e, .95), 1),
              routes_timed=len(lat_model), n_sim=fm.n_sim, cpu_note='Windows laptop, 16 threads, LightGBM 4 threads; single run')
    (OUT / 'inference_time.json').write_text(json.dumps(TM, indent=2), encoding='utf-8')
    re = joblib.load(HERE / 'task1_mc_ml_model.pkl').predict(t['dte'], t['lte'], g)
    log('\n## Check 4: inference time'); log(json.dumps(TM, indent=2))
    log(f'\nfinal model: {final.train_info}')
    log(f'submission: {len(sub)} rows, template order kept; mean P(late)={sub.pred_late_prob.mean():.4f}, '
        f'mean service={sub.pred_service_min.mean():.2f} min; flags new_outlet={int(pred.flag_new_outlet.sum())}, '
        f'new_district={int(pred.flag_new_district.sum())}, fallback rows={int((pred.model_used != "main").sum())}')
    log(f'reload check (.pkl copy): identical predictions = {bool(np.allclose(re.pred_late_prob, pred.pred_late_prob) and np.allclose(re.pred_service_min, pred.pred_service_min))}')
    (OUT / 'checks_log.txt').write_text('\n'.join(LOG) + '\n', encoding='utf-8')


def _timed(f):
    t0 = time.perf_counter(); f(); return time.perf_counter() - t0


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--data-dir', default=str(HERE.parents[1] / 'data'))
    main(ap.parse_args().data_dir)
