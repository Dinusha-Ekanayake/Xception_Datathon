"""Train, save, validate and score the FINAL Task 1 model: pipeline B with robustness fixes (simulator + 4 LightGBM).

    py -3.13 train_final.py --data-dir D:/datathon_xpection/Xception_Datathon/data

Writes to artifacts/:
  task1_final_pipeline_b.joblib    the fitted model (main pipeline + no-road fallback pipeline)
  submission_task1_final.csv       submission-template format: delivery_id, pred_service_min, pred_late_prob
  task1_final_details.csv          the same rows with the component predictions, arrival mean/q90, model used, flags
  validation_final.csv             metrics per fold/origin, for the final model and its simulator layer alone, and the
                                   package's pipelines on the 2 folds
  validation_tests.csv             route-clustered paired tests (final vs its simulator layer, package B, submitted blend)
  checks.txt                       reload check, timing, stress checks, comparison with the package submission
"""
import argparse
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from final_model import features, data_io  # noqa: E402
from final_model.pipeline_b import Task1PipelineB, VERSION  # noqa: E402

PKG = HERE.parents[1] / 'datathon_final_v3'
FOLDS = {'F_same_season_2025': ('2025-02-17', '2025-03-29'), 'F_last6w_2026': ('2026-01-01', '2026-02-14')}
ORIGINS = ['2024-10-01', '2025-01-01', '2025-04-07', '2025-06-02', '2025-08-04', '2025-10-06', '2025-12-01']
MARGIN = dict(late=0.003, svc=0.10)
LOG = []


def log(*a):
    s = ' '.join(str(v) for v in a); print(time.strftime('%H:%M:%S'), s, flush=True); LOG.append(s)


def ll(y, p):
    p = np.clip(p, 1e-4, 1 - 1e-4); return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def metrics(y_svc, p_svc, y_late, p_late):
    from sklearn.metrics import roc_auc_score
    return dict(svc_MAE=np.abs(y_svc - p_svc).mean(), svc_RMSE=np.sqrt(((y_svc - p_svc) ** 2).mean()),
                svc_bias=(y_svc - p_svc).mean(), late_logloss=ll(y_late, p_late).mean(),
                late_brier=((y_late - p_late) ** 2).mean(), late_AUC=roc_auc_score(y_late, p_late),
                mean_pred=p_late.mean(), late_rate=y_late.mean())


def paired(diff, groups, margin, B=4000, seed=0):
    """Route-clustered paired comparison. diff = loss(final) - loss(other); negative = final better."""
    g = pd.Series(diff).groupby(groups).agg(['sum', 'count']); s, n = g['sum'].values, g['count'].values; G = len(n)
    est = s.sum() / n.sum(); u = s - est * n; se = np.sqrt(G / (G - 1) * (u ** 2).sum()) / n.sum()
    idx = np.random.default_rng(seed).integers(0, G, (B, G)); boot = s[idx].sum(1) / n[idx].sum(1)
    p = 2 * stats.t.sf(abs(est / se), G - 1)
    p_tost = max(stats.t.sf((est + margin) / se, G - 1), stats.t.cdf((est - margin) / se, G - 1))
    return dict(diff=est, ci_lo=np.quantile(boot, .025), ci_hi=np.quantile(boot, .975), p=p, p_tost=p_tost, routes=G)


def main(data_dir):
    out = HERE / 'artifacts'; out.mkdir(exist_ok=True)
    g = data_io.load_general(data_dir); t = data_io.load_task1(data_dir)
    log(f'Final Task 1 model: pipeline B (fixed) v{VERSION}')
    X = features.build([('train', t['dtr'], t['ltr'])], g)
    XN = features.build([('train', t['dtr'], t['ltr'])], g, no_road_conditions=True)
    log(f'training legs: {len(X)} ({X.date.min()} .. {X.date.max()}), late rate {X.late.mean():.4f}')

    # ---------------------------------------------------------------- validation: 2 folds + 7 rolling origins
    rows, per_row = [], []
    windows = [(k, a, b) for k, (a, b) in FOLDS.items()]
    windows += [(f'O_{o}', o, (pd.Timestamp(o) + pd.Timedelta(days=27)).strftime('%Y-%m-%d')) for o in ORIGINS]
    for name, a, b in windows:
        t0 = time.time()
        m = Task1PipelineB().fit(X[X.date < a], XN[XN.date < a], g, with_fallback=False)
        va = X[(X.date >= a) & (X.date <= b)]
        p = m.predict_frame(va.assign(disr_imputed=0))
        k = np.rint(p.p_sim.values * m.n_sim); p_sim_s = (k + 0.5) / (m.n_sim + 1)       # simulator layer alone
        for model, ps, pl in [('final (pipeline B fixed)', p.pred_service_min.values, p.pred_late_prob.values),
                              ('its simulator layer alone', p.svc_sim_mean.values, p_sim_s)]:
            rows.append(dict(window=name, model=model, start=a, end=b, n=len(va), **metrics(va.svc.values, ps, va.late.values, pl)))
        per_row.append(pd.DataFrame({'window': name, 'delivery_id': va.delivery_id.values, 'route_id': va.route_id.values,
                                     'y_svc': va.svc.values, 'y_late': va.late.values, 'svc': p.pred_service_min.values,
                                     'late': p.pred_late_prob.values, 'svc_sim': p.svc_sim_mean.values, 'late_sim': p_sim_s}))
        r = rows[-2]
        log(f'  {name}: n={len(va)} logloss={r["late_logloss"]:.4f} AUC={r["late_AUC"]:.4f} MAE={r["svc_MAE"]:.3f} '
            f'(simulator layer: {rows[-1]["late_logloss"]:.4f} / {rows[-1]["svc_MAE"]:.3f}) [{time.time() - t0:.0f} s]')
    V = pd.DataFrame(rows); R = pd.concat(per_row, ignore_index=True)
    orig = R[R.window.str.startswith('O_')]
    for model, sc, lc in [('final (pipeline B fixed)', 'svc', 'late'), ('its simulator layer alone', 'svc_sim', 'late_sim')]:
        V.loc[len(V)] = dict(window='pooled_7_origins', model=model, n=len(orig),
                             **metrics(orig.y_svc.values, orig[sc].values, orig.y_late.values, orig[lc].values))

    tests = []
    for scope, r in [('pooled_7_origins', orig)] + [(f, R[R.window == f]) for f in FOLDS]:
        tests.append(dict(scope=scope, vs='its simulator layer alone', target='late',
                          **paired(ll(r.y_late, r.late) - ll(r.y_late, r.late_sim), r.route_id, MARGIN['late'])))
        tests.append(dict(scope=scope, vs='its simulator layer alone', target='svc',
                          **paired(np.abs(r.y_svc - r.svc) - np.abs(r.y_svc - r.svc_sim), r.route_id, MARGIN['svc'])))
    saved = pd.read_csv(PKG / 'models' / 'validation_task1_rows.csv')
    for f in FOLDS:
        r = R[R.window == f].merge(saved[saved.fold == f], on='delivery_id', suffixes=('', '_pkg'))
        assert len(r) == (R.window == f).sum(), 'validation rows must match the package validation'
        for other, sc, lc in [('package pipeline B (unfixed)', 'B_svc', 'B_late'), ('final blend (submitted)', 'final_svc', 'final_late')]:
            V.loc[len(V)] = dict(window=f, model=other, n=len(r), **metrics(r.y_svc.values, r[sc].values, r.y_late.values, r[lc].values))
            tests.append(dict(scope=f, vs=other, target='late', **paired(ll(r.y_late, r.late) - ll(r.y_late, r[lc]), r.route_id, MARGIN['late'])))
            tests.append(dict(scope=f, vs=other, target='svc', **paired(np.abs(r.y_svc - r.svc) - np.abs(r.y_svc - r[sc]), r.route_id, MARGIN['svc'])))
    T = pd.DataFrame(tests)
    T['verdict'] = np.select([(T.p_tost < 0.05), (T.p < 0.05) & (T['diff'] < 0), (T.p < 0.05) & (T['diff'] > 0)],
                             ['equivalent within margin', 'final model better', 'other better'], 'not significant')
    V.to_csv(out / 'validation_final.csv', index=False); T.to_csv(out / 'validation_tests.csv', index=False)
    log('paired tests (diff = loss(final) - loss(other); negative = final better):')
    for r in T.itertuples():
        log(f'  {r.scope} vs {r.vs} [{r.target}]: diff={r.diff:+.4f} [{r.ci_lo:+.4f},{r.ci_hi:+.4f}] p={r.p:.3g} '
            f'p_tost={r.p_tost:.3g} -> {r.verdict}')

    # ---------------------------------------------------------------- final fit on all training data
    model = Task1PipelineB().fit(X, XN, g)
    log(f'final fit: {model.train_info}')
    path = out / 'task1_final_pipeline_b.joblib'
    joblib.dump(model, path, compress=3)
    log(f'saved {path.name}: {path.stat().st_size / 1e6:.2f} MB')

    # ---------------------------------------------------------------- test predictions -> submission
    t0 = time.time(); pred = model.predict(t['dte'], t['lte'], g); pred_s = time.time() - t0
    tmpl = pd.read_csv(Path(data_dir) / 'Submission Templates' / 'submission_task1.csv')
    sub = tmpl[['delivery_id']].merge(pred[['delivery_id', 'pred_service_min', 'pred_late_prob']], on='delivery_id',
                                      how='left', validate='1:1')
    assert len(sub) == len(tmpl) and sub.notna().all().all(), 'every template row needs a prediction'
    assert sub.pred_late_prob.between(0, 1).all() and (sub.pred_service_min > 0).all()
    sub.to_csv(out / 'submission_task1_final.csv', index=False)
    tmpl[['delivery_id']].merge(pred, on='delivery_id').to_csv(out / 'task1_final_details.csv', index=False)
    log(f'submission: {len(sub)} rows in template order; predict time {pred_s:.1f} s (n_sim={model.n_sim}); '
        f'mean P(late)={sub.pred_late_prob.mean():.4f}, mean service={sub.pred_service_min.mean():.2f}')
    log(f'flags on test: new outlets={int(pred.flag_new_outlet.sum())}, new districts={int(pred.flag_new_district.sum())}, '
        f'imputed disruption={int(pred.flag_disruption_imputed.sum())}, fallback rows={int((pred.model_used != "main").sum())}')

    # ---------------------------------------------------------------- checks
    re = joblib.load(path).predict(t['dte'], t['lte'], g)
    same = np.allclose(re.pred_service_min, pred.pred_service_min) and np.allclose(re.pred_late_prob, pred.pred_late_prob)
    log(f'reload check: predictions after joblib.load identical = {same}')
    pkg = pd.read_csv(PKG / 'submissions' / 'submission_task1.csv').merge(sub, on='delivery_id', suffixes=('_blend', '_final'))
    log(f'vs submitted blend: corr(P)={np.corrcoef(pkg.pred_late_prob_blend, pkg.pred_late_prob_final)[0, 1]:.4f}, '
        f'corr(service)={np.corrcoef(pkg.pred_service_min_blend, pkg.pred_service_min_final)[0, 1]:.4f}, '
        f'mean |dP|={np.abs(pkg.pred_late_prob_blend - pkg.pred_late_prob_final).mean():.4f}, '
        f'mean |dsvc|={np.abs(pkg.pred_service_min_blend - pkg.pred_service_min_final).mean():.3f} min')
    d0 = sorted(t['lte'].date.unique())[0]
    g2 = dict(g); g2['road_conditions'] = g['road_conditions'][g['road_conditions'].date != d0]
    p2 = model.predict(t['dte'], t['lte'], g2)
    log(f'stress: road feed removed for {d0}: fallback rows={int((p2.model_used != "main").sum())} '
        f'(stops on that date={int(t["lte"].date.eq(d0).sum())}), NaN={int(p2[["pred_service_min", "pred_late_prob"]].isna().sum().sum())}')
    o0 = t['dte'].outlet_id.iloc[0]
    dte3, lte3 = t['dte'].copy(), t['lte'].copy(); g3 = dict(g)
    dte3.loc[dte3.outlet_id == o0, 'outlet_id'] = 'OUT_NEW'; lte3.loc[lte3.to_outlet == o0, 'to_outlet'] = 'OUT_NEW'
    row = g['outlets'][g['outlets'].outlet_id == o0].copy(); row['outlet_id'] = 'OUT_NEW'
    g3['outlets'] = pd.concat([g['outlets'], row], ignore_index=True)
    p3 = model.predict(dte3, lte3, g3); mask = p3.flag_new_outlet == 1
    log(f'stress: outlet {o0} renamed to an unseen id: rows={int(mask.sum())}, mean service '
        f'{pred.loc[mask.values, "pred_service_min"].mean():.2f} -> {p3.loc[mask, "pred_service_min"].mean():.2f} min, '
        f'NaN={int(p3[["pred_service_min", "pred_late_prob"]].isna().sum().sum())}, no crash')
    dist0 = t['lte'].district.iloc[0]; lte4 = t['lte'].copy(); lte4.loc[lte4.district == dist0, 'district'] = 'NEW_DISTRICT'
    p4 = model.predict(t['dte'], lte4, g)
    log(f'stress: district {dist0} renamed to an unseen name: rows flagged={int(p4.flag_new_district.sum())}, '
        f'NaN={int(p4[["pred_service_min", "pred_late_prob"]].isna().sum().sum())}, no crash')
    (out / 'checks.txt').write_text('\n'.join(LOG) + '\n', encoding='utf-8')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default=str(HERE.parents[1] / 'data'))
    main(ap.parse_args().data_dir)
