"""Hypothesis tests for the Task 1 model, using the saved per-order validation predictions.

Orders on the same route share delays, so rows are not independent: every test aggregates to the route
(the cluster) before testing, or uses route-cluster bootstrap / cluster-robust standard errors.
"""
import sys
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

PKG = sys.argv[1]; DATA = sys.argv[2]
B = 5000
rng = np.random.default_rng(42)
EPS = 1e-15

rows = pd.read_csv(f'{PKG}/models/validation_task1_rows.csv')
pre = pd.read_csv(f'{PKG}/models/validation_task1_rows_before_pay12.csv')
d = pd.read_csv(f'{DATA}/Training Data/deliveries_train.csv')
legs = pd.read_csv(f'{DATA}/Training Data/route_legs_train.csv')
sa = pd.read_csv(f'{DATA}/General Data/service_allowance.csv')
out = pd.read_csv(f'{DATA}/General Data/outlets.csv')

# ---------------------------------------------------------------- labels for every leg (to build baselines)
def hm(s):
    s = s.astype('string'); return (pd.to_numeric(s.str[:2], errors='coerce') * 60 + pd.to_numeric(s.str[3:5], errors='coerce')).astype(float)
dd = d[d.route_id.notna()].drop(columns='brand').merge(
    legs[['route_id', 'seq', 'date', 'brand', 'arrival_time', 'leave_outlet_time']],
    left_on=['route_id', 'seq_in_route'], right_on=['route_id', 'seq'])
dd['svc'] = hm(dd.leave_outlet_time) - np.maximum(hm(dd.arrival_time), hm(dd.window_open_time))
dd['late'] = (hm(dd.arrival_time) > hm(dd.window_close_time)).astype(float)
dd = dd.merge(out[['outlet_id', 'dock_type']], on='outlet_id').merge(sa, on=['brand', 'dock_type'])
dd['date'] = pd.to_datetime(dd.date)

FOLDS = {'F_same_season_2025': '2025-02-17', 'F_last6w_2026': '2026-01-01'}
parts = []
for f, start in FOLDS.items():
    r = rows[rows.fold == f].merge(dd[['delivery_id', 'route_id', 'outlet_id', 'brand', 'service_allowance_min']], on='delivery_id', how='left')
    assert r.route_id.notna().all()
    hist = dd[dd.date < pd.Timestamp(start)]
    base = hist.late.mean()
    o_rate = hist.groupby('outlet_id').late.agg(['sum', 'count'])
    o_rate = ((o_rate['sum'] + base * 20) / (o_rate['count'] + 20))          # shrunk outlet rate
    o_med = hist.groupby('outlet_id').svc.median()
    r['base_late'] = base
    r['outlet_late'] = r.outlet_id.map(o_rate).fillna(base)
    r['allow_svc'] = r.service_allowance_min
    r['outlet_svc'] = r.outlet_id.map(o_med).fillna(hist.svc.median())
    p = pre[pre.fold == f].set_index('delivery_id')
    r['pre_late'] = r.delivery_id.map(p.final_late); r['pre_svc'] = r.delivery_id.map(p.final_svc)
    parts.append(r)
R = pd.concat(parts, ignore_index=True)


def ll(y, p):
    p = np.clip(p, EPS, 1 - EPS); return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def compare(r, model, ref, kind):
    """H0: model and ref have equal expected loss. loss diff = loss(model) - loss(ref); negative = model better."""
    y = r.y_late.values if kind == 'logloss' else r.y_svc.values
    lm = ll(y, r[model].values) if kind == 'logloss' else np.abs(y - r[model].values)
    lr = ll(y, r[ref].values) if kind == 'logloss' else np.abs(y - r[ref].values)
    diff = pd.Series(lm - lr).groupby(r.route_id.values).agg(['sum', 'count'])
    n = diff['count'].values; s = diff['sum'].values; G = len(n)
    est = s.sum() / n.sum()
    # cluster bootstrap (resample routes)
    idx = rng.integers(0, G, (B, G))
    boot = s[idx].sum(1) / n[idx].sum(1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    # cluster-robust t-test (Diebold-Mariano style, ratio estimator)
    u = s - est * n
    se = np.sqrt(G / (G - 1) * (u ** 2).sum()) / n.sum()
    t = est / se; p_t = 2 * stats.t.sf(abs(t), G - 1)
    # Wilcoxon signed-rank on route-mean differences (non-parametric)
    rm = s / n; nz = rm[rm != 0]
    p_w = stats.wilcoxon(nz).pvalue if len(nz) > 10 else np.nan
    return dict(model=model, ref=ref, metric=kind, routes=G, orders=int(n.sum()), mean_diff=est, ci_lo=lo, ci_hi=hi,
                t=t, p_ttest=p_t, p_wilcoxon=p_w, share_routes_better=float((rm < 0).mean()))


tests = [  # (model, reference, metric, hypothesis)
    ('final_late', 'base_late', 'logloss', 'H1 blend beats constant base rate'),
    ('final_late', 'outlet_late', 'logloss', 'H2 blend beats outlet late rate'),
    ('final_svc', 'allow_svc', 'mae', 'H3 blend beats planning allowance'),
    ('final_svc', 'outlet_svc', 'mae', 'H4 blend beats outlet median'),
    ('final_late', 'B_late', 'logloss', 'H5 blend beats pipeline B (lateness)'),
    ('final_svc', 'B_svc', 'mae', 'H6 blend beats pipeline B (service)'),
    ('final_late', 'A_late', 'logloss', 'H7 blend beats pipeline A (lateness)'),
    ('final_svc', 'A_svc', 'mae', 'H8 blend beats pipeline A (service)'),
    ('B_late', 'A_late', 'logloss', 'H9 B vs A (lateness)'),
    ('B_svc', 'A_svc', 'mae', 'H10 B vs A (service)'),
    ('final_late', 'pre_late', 'logloss', 'H11 pay12 feature helps (lateness)'),
    ('final_svc', 'pre_svc', 'mae', 'H12 pay12 feature helps (service)'),
]
res = []
for f, r in R.groupby('fold'):
    for m, ref, k, h in tests:
        res.append(dict(fold=f, hypothesis=h, **compare(r, m, ref, k)))
T = pd.DataFrame(res)
T['p_holm'] = multipletests(T.p_ttest, method='holm')[1]
T['verdict'] = np.where(T.p_holm >= 0.05, 'not significant',
                        np.where(T.mean_diff < 0, 'model better', 'reference better'))

pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print('=== Paired comparisons (diff = loss(model) - loss(reference); negative = model better) ===')
print(T[['fold', 'hypothesis', 'routes', 'mean_diff', 'ci_lo', 'ci_hi', 't', 'p_ttest', 'p_wilcoxon', 'p_holm',
         'share_routes_better', 'verdict']].to_string(index=False, float_format=lambda v: f'{v:.4g}'))

# ---------------------------------------------------------------- calibration of the final P(late)
print('\n=== Calibration of final P(late) ===')
cal = []
for f, r in R.groupby('fold'):
    y = r.y_late.values; p = np.clip(r.final_late.values, 1e-6, 1 - 1e-6)
    # Spiegelhalter Z: H0 predictions are perfectly calibrated
    z = ((y - p) * (1 - 2 * p)).sum() / np.sqrt(((1 - 2 * p) ** 2 * p * (1 - p)).sum())
    # calibration-in-the-large: observed vs mean predicted, route-clustered
    g = pd.DataFrame({'d': y - p, 'r': r.route_id.values}).groupby('r').d.agg(['sum', 'count'])
    m = g['sum'].sum() / g['count'].sum(); u = g['sum'] - m * g['count']; G = len(g)
    se = np.sqrt(G / (G - 1) * (u ** 2).sum()) / g['count'].sum()
    p_citl = 2 * stats.norm.sf(abs(m / se))
    # logistic recalibration: logit(y) = a + b*logit(p); H0 a=0, b=1 (cluster-robust)
    X = sm.add_constant(np.log(p / (1 - p)))
    fit = sm.GLM(y, X, family=sm.families.Binomial()).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(r.route_id)[0]})
    a, b = fit.params; sa_, sb = fit.bse
    dv = np.array([a, b - 1.0]); W = float(dv @ np.linalg.inv(np.asarray(fit.cov_params())) @ dv)
    wald = type('w', (), {'pvalue': stats.chi2.sf(W, 2)})
    # Hosmer-Lemeshow, 10 bins (ignores clustering: indicative)
    bins = pd.qcut(p, 10, duplicates='drop')
    hl = pd.DataFrame({'y': y, 'p': p, 'b': bins}).groupby('b', observed=True).agg(o=('y', 'sum'), e=('p', 'sum'), n=('y', 'size'))
    chi = (((hl.o - hl.e) ** 2) / (hl.e * (1 - hl.e / hl.n))).sum(); p_hl = stats.chi2.sf(chi, len(hl) - 2)
    cal.append(dict(fold=f, observed_rate=y.mean(), mean_pred=p.mean(), citl_p=p_citl, intercept=a, int_se=sa_, slope=b,
                    slope_se=sb, wald_a0_b1_p=float(wald.pvalue), spiegelhalter_z=z,
                    spiegelhalter_p=2 * stats.norm.sf(abs(z)), HL_chi2=chi, HL_p=p_hl))
    print(f'\n{f}: deciles of predicted P(late)')
    print((hl.assign(obs_rate=hl.o / hl.n, pred_rate=hl.e / hl.n)[['n', 'obs_rate', 'pred_rate']]).to_string(float_format=lambda v: f'{v:.4f}'))
C = pd.DataFrame(cal)
print('\n' + C.to_string(index=False, float_format=lambda v: f'{v:.4g}'))

# ---------------------------------------------------------------- bias of service predictions
print('\n=== Service-time bias: H0 mean(actual - predicted) = 0, per brand (route-clustered) ===')
bias = []
for (f, br), r in R.groupby(['fold', 'brand']):
    e = r.y_svc.values - r.final_svc.values
    g = pd.DataFrame({'e': e, 'r': r.route_id.values}).groupby('r').e.agg(['sum', 'count'])
    m = g['sum'].sum() / g['count'].sum(); u = g['sum'] - m * g['count']; G = len(g)
    se = np.sqrt(G / (G - 1) * (u ** 2).sum()) / g['count'].sum()
    bias.append(dict(fold=f, brand=br, n=len(r), mean_resid=m, median_resid=np.median(e), se=se,
                     p=2 * stats.t.sf(abs(m / se), max(G - 1, 1)), MAE=np.abs(e).mean()))
Bi = pd.DataFrame(bias); Bi['p_holm'] = multipletests(Bi.p, method='holm')[1]
print(Bi.to_string(index=False, float_format=lambda v: f'{v:.4g}'))

T.to_csv(sys.argv[3] + '/t1_tests.csv', index=False); C.to_csv(sys.argv[3] + '/t1_calibration.csv', index=False)
Bi.to_csv(sys.argv[3] + '/t1_bias.csv', index=False)
