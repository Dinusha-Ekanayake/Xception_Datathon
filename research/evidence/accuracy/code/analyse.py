"""Metrics + pre-registered pairwise tests. usage: py -3.13 analyse.py <package_dir>"""
import os, sys, glob
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests

PKG = sys.argv[1]
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'out')
B = 2000
rng = np.random.default_rng(2024)
MARGIN = {'svc': 0.10, 'late': 0.003}
LADDER = ['M0a', 'M0b', 'M1', 'M2', 'M3', 'M4', 'M5']
ORIG = ['F_same_season_2025', 'F_last6w_2026']

R = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(OUT, 'rows_*.csv')))], ignore_index=True)
v = pd.read_csv(os.path.join(PKG, 'models', 'validation_task1_rows.csv'))
v = v.rename(columns={'final_svc': 'M5_svc', 'final_late': 'M5_late', 'A_svc': 'A_svc', 'A_late': 'A_late',
                      'B_svc': 'Bsaved_svc', 'B_late': 'Bsaved_late'})
R = R.merge(v[['fold', 'delivery_id', 'M5_svc', 'M5_late', 'A_svc', 'A_late', 'Bsaved_svc', 'Bsaved_late', 'y_svc', 'y_late']]
            .rename(columns={'y_svc': 'vy_svc', 'y_late': 'vy_late'}), on=['fold', 'delivery_id'], how='left')
o = R.fold.isin(ORIG)
assert R.loc[o, 'M5_svc'].notna().all() and (R.loc[o, 'vy_svc'] == R.loc[o, 'y_svc']).all() and (R.loc[o, 'vy_late'] == R.loc[o, 'y_late']).all()
R['set'] = np.where(o, 'original', 'origin')


def loss(r, m, target):
    if target == 'svc':
        return np.abs(r.y_svc.values - r[m + '_svc'].values)
    p = np.clip(r[m + '_late'].values, 1e-4, 1 - 1e-4); y = r.y_late.values
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


# ---------------------------------------------------------------- metrics
SVC_VARIANTS = ['M0a', 'M0b', 'M1', 'M1med', 'M2', 'M2med', 'M3', 'M4', 'A', 'M5']
LATE_VARIANTS = ['M0a', 'M0b', 'M1', 'M2', 'M3', 'M4', 'A', 'M5']
LABEL = {'M0a': 'allowance / base rate', 'M0b': 'outlet median / shrunk outlet rate', 'M1': 'OLS exp(mu0)*Duan / logistic reg.',
         'M1med': 'OLS exp(mu0) (median)', 'M2': 'simulator mean / p_sim', 'M2med': 'simulator median', 'M3': 'LightGBM no sim',
         'M4': 'pipeline B', 'A': 'pipeline A (saved preds)', 'M5': 'final blend (saved preds)'}


def metric_rows(r, fold):
    rows = []
    for m in SVC_VARIANTS:
        if m + '_svc' not in r or r[m + '_svc'].isna().any():
            continue
        e = r[m + '_svc'].values - r.y_svc.values
        d = dict(fold=fold, candidate=m, description=LABEL[m], n=len(r), svc_MAE=np.abs(e).mean(), svc_RMSE=np.sqrt((e ** 2).mean()),
                 svc_bias=e.mean())
        if m in LATE_VARIANTS and not r[m + '_late'].isna().any():
            p = np.clip(r[m + '_late'].values, 1e-4, 1 - 1e-4)
            d.update(late_logloss=loss(r, m, 'late').mean(), late_brier=((p - r.y_late.values) ** 2).mean(),
                     late_AUC=roc_auc_score(r.y_late.values, p) if p.std() > 0 else 0.5, late_mean_pred=p.mean(), late_rate=r.y_late.mean())
        rows.append(d)
    return rows


rows = []
for f, r in R.groupby('fold'):
    rows += metric_rows(r, f)
M = pd.DataFrame(rows)
M[M.fold.isin(ORIG)].to_csv(os.path.join(OUT, 'accuracy_folds.csv'), index=False)
po = R[R.set == 'origin']
Mo = pd.concat([M[~M.fold.isin(ORIG)], pd.DataFrame(metric_rows(po, 'POOLED_7_origins'))], ignore_index=True)
Mo.to_csv(os.path.join(OUT, 'accuracy_origins.csv'), index=False)


# ---------------------------------------------------------------- tests
def cl_stats(d, groups):
    g = pd.Series(d).groupby(groups).agg(['sum', 'count']); s = g['sum'].values; n = g['count'].values; G = len(n)
    est = s.sum() / n.sum(); u = s - est * n
    se = np.sqrt(G / (G - 1) * (u ** 2).sum()) / n.sum()
    idx = rng.integers(0, G, (B, G)); boot = s[idx].sum(1) / n[idx].sum(1)
    return est, se, G, np.quantile(boot, [0.025, 0.975])


def compare(r, cx, sm, target):
    """diff = loss(complex) - loss(simple); negative = complex better."""
    d = loss(r, cx, target) - loss(r, sm, target); dl = MARGIN[target]
    est, se, G, (lo, hi) = cl_stats(d, r.route_id.values)
    df = G - 1; p = 2 * stats.t.sf(abs(est / se), df)
    p_tost = max(stats.t.sf((est + dl) / se, df), stats.t.cdf((est - dl) / se, df))
    de, dse, DG, (dlo, dhi) = cl_stats(d, r.date.values)
    p_day = 2 * stats.t.sf(abs(de / dse), DG - 1)
    return dict(complex=cx, simple=sm, target=target, n=len(r), routes=G, days=DG, diff=est, se_route=se, ci_lo=lo, ci_hi=hi, p=p,
                p_tost=p_tost, day_ci_lo=dlo, day_ci_hi=dhi, p_day=p_day)


def verdict(t):
    dl = MARGIN[t.target]
    if t.p_holm < 0.05 and t['diff'] < -dl:
        return 'complex preferred (sig. and > margin)'
    if t.p_tost < 0.05:
        return 'equivalent within margin -> simpler'
    if t.p_holm < 0.05 and t['diff'] > 0:
        return 'simpler significantly better -> simpler'
    if t.p_holm < 0.05:
        return 'sig. but below margin -> simpler'
    return 'not significant -> simpler'


def family(r, models, label, folds=None):
    out = []
    for target in ['svc', 'late']:
        res = []
        for f, rr in ([(label, r)] if folds is None else [(f, r[r.fold == f]) for f in folds]):
            for j in range(len(models)):
                for i in range(j):
                    res.append(dict(level=label, fold=f, **compare(rr, models[j], models[i], target)))
        T = pd.DataFrame(res); T['p_holm'] = multipletests(T.p, method='holm')[1]
        T['p_day_holm'] = multipletests(T.p_day, method='holm')[1]
        T['verdict'] = T.apply(verdict, axis=1)
        T['day_sens_agrees'] = (T.p_day_holm < 0.05) == (T.p_holm < 0.05)
        out.append(T)
    return pd.concat(out, ignore_index=True)


L5 = LADDER[:6]
T = pd.concat([
    family(po, L5, 'pooled_7_origins'),                                   # primary for M0-M4
    family(po, L5, 'per_origin', folds=sorted(po.fold.unique())),
    family(R[R.set == 'original'], LADDER, 'pooled_2_original_folds'),    # primary for M5
    family(R[R.set == 'original'], LADDER, 'per_original_fold', folds=ORIG),
], ignore_index=True)
T['pair'] = T.complex + ' vs ' + T.simple
# origins where complex better (per pair, target)
po_t = T[T.level == 'per_origin'].assign(cx_better=lambda x: x['diff'] < 0).groupby(['pair', 'target']).cx_better.sum()
T['origins_complex_better_of_7'] = [po_t.get((p, tg), np.nan) if lv == 'pooled_7_origins' else np.nan
                                    for p, tg, lv in zip(T.pair, T.target, T.level)]
cols = ['level', 'fold', 'pair', 'target', 'n', 'routes', 'days', 'diff', 'ci_lo', 'ci_hi', 'p', 'p_holm', 'p_tost', 'verdict',
        'origins_complex_better_of_7', 'day_ci_lo', 'day_ci_hi', 'p_day', 'p_day_holm', 'day_sens_agrees']
T[cols].to_csv(os.path.join(OUT, 'pairwise_tests.csv'), index=False)


# ---------------------------------------------------------------- champion-challenger along the ladder
def ladder(T, level, models, target, fold=None):
    sub = T[(T.level == level) & (T.target == target)]
    if fold is not None:
        sub = sub[sub.fold == fold]
    champ, path = models[0], [models[0]]
    for c in models[1:]:
        row = sub[(sub.complex == c) & (sub.simple == champ)].iloc[0]
        if row.verdict.startswith('complex preferred'):
            champ = c; path.append(c)
        else:
            path.append(f'({c} rejected vs {champ}: {row.verdict.split(" ->")[0]})')
    return champ, path


dec = []
for target in ['svc', 'late']:
    c, p = ladder(T, 'pooled_7_origins', L5, target); dec.append(dict(scope='pooled 7 origins (M0-M4)', target=target, winner=c, path=' | '.join(p)))
    c, p = ladder(T, 'pooled_2_original_folds', LADDER, target); dec.append(dict(scope='pooled 2 original folds (M0-M5)', target=target, winner=c, path=' | '.join(p)))
    for f in ORIG:
        c, p = ladder(T, 'per_original_fold', LADDER, target, f); dec.append(dict(scope=f, target=target, winner=c, path=' | '.join(p)))
    for f in sorted(po.fold.unique()):
        c, p = ladder(T, 'per_origin', L5, target, f); dec.append(dict(scope=f, target=target, winner=c, path=' | '.join(p)))
D = pd.DataFrame(dec); D.to_csv(os.path.join(OUT, 'ladder_decisions.csv'), index=False)

pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30); pd.set_option('display.max_colwidth', 200)
print(M[M.fold.isin(ORIG)].round(4).to_string(index=False))
print(Mo.round(4).to_string(index=False))
print(T[T.level.isin(['pooled_7_origins', 'pooled_2_original_folds'])][cols[:15]].round(4).to_string(index=False))
print(D.to_string(index=False))
