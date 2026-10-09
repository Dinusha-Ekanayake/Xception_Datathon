"""Mixed-effects / Bayesian hierarchical models vs LightGBM for Task 1 (no simulator in any candidate, so the comparison
isolates the model family). Time-based windows (2 folds + 7 origins) and an unseen-outlet test.

Candidates
  GBM   : LightGBM, same settings as pipeline B's no-simulator models (service = mean(L1, L2); late = binary).
  LMM   : service: linear mixed model on log(service), random intercept per outlet (REML, statsmodels MixedLM);
          prediction = exp(fixed + BLUP) (median) and x smearing factor (mean).
  BHM   : late: Bayesian hierarchical logistic model, random intercepts for outlet and district
          (statsmodels BinomialBayesMixedGLM, variational Bayes, Normal priors); spline terms for slack and travel excess.
  LMM+GBM / BHM+GBM : equal-weight average of the two families (does the mixed model add information to GBM?).
"""
import sys, time, warnings
import numpy as np, pandas as pd, patsy, lightgbm as lgb
from statsmodels.regression.mixed_linear_model import MixedLM
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
from scipy import stats
warnings.filterwarnings('ignore')
sys.path.insert(0, sys.argv[1])                     # research/final_model
from final_model import data_io, features
from final_model.pipeline_b import CAT, NUM, LGB_PARAMS

OUT = sys.argv[3]
g = data_io.load_general(sys.argv[2]); t = data_io.load_task1(sys.argv[2])
X = features.build([('train', t['dtr'], t['ltr'])], g)
X = X[X.svc.notna() & (X.svc > 0)].copy()
X['lsvc'] = np.log(X.svc); X['bd'] = X.brand + '|' + X.dock_type
X['excess'] = X.exp_travel - X.planned_travel_duration_min
X['slack_c'] = X.slack_close.clip(-120, 240); X['cumx_c'] = X.cum_travel_excess.clip(-30, 120)

SVC_F = ('lsvc ~ C(bd) + C(dow) + lu + lv + lw + monsoon + is_payday + pay12 + is_holiday + festival_ramp + chilled + van'
         ' + seq + n_stops + days_deferred + C(district)')
LATE_F = ('late ~ bs(slack_c, df=5, lower_bound=-120, upper_bound=240) + bs(cumx_c, df=4, lower_bound=-30, upper_bound=120) + excess + cum_pwait + cum_allow + seq + n_stops + pdep + disruption_index'
          ' + spd_pl + C(brand) + chilled + van + monsoon + is_payday + pay12 + festival_ramp + days_deferred + lu + lv')


def ll(y, p):
    p = np.clip(p, 1e-4, 1 - 1e-4); return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def fit_gbm(tr):
    cats = {c: sorted(tr[c].dropna().unique()) for c in CAT}
    Z = tr[CAT + NUM].copy()
    for c in CAT: Z[c] = pd.Categorical(Z[c], categories=cats[c])
    p = dict(LGB_PARAMS, num_threads=4)
    m = [lgb.train(dict(p, objective=o), lgb.Dataset(Z, tr[y].values), r)
         for o, y, r in [('regression_l1', 'svc', 600), ('regression', 'svc', 600), ('binary', 'late', 500)]]
    def pred(d):
        Zd = d[CAT + NUM].copy()
        for c in CAT: Zd[c] = pd.Categorical(Zd[c], categories=cats[c])
        return 0.5 * (m[0].predict(Zd) + m[1].predict(Zd)), m[2].predict(Zd)
    return pred


def full_rank(Xf):
    """Keep the intercept, drop constant columns and columns linearly dependent on earlier ones (pivoted QR)."""
    keep = [c for c in Xf.columns if c == 'Intercept' or Xf[c].std() > 0]
    A = Xf[keep].values; q, r = np.linalg.qr(A)
    ok = np.abs(np.diag(r)) > 1e-8 * np.abs(np.diag(r)).max()
    return [c for c, k in zip(keep, ok) if k]


def fit_lmm(tr):
    y, Xf = patsy.dmatrices(SVC_F, tr, return_type='dataframe')
    cols = full_rank(Xf); info = Xf.design_info; Xf = Xf[cols]
    # exact random-intercept LMM: y_ij = x_ij b + u_j + e_ij, u ~ N(0, tau2), e ~ N(0, s2), lam = tau2/s2.
    # GLS via the Fuller-Battese transform; lam by maximum likelihood (profiled); u_j by BLUP.
    yv, A = y.values.ravel(), Xf.values; codes, uniq = pd.factorize(tr.outlet_id.values)
    nj = np.bincount(codes).astype(float); N = len(yv)
    ybar = np.bincount(codes, yv) / nj; Abar = np.vstack([np.bincount(codes, A[:, k]) / nj for k in range(A.shape[1])]).T

    def prof(loglam):
        lam = np.exp(loglam); th = 1 - 1 / np.sqrt(1 + nj * lam)
        ys = yv - th[codes] * ybar[codes]; As = A - th[codes][:, None] * Abar[codes]
        b = np.linalg.lstsq(As, ys, rcond=None)[0]; s2 = np.mean((ys - As @ b) ** 2)
        return -0.5 * N * np.log(s2) - 0.5 * np.log(1 + nj * lam).sum(), b, s2, lam
    grid = np.linspace(-12, 4, 33); best = max(grid, key=lambda v: prof(v)[0])
    lo_, hi_ = best - 0.5, best + 0.5
    for _ in range(40):                                           # golden-section refinement on log(lambda)
        m1, m2 = lo_ + 0.382 * (hi_ - lo_), lo_ + 0.618 * (hi_ - lo_)
        if prof(m1)[0] > prof(m2)[0]: hi_ = m2
        else: lo_ = m1
    _, fe, s2, lam = prof(0.5 * (lo_ + hi_))
    u = nj * lam / (1 + nj * lam) * (ybar - Abar @ fe)            # BLUP of each outlet's random intercept
    re = dict(zip(uniq, u))

    class _R: pass
    r = _R(); r.cov_re = pd.DataFrame([[lam * s2]]); r.scale = s2
    resid = y.values.ravel() - Xf.values @ fe - tr.outlet_id.map(re).values
    smear = np.mean(np.exp(resid))
    tau2 = float(r.cov_re.iloc[0, 0]); s2 = float(r.scale)
    def pred(d):
        Xd = patsy.build_design_matrices([info], d, return_type='dataframe')[0][cols]
        mu = Xd.values @ fe + d.outlet_id.map(re).fillna(0.0).values
        return np.exp(mu), np.exp(mu) * smear
    return pred, dict(tau=np.sqrt(tau2), sigma=np.sqrt(s2), k=s2 / tau2, smear=smear)


def fit_bhm(tr):
    y, Xf = patsy.dmatrices(LATE_F, tr, return_type='dataframe')
    cols = full_rank(Xf); info = Xf.design_info; Xf = Xf[cols]
    oc = pd.Categorical(tr.outlet_id); dc = pd.Categorical(tr.district)
    Zo = pd.get_dummies(oc).values.astype(float); Zd = pd.get_dummies(dc).values.astype(float)
    Z = np.hstack([Zo, Zd]); ident = np.r_[np.zeros(Zo.shape[1], int), np.ones(Zd.shape[1], int)]
    mu_, sd_ = Xf.mean(), Xf.std().replace(0, 1.0); mu_['Intercept'], sd_['Intercept'] = 0.0, 1.0   # standardise
    Xs = (Xf - mu_) / sd_
    mod = BinomialBayesMixedGLM(y.values.ravel(), Xs.values, Z, ident, vcp_p=1.0, fe_p=2.0)
    r0 = mod.fit_map()                                             # posterior mode, used as the VB starting point
    r = mod.fit_vb(mean=r0.params, minim_opts=dict(maxiter=2000))
    fe = r.fe_mean / sd_.values; fe[0] = r.fe_mean[0] - np.sum((r.fe_mean / sd_.values * mu_.values)[1:])   # back to raw scale
    vc = r.vc_mean
    print('   BHM converged: map', r0.optim_retvals.get('converged', '?') if hasattr(r0, 'optim_retvals') and r0.optim_retvals else '?', flush=True)
    ro = dict(zip(oc.categories, vc[:Zo.shape[1]])); rd = dict(zip(dc.categories, vc[Zo.shape[1]:]))
    def pred(d):
        Xd = patsy.build_design_matrices([info], d, return_type='dataframe')[0][cols]
        eta = Xd.values @ fe + d.outlet_id.map(ro).fillna(0.0).values + d.district.map(rd).fillna(0.0).values
        return 1 / (1 + np.exp(-eta))
    return pred, dict(sd_outlet=float(np.exp(r.vcp_mean[0])), sd_district=float(np.exp(r.vcp_mean[1])))


def paired(diff, groups, margin):
    gg = pd.Series(diff).groupby(groups).agg(['sum', 'count']); s, n = gg['sum'].values, gg['count'].values; G = len(n)
    est = s.sum() / n.sum(); u = s - est * n; se = np.sqrt(G / (G - 1) * (u ** 2).sum()) / n.sum()
    return est, est - 1.96 * se, est + 1.96 * se, 2 * stats.t.sf(abs(est / se), G - 1), \
        max(stats.t.sf((est + margin) / se, G - 1), stats.t.cdf((est - margin) / se, G - 1))


def run(tr, te, name):
    t0 = time.time(); gp = fit_gbm(tr); tg = time.time() - t0
    t0 = time.time(); lp, linfo = fit_lmm(tr); tl = time.time() - t0
    t0 = time.time(); bp, binfo = fit_bhm(tr); tb = time.time() - t0
    gs, gl = gp(te); lmed, lmean = lp(te); bl = bp(te)
    rows = pd.DataFrame({'window': name, 'route_id': te.route_id.values, 'y_svc': te.svc.values, 'y_late': te.late.values,
                         'GBM_svc': gs, 'LMM_svc_median': lmed, 'LMM_svc_mean': lmean, 'LMM+GBM_svc': 0.5 * (gs + lmean),
                         'GBM_late': gl, 'BHM_late': bl, 'BHM+GBM_late': 0.5 * (gl + bl)})
    print(f'{name}: n={len(te)} fit s GBM {tg:.0f} LMM {tl:.0f} BHM {tb:.0f} | LMM {linfo} | BHM {binfo}', flush=True)
    return rows


FOLDS = {'F_2025': ('2025-02-17', '2025-03-29'), 'F_2026': ('2026-01-01', '2026-02-14')}
ORIGINS = ['2024-10-01', '2025-01-01', '2025-04-07', '2025-06-02', '2025-08-04', '2025-10-06', '2025-12-01']
W = [(k, a, b) for k, (a, b) in FOLDS.items()] + \
    [(f'O_{o}', o, (pd.Timestamp(o) + pd.Timedelta(days=27)).strftime('%Y-%m-%d')) for o in ORIGINS]
import os
if os.environ.get('QUICK'):
    W = W[:1]
R = pd.concat([run(X[X.date < a], X[(X.date >= a) & (X.date <= b)], n) for n, a, b in W], ignore_index=True)

# unseen outlets: hold out 20% of outlets (stratified by brand), train < 2025-10-01, test 2025-10-01..2026-02-14
rng = np.random.default_rng(0); ob = X.drop_duplicates('outlet_id')[['outlet_id', 'brand']]
held = set(ob.groupby('brand').outlet_id.apply(lambda s: list(rng.choice(s, max(1, round(.2 * len(s))), replace=False))).sum())
if os.environ.get('QUICK'):
    raise SystemExit(R.groupby('window').apply(lambda D: pd.Series({c: (np.abs(D.y_svc-D[c]).mean() if 'svc' in c else ll(D.y_late, D[c]).mean()) for c in D.columns if c.endswith(('_svc','_late','median','mean')) and not c.startswith('y_')})).round(4).to_string())
tr = X[(X.date < '2025-10-01') & ~X.outlet_id.isin(held)]; te = X[(X.date >= '2025-10-01') & X.outlet_id.isin(held)]
C = run(tr, te, 'COLD_unseen_outlets')

def summarise(D, label):
    out = []
    for c in ['GBM_svc', 'LMM_svc_median', 'LMM_svc_mean', 'LMM+GBM_svc']:
        out.append(dict(scope=label, model=c, metric='svc_MAE', value=np.abs(D.y_svc - D[c]).mean(),
                        bias=(D.y_svc - D[c]).mean()))
    for c in ['GBM_late', 'BHM_late', 'BHM+GBM_late']:
        from sklearn.metrics import roc_auc_score
        out.append(dict(scope=label, model=c, metric='late_logloss', value=ll(D.y_late, D[c]).mean(),
                        bias=roc_auc_score(D.y_late, D[c])))
    return out

S = []
for w in R.window.unique(): S += summarise(R[R.window == w], w)
S += summarise(R[R.window.str.startswith('O_')], 'POOLED_7_origins'); S += summarise(C, 'COLD_unseen_outlets')
S = pd.DataFrame(S); S.to_csv(f'{OUT}/mixed_vs_gbm_metrics.csv', index=False)
pd.set_option('display.width', 220)
print(S.pivot_table(index='scope', columns='model', values='value').round(4).to_string())
T = []
for label, D in [('POOLED_7_origins', R[R.window.str.startswith('O_')]), ('FOLDS_2', R[R.window.str.startswith('F_')]),
                 ('COLD_unseen_outlets', C)]:
    for a, b, m, kind in [('LMM_svc_mean', 'GBM_svc', .10, 'svc'), ('LMM_svc_median', 'GBM_svc', .10, 'svc'),
                          ('LMM+GBM_svc', 'GBM_svc', .10, 'svc'), ('BHM_late', 'GBM_late', .003, 'late'),
                          ('BHM+GBM_late', 'GBM_late', .003, 'late')]:
        d = (np.abs(D.y_svc - D[a]) - np.abs(D.y_svc - D[b])) if kind == 'svc' else (ll(D.y_late, D[a]) - ll(D.y_late, D[b]))
        est, lo, hi, p, pt = paired(d.values, D.route_id.values, m)
        T.append(dict(scope=label, compare=f'{a} vs {b}', diff=est, ci_lo=lo, ci_hi=hi, p=p, p_tost=pt))
T = pd.DataFrame(T); T.to_csv(f'{OUT}/mixed_vs_gbm_tests.csv', index=False)
print(T.to_string(index=False, float_format=lambda v: f'{v:.4g}'))
