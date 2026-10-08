"""Re-run of the model changes that were examined and not adopted.

    python -m src.final_checks            # writes models/validation_final_checks.csv (22 minutes on the build laptop)

Acceptance rule, fixed before the runs: a Task 1 change is adopted only if it lowers the lateness log-loss and the
service MAE in both validation folds; a Task 2A change only if it lowers the pooled total WAPE and is better at 18 or
more of the 25 forecast origins. Nothing here writes to submissions/ or replaces a saved model.

Task 1 variants are measured on the simulator-LightGBM pipeline (B), refitted on the data before each fold exactly
as validate.py does; the reference row is that pipeline with the submitted settings. Recalibration is fitted on the
final-blend predictions of the first fold and scored on the second fold (the only direction that respects time).
Task 2A variants are measured on the 25-origin backtest against the submitted demand model.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, mean_absolute_error

from . import config as CFG, data, features_b, task1_b, task2a_demand as T2A
import validate

OUT = CFG.MODELS_DIR / 'validation_final_checks.csv'
LGB_VARIANTS = {'LightGBM: 15 leaves': dict(num_leaves=15), 'LightGBM: 63 leaves': dict(num_leaves=63),
                'LightGBM: learning rate 0.05, 60% of the rounds': dict(learning_rate=0.05, _rounds=0.6),
                'LightGBM: minimum 100 rows per leaf': dict(min_data_in_leaf=100)}


def _clip(p):
    return np.clip(p, 0.0005, 0.9995)


def task1_rows(log=print):
    g = data.load_general(); t = data.load_task1(); fests = features_b.festivals(g['calendar'])
    XB = features_b.build([('train', t['dtr'], t['ltr']), ('test', t['dte'], t['lte'])], g)
    cats = task1_b.categories(XB); outlets = sorted(XB.outlet_id.unique())
    base_train = task1_b._train
    rows = []

    def score(name, fold, va, svc, late):
        rows.append(dict(task='Task 1', change=name, fold=fold, late_logloss=log_loss(va.late.values, _clip(late)),
                         service_mae=mean_absolute_error(va.svc.values, svc)))

    for fold, (a, b) in validate.FOLDS.items():
        tr = XB[(XB.part == 'train') & (XB.date < a)]
        va = XB[(XB.part == 'train') & (XB.date >= a) & (XB.date <= b)]
        m = task1_b.fit(tr, cats, outlets, g, fests); p = task1_b.predict(m, va, n_sim=300)
        score('Reference: simulator-LightGBM pipeline (B), submitted settings', fold, va, p.svc.values, p.late.values)
        log(fold, 'reference done')

        m2 = task1_b.fit(tr, cats, outlets, g, fests, n_sim_train=1000); p2 = task1_b.predict(m2, va, n_sim=300)
        score('1,000 instead of 150 simulator paths for the training features', fold, va, p2.svc.values, p2.late.values)
        log(fold, 'simulator paths done')

        for name, over in LGB_VARIANTS.items():
            def variant(Z, y, obj, rounds, threads=2, _o=over):
                o = {k: v for k, v in _o.items() if not k.startswith('_')}
                p_ = dict(objective=obj, learning_rate=0.03, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.8,
                          bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=threads, seed=1,
                          cat_smooth=20); p_.update(o)
                return lgb.train(p_, lgb.Dataset(Z, y), int(round(rounds * _o.get('_rounds', 1.0))))
            task1_b._train = variant
            try:
                mv = task1_b.fit(tr, cats, outlets, g, fests); pv = task1_b.predict(mv, va, n_sim=300)
            finally:
                task1_b._train = base_train
            score(name, fold, va, pv.svc.values, pv.late.values)
            log(fold, name, 'done')

        # separate service models for Style and for Tech, on the same features as the pipeline's service models
        s_tr = m['sim'].run(tr, 150, seed=1); s_va = m['sim'].run(va, 300, seed=7)
        Ztr = task1_b.prep(tr, cats, s_tr); Zva = task1_b.prep(va, cats, s_va)
        svc = p.svc.values.copy()
        for brand in ['Style', 'Tech']:
            i, j = (tr.brand == brand).values, (va.brand == brand).values
            if i.sum() < 200 or j.sum() == 0:
                continue
            l1 = base_train(Ztr[i], tr.svc.values[i], 'regression_l1', 600); l2 = base_train(Ztr[i], tr.svc.values[i], 'regression', 600)
            svc[j] = 0.5 * (l1.predict(Zva[j]) + l2.predict(Zva[j]))
        score('Separate service-time models for Style and Tech', fold, va, svc, p.late.values)
        log(fold, 'brand models done')

    # recalibration of the final blend: fitted on fold 1, scored on fold 2
    r = pd.read_csv(CFG.MODELS_DIR / 'validation_task1_rows.csv')
    f1, f2 = [r[r.fold == f] for f in validate.FOLDS]
    logit = lambda q: np.log(_clip(q) / (1 - _clip(q)))
    platt = LogisticRegression(C=1e6).fit(logit(f1.final_late.values).reshape(-1, 1), f1.y_late.values)
    iso = IsotonicRegression(out_of_bounds='clip').fit(f1.final_late.values, f1.y_late.values)
    fold2 = list(validate.FOLDS)[1]
    for name, q in [('Reference: final blend, as submitted (fold 2 only)', f2.final_late.values),
                    (f'Platt recalibration of the final blend (slope {platt.coef_[0][0]:.3f})', platt.predict_proba(logit(f2.final_late.values).reshape(-1, 1))[:, 1]),
                    ('Isotonic recalibration of the final blend', iso.predict(f2.final_late.values))]:
        rows.append(dict(task='Task 1', change=name, fold=fold2, late_logloss=log_loss(f2.y_late.values, _clip(q)),
                         service_mae=np.nan))
    return pd.DataFrame(rows)


class _Linear:
    """Result wrapper with the three attributes DemandModel.fit reads: params, predict (linear predictor), resid."""
    def __init__(self, params, lin, resid):
        self.params, self._lin, self.resid = params, lin, resid

    def predict(self, X):
        return self._lin(X)


class _Shim:
    """Stands in for statsmodels.formula.api inside task2a_demand during one variant fit."""
    def __init__(self, mode):
        self.mode = mode

    def _weights(self, data):
        return np.power(0.5, (data.t_years.max() - data.t_years.values) / T2A.CHILLED_HALF_LIFE_YEARS)

    def ols(self, formula, data):
        if self.mode == 'weights_all':
            return self.wls(formula, data, self._weights(data))
        if self.mode == 'gamma':
            return self.wls(formula, data, None)
        return smf.ols(formula, data=data)

    def wls(self, formula, data, weights):
        shim = self

        class _Fit:
            def fit(_self):
                if shim.mode == 'gamma':
                    f = formula.replace('lv ~', 'order_volume_m3 ~', 1)
                    res = smf.glm(f, data=data, family=sm.families.Gamma(sm.families.links.Log()), var_weights=weights).fit()
                    return _Linear(res.params, lambda X: np.asarray(res.predict(X, which='linear')), np.zeros(len(data)))
                res = smf.wls(formula, data=data, weights=weights).fit()
                if shim.mode == 'weights_all':     # DemandModel averages exp(resid) without weights for these segments
                    smear = float(np.average(np.exp(res.resid), weights=weights))
                    return _Linear(res.params, lambda X: np.asarray(res.predict(X)), np.full(len(data), np.log(smear)))
                return res
        return _Fit()


def _backtest_variant(mode, hist, cal, outlets):
    """One 25-origin backtest of the demand model with one change switched on; module state is restored afterwards."""
    keep = dict(smf=T2A.smf, seg={k: list(v) for k, v in T2A.SEG_BASE.items()}, calf=T2A.calendar_features,
                pred=T2A.LinearPredictor.predict)
    try:
        if mode in ('gamma', 'weights_all'):
            T2A.smf = _Shim(mode)
        if mode == 'harmonics':
            def calf(cal_):
                c = keep['calf'](cal_); doy = c.dtm.dt.dayofyear
                c['s2'] = np.sin(4 * np.pi * doy / 365.25); c['c2'] = np.cos(4 * np.pi * doy / 365.25)
                return c
            T2A.calendar_features = calf
            for s in ['Fresh_ambient', 'Fresh_chilled']:
                T2A.SEG_BASE[s] = T2A.SEG_BASE[s] + ['s2', 'c2']
        if mode == 'outlet_trends':
            for s in T2A.SEGMENTS:
                T2A.SEG_BASE[s] = T2A.SEG_BASE[s] + ['C(outlet_id):t_years']

            def predict(self, X):
                out = np.zeros(len(X))
                for name, b in self.params.items():
                    if name == 'Intercept':
                        out += b; continue
                    term = np.ones(len(X))
                    for part in name.split(':'):
                        mt = self.PAT_CAT.match(part)
                        term = term * ((X[mt.group(1)].astype(str).values == mt.group(2)) if mt else X[part].values.astype(float))
                    out += b * term
                return out
            T2A.LinearPredictor.predict = predict
        return T2A.backtest(hist, cal, outlets, validate.ORIGINS_2A, validate.HORIZON_2A)
    finally:
        T2A.smf = keep['smf']; T2A.calendar_features = keep['calf']; T2A.LinearPredictor.predict = keep['pred']
        for k, v in keep['seg'].items():
            T2A.SEG_BASE[k] = v


def task2a_rows(log=print):
    g = data.load_general(); t = data.load_task1(); cal = g['calendar']
    hist = T2A.build_history(t['dtr'], t['dte'], g['outlets'])
    ref = pd.read_csv(CFG.MODELS_DIR / 'validation_task2a.csv')
    keys = ['origin', 'depot', 'brand', 'iso_year', 'iso_week']
    names = {'gamma': 'Gamma regression with log link instead of least squares on log volume',
             'outlet_trends': 'Outlet-specific trends', 'harmonics': 'Second annual harmonic for Fresh',
             'weights_all': 'Recency weights (half-life one year) on every segment'}

    def scores(d, tot, chl):
        fresh = d[d.brand == 'Fresh']
        return validate.wape(d.v, d[tot]), validate.wape(fresh.ch, fresh[chl])

    rows = []
    t0, c0 = scores(ref, 'final_total', 'final_chilled')
    rows.append(dict(task='Task 2A', change='Reference: submitted demand model', wape_total=t0, wape_chilled=c0,
                     origins_better_total=np.nan, origins_better_chilled=np.nan))
    for mode, name in names.items():
        f = _backtest_variant(mode, hist, cal, g['outlets']).rename(columns={'total': 'var_total', 'chilled': 'var_chilled'})
        d = ref.merge(f[keys + ['var_total', 'var_chilled']], on=keys, how='left').fillna({'var_total': 0.0, 'var_chilled': 0.0})
        tv, cv = scores(d, 'var_total', 'var_chilled')
        bt = bc = 0
        for _, o in d.groupby('origin'):
            a, b = scores(o, 'var_total', 'var_chilled'); a0, b0 = scores(o, 'final_total', 'final_chilled')
            bt += a < a0; bc += b < b0
        rows.append(dict(task='Task 2A', change=name, wape_total=tv, wape_chilled=cv, origins_better_total=int(bt),
                         origins_better_chilled=int(bc)))
        log(name, 'done')
    return pd.DataFrame(rows)


def run(log=print):
    out = pd.concat([task1_rows(log), task2a_rows(log)], ignore_index=True)
    out.to_csv(OUT, index=False)
    log('wrote', OUT.name)
    return out


if __name__ == '__main__':
    pd.set_option('display.width', 220); pd.set_option('display.max_colwidth', 80)
    print(run().round(5).to_string(index=False))
