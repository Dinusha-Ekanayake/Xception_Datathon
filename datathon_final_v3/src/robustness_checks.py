"""Robustness checks of the validation claims.

    python -m src.robustness_checks      # writes models/validation_robustness.csv and the extra-window validation files

None of these checks changes a model, a setting or a submission file. Each was specified before it was run and its
result is reported as obtained.

  1. Extra validation window. The final design (both pipelines, blend weights, features) is scored on a window that was
     not used for any model decision: 2025-08-18 to 2025-09-27. validate.validate_task1 is called unchanged.
  2. Simulation settings. validate.py predicts with 300 simulator paths, the submission with 1,000. One fitted
     simulator-LightGBM pipeline (B) is scored with both path counts and three seeds.
  3. Start-delay pool. The simulator draws start delays from all training routes, including the longer delays before
     festivals. Pipeline B is refitted with the pool restricted to routes with a festival ramp below 0.6.
  4. Simulator features in training. Pipeline B trains its tree models on simulator outputs for the legs the simulator
     was fitted on. The variant generates these features out of sample (four blocks of consecutive days).
  5. Coverage. Share of actual arrivals at or before the simulated 90th-percentile arrival; share of actual weekly
     volumes inside an 80% band estimated from earlier forecast origins.
  6. Task 2A constants chosen with the full history: Style peak-week indicators removed; other chilled-day thresholds.
  7. The two changes of final_checks that lowered both measures in both folds, as paired differences per leg.
"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, mean_absolute_error, roc_auc_score

from . import config as CFG, data, features_b, task1_b, task2a_demand as T2A
from .simulator import RouteSimulator, SpeedTable
import validate

OUT = CFG.MODELS_DIR / 'validation_robustness.csv'
EXTRA_WINDOW = {'F_extra_window_2025': ('2025-08-18', '2025-09-27')}
FESTIVAL_RAMP_LIMIT = 0.6
HILL_DISTRICTS = ['Badulla', 'Nuwara Eliya']
BAND_CALIBRATION_ORIGINS, BAND_EVALUATION_FROM = 10, 14     # evaluation origins start after the calibration windows end


def _clip(p):
    return np.clip(p, 0.0005, 0.9995)


def _scores(va, svc, late):
    return {'late_logloss': log_loss(va.late.values, _clip(late)), 'late_auc': roc_auc_score(va.late.values, late),
            'service_mae': mean_absolute_error(va.svc.values, svc)}


def extra_window(log=print):
    """Both pipelines and the blend on a window never used for a model decision, with validate.py unchanged."""
    keep_folds, keep_dir = validate.FOLDS, CFG.MODELS_DIR
    with tempfile.TemporaryDirectory() as tmp:
        try:
            validate.FOLDS, CFG.MODELS_DIR = EXTRA_WINDOW, Path(tmp)
            validate.validate_task1()
            summary = pd.read_csv(Path(tmp) / 'validation_task1.csv'); rows = pd.read_csv(Path(tmp) / 'validation_task1_rows.csv')
        finally:
            validate.FOLDS, CFG.MODELS_DIR = keep_folds, keep_dir
    summary.to_csv(CFG.MODELS_DIR / 'validation_task1_extra_window.csv', index=False)
    rows.to_csv(CFG.MODELS_DIR / 'validation_task1_extra_window_rows.csv', index=False)
    log('extra window done')
    return summary


def _fit_crossfit(tr, cats, outlets, g, fests, blocks=4):
    """task1_b.fit with the training simulator features generated out of sample, by blocks of consecutive days."""
    sim = RouteSimulator(outlets, fests, SpeedTable(g['traffic_speed'])).fit(tr)
    parts = []
    for days in np.array_split(np.sort(tr.date.unique()), blocks):
        held = tr.date.isin(days)
        sim_k = RouteSimulator(outlets, fests, SpeedTable(g['traffic_speed'])).fit(tr[~held])
        parts.append(sim_k.run(tr[held], 150, seed=1))
    s_tr = pd.concat(parts).loc[tr.index]
    Zs = task1_b.prep(tr, cats, s_tr); Z = task1_b.prep(tr, cats)
    return dict(sim=sim, cats=cats, svc_l1=task1_b._train(Zs, tr.svc.values, 'regression_l1', 600),
                svc_l2=task1_b._train(Zs, tr.svc.values, 'regression', 600),
                late_direct=task1_b._train(Z, tr.late.values, 'binary', 500), late_hybrid=task1_b._train(Zs, tr.late.values, 'binary', 500))


def task1_rows(log=print):
    g = data.load_general(); t = data.load_task1(); fests = features_b.festivals(g['calendar'])
    XB = features_b.build([('train', t['dtr'], t['ltr']), ('test', t['dte'], t['lte'])], g)
    cats = task1_b.categories(XB); outlets = sorted(XB.outlet_id.unique())
    rows = []

    def add(check, case, fold, measures):
        rows.extend(dict(check=check, case=case, fold=fold, measure=k, value=float(v)) for k, v in measures.items())

    base_fit = RouteSimulator.fit
    for fold, (a, b) in validate.FOLDS.items():
        tr = XB[(XB.part == 'train') & (XB.date < a)]
        va = XB[(XB.part == 'train') & (XB.date >= a) & (XB.date <= b)]
        m = task1_b.fit(tr, cats, outlets, g, fests)
        ref = task1_b.predict(m, va, n_sim=300)
        add('reference', 'Simulator-LightGBM pipeline (B), as validated (300 paths, seed 7)', fold, _scores(va, ref.svc.values, ref.late.values))
        log(fold, 'reference done')

        # 2. simulation settings: same fitted models, different numbers of paths and seeds
        base = task1_b.predict(m, va, n_sim=1000, seed=7)
        for n_sim in (300, 1000):
            for seed in (7, 11, 23):
                p = base if (n_sim, seed) == (1000, 7) else task1_b.predict(m, va, n_sim=n_sim, seed=seed)
                d = np.abs(p.late.values - base.late.values)
                add('simulation settings', f'{n_sim:,} paths, seed {seed}', fold,
                    {**_scores(va, p.svc.values, p.late.values), 'mean_abs_prob_diff': d.mean(), 'max_abs_prob_diff': d.max(),
                     'max_abs_service_diff': np.abs(p.svc.values - base.svc.values).max()})
        log(fold, 'simulation settings done')

        # 3. start-delay pool without the routes that run before a festival
        def fit_without_festival_delays(self, frame):
            base_fit(self, frame)
            first = frame[(frame.seq == 0) & (frame.festival_ramp < FESTIVAL_RAMP_LIMIT)]
            self.dd = (first.actual_depart_time_m - first.pdep).values
            return self
        RouteSimulator.fit = fit_without_festival_delays
        try:
            m3 = task1_b.fit(tr, cats, outlets, g, fests); p3 = task1_b.predict(m3, va, n_sim=300)
        finally:
            RouteSimulator.fit = base_fit
        first_tr = tr[tr.seq == 0]
        add('start-delay pool', 'Pool without routes at a festival ramp of 0.6 or more', fold,
            {**_scores(va, p3.svc.values, p3.late.values), 'mean_abs_prob_diff': np.abs(p3.late.values - ref.late.values).mean(),
             'max_abs_prob_diff': np.abs(p3.late.values - ref.late.values).max(),
             'pool_mean_all': (first_tr.actual_depart_time_m - first_tr.pdep).mean(), 'pool_mean_restricted': m3['sim'].dd.mean(),
             'share_routes_removed': (first_tr.festival_ramp >= FESTIVAL_RAMP_LIMIT).mean(),
             'validation_legs_at_festival_ramp': (va.festival_ramp >= FESTIVAL_RAMP_LIMIT).mean()})
        log(fold, 'start-delay pool done')

        # 4. simulator features for the training legs generated out of sample
        m4 = _fit_crossfit(tr, cats, outlets, g, fests); p4 = task1_b.predict(m4, va, n_sim=300)
        add('simulator features in training', 'Training features generated out of sample (4 blocks of days)', fold, _scores(va, p4.svc.values, p4.late.values))
        log(fold, 'cross-fitted features done')

        # 5a. coverage of the simulated 90th-percentile arrival time
        s = m['sim'].run(va, 1000, seed=7)
        covered = va.arrival_time_m.values <= s.arr_sim_q90.values
        groups = {'all validation legs': np.ones(len(va), bool), 'hill districts (Badulla, Nuwara Eliya)': va.district.isin(HILL_DISTRICTS).values,
                  'other districts': ~va.district.isin(HILL_DISTRICTS).values, 'first stop': (va.seq == 0).values,
                  'second and third stop': va.seq.isin([1, 2]).values, 'fourth stop and later': (va.seq >= 3).values}
        for name, mask in groups.items():
            add('arrival bound coverage', name, fold, {'coverage_q90': covered[mask].mean(), 'legs': mask.sum()})
        log(fold, 'arrival coverage done')
    return pd.DataFrame(rows)


def paired_variant_rows(log=print):
    """7. The two changes of final_checks that lowered both measures in both folds, as paired differences per leg
    against the reference pipeline, with a 95% interval from standard errors clustered by day."""
    import statsmodels.api as sm
    g = data.load_general(); t = data.load_task1(); fests = features_b.festivals(g['calendar'])
    XB = features_b.build([('train', t['dtr'], t['ltr']), ('test', t['dte'], t['lte'])], g)
    cats = task1_b.categories(XB); outlets = sorted(XB.outlet_id.unique())
    base_train = task1_b._train
    nll = lambda y, q: -(y * np.log(_clip(q)) + (1 - y) * np.log(1 - _clip(q)))

    def faster_rate(Z, y, obj, rounds, threads=2):
        import lightgbm as lgb
        p = dict(objective=obj, learning_rate=0.05, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8,
                 bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=threads, seed=1, cat_smooth=20)
        return lgb.train(p, lgb.Dataset(Z, y), int(round(rounds * 0.6)))

    rows = []
    for fold, (a, b) in validate.FOLDS.items():
        tr = XB[(XB.part == 'train') & (XB.date < a)]
        va = XB[(XB.part == 'train') & (XB.date >= a) & (XB.date <= b)]
        ref = task1_b.predict(task1_b.fit(tr, cats, outlets, g, fests), va, n_sim=300)
        variants = {'1,000 instead of 150 simulator paths for the training features': lambda: task1_b.fit(tr, cats, outlets, g, fests, n_sim_train=1000)}
        task1_b._train = faster_rate
        try:
            p_rate = task1_b.predict(task1_b.fit(tr, cats, outlets, g, fests), va, n_sim=300)
        finally:
            task1_b._train = base_train
        preds = {'LightGBM: learning rate 0.05, 60% of the rounds': p_rate}
        for name, make in variants.items():
            preds[name] = task1_b.predict(make(), va, n_sim=300)
        y, s = va.late.values, va.svc.values
        days = pd.factorize(va.date)[0]
        for name, p in preds.items():
            for measure, d in [('late_logloss_diff', nll(y, p.late.values) - nll(y, ref.late.values)),
                               ('service_abs_error_diff', np.abs(p.svc.values - s) - np.abs(ref.svc.values - s))]:
                f = sm.OLS(d, np.ones(len(d))).fit(cov_type='cluster', cov_kwds={'groups': days})
                lo, hi = f.conf_int()[0]
                for k, v in {measure: f.params[0], measure + '_low': lo, measure + '_high': hi}.items():
                    rows.append(dict(check='paired difference of the two passing changes', case=name, fold=fold, measure=k, value=float(v)))
        log(fold, 'paired differences done')
    return pd.DataFrame(rows)


def demand_band_rows():
    """80% band (10th to 90th percentile of actual / forecast per series) from the first origins, checked on later origins."""
    r = pd.read_csv(CFG.MODELS_DIR / 'validation_task2a.csv')
    origins = sorted(r.origin.unique())
    cal, ev = r[r.origin.isin(origins[:BAND_CALIBRATION_ORIGINS])], r[r.origin.isin(origins[BAND_EVALUATION_FROM:])]
    assert pd.Timestamp(origins[BAND_EVALUATION_FROM]) >= pd.Timestamp(origins[BAND_CALIBRATION_ORIGINS - 1]) + pd.Timedelta(weeks=validate.HORIZON_2A)
    band = cal.assign(ratio=cal.v / cal.final_total).groupby(['depot', 'brand']).ratio.quantile([0.1, 0.9]).unstack()
    ev = ev.merge(band.rename(columns={0.1: 'lo', 0.9: 'hi'}).reset_index(), on=['depot', 'brand'])
    inside = (ev.v >= ev.lo * ev.final_total) & (ev.v <= ev.hi * ev.final_total)
    rows = [dict(check='demand band coverage', case='all series', fold='backtest', measure='coverage_80', value=float(inside.mean())),
            dict(check='demand band coverage', case='all series', fold='backtest', measure='rows', value=float(len(ev)))]
    for brand, q in ev.assign(inside=inside).groupby('brand'):
        rows.append(dict(check='demand band coverage', case=brand, fold='backtest', measure='coverage_80', value=float(q.inside.mean())))
        rows.append(dict(check='demand band coverage', case=brand, fold='backtest', measure='rows', value=float(len(q))))
    return pd.DataFrame(rows)


def task2a_rows(log=print):
    g = data.load_general(); t = data.load_task1()
    hist = T2A.build_history(t['dtr'], t['dte'], g['outlets'])
    ref = pd.read_csv(CFG.MODELS_DIR / 'validation_task2a.csv')
    keys = ['origin', 'depot', 'brand', 'iso_year', 'iso_week']
    rows = []

    def add(case, d, col_total, col_chilled):
        fresh, style = d[d.brand == 'Fresh'], d[d.brand == 'Style']
        for k, v in {'wape_total': validate.wape(d.v, d[col_total]), 'wape_chilled': validate.wape(fresh.ch, fresh[col_chilled]),
                     'wape_style': validate.wape(style.v, style[col_total])}.items():
            rows.append(dict(check='task 2a constants', case=case, fold='backtest', measure=k, value=float(v)))

    add('Submitted demand model', ref, 'final_total', 'final_chilled')

    def variant(case):
        f = T2A.backtest(hist, g['calendar'], g['outlets'], validate.ORIGINS_2A, validate.HORIZON_2A).rename(columns={'total': 'var_total', 'chilled': 'var_chilled'})
        d = ref.merge(f[keys + ['var_total', 'var_chilled']], on=keys, how='left').fillna({'var_total': 0.0, 'var_chilled': 0.0})
        add(case, d, 'var_total', 'var_chilled'); log(case, 'done')

    keep_style, keep_min = list(T2A.SEG_BASE['Style']), T2A.MIN_CHILLED_DAY_COUNT
    try:
        T2A.SEG_BASE['Style'] = [x for x in keep_style if not x.startswith('sw')]
        variant('Without the Style peak-week indicators')
        T2A.SEG_BASE['Style'] = keep_style
        for k in (2, 10, 20):
            T2A.MIN_CHILLED_DAY_COUNT = k
            variant(f'Chilled-day threshold {k} instead of {keep_min}')
    finally:
        T2A.SEG_BASE['Style'], T2A.MIN_CHILLED_DAY_COUNT = keep_style, keep_min
    return pd.DataFrame(rows)


def run(log=print):
    parts = [task1_rows(log), demand_band_rows(), task2a_rows(log), paired_variant_rows(log)]
    out = pd.concat(parts, ignore_index=True)
    out.to_csv(OUT, index=False)
    log('wrote', OUT.name)
    summary = extra_window(log)
    return out, summary


if __name__ == '__main__':
    pd.set_option('display.width', 220); pd.set_option('display.max_colwidth', 90); pd.set_option('display.max_rows', 300)
    out, summary = run()
    print(out.round(5).to_string(index=False))
    print(summary.round(4).to_string(index=False))
