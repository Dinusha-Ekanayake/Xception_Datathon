"""Task 2A model selection (v5): data loading and cleaning, candidate models, leakage guards, scores and tests.

Every candidate is fitted at a forecast origin (a Monday) on information dated before that origin only, and forecasts
the following ISO weeks from calendar.csv, which is known in advance. Nothing saved by an earlier version is read.

Evaluation design (fixed before any model is fitted):
  SELECTION  origins 1 to 15 of 2025   all tuning and the choice of model
  GAP        origins 16 to 19          not scored for any decision: their windows overlap both sides
  TEST       origins 20 to 25          scored once, after the choice; they start after the selection windows end
  UNTOUCHED  origin 2026-02-16, 6 weeks: the most recent weeks with known orders, kept out of every earlier step
"""
import os
import time
import warnings
from contextlib import contextmanager
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.forecasting.theta import ThetaModel
from statsmodels.tsa.holtwinters import ExponentialSmoothing

import task2a_benchmark as BENCH
import task2a_demand as T2A

warnings.filterwarnings('ignore')

HORIZON = 10
ORIGINS = [d.strftime('%Y-%m-%d') for d in pd.date_range('2025-01-06', '2025-12-08', freq='14D')]
SELECTION, GAP, TEST = ORIGINS[:15], ORIGINS[15:19], ORIGINS[19:]
UNTOUCHED_ORIGIN, UNTOUCHED_WEEKS = '2026-02-16', 6
KEYS = ['depot', 'brand', 'iso_year', 'iso_week']
HALF_LIFE_GRID = (None, 2.0, 1.0, 0.5)          # years; None = every order weighted equally
STYLE_PEAK_RATIO = 1.3                           # a Style peak week: volume per operating day above 1.3 x the year's median
CHILLED_DAY_SHARE = 0.5                          # a chilled weekday: ordered on more than half of that weekday's operating days
WEEKLY_X = ['max_ramp', 'mean_ramp', 'pay_share', 'monsoon_share']
LGB_FEATS = ['op_days', 'max_ramp', 'mean_ramp', 'payday_days', 'monsoon_days', 'widx', 'iso_week', 'is_peliyagoda']
LGB_BASE = dict(objective='regression', learning_rate=0.05, feature_fraction=0.9, lambda_l2=1.0, verbose=-1, num_threads=2, seed=1)
# settings tried on the selection origins (weekly model: about 100 to 160 rows per brand; order model: about 40,000 to 70,000 orders)
LGB_WEEKLY_GRID = [dict(num_leaves=3, min_data_in_leaf=10, rounds=100), dict(num_leaves=3, min_data_in_leaf=10, rounds=300),
                   dict(num_leaves=7, min_data_in_leaf=10, rounds=100), dict(num_leaves=7, min_data_in_leaf=5, rounds=300)]
LGB_ORDER_GRID = [dict(num_leaves=15, min_data_in_leaf=40, rounds=300), dict(num_leaves=63, min_data_in_leaf=20, rounds=300)]
LGB_ORDER_FEATS = ['outlet_code', 'chilled', 'brand_code', 'dow', 'iso_week', 't_years', 'pay0', 'pay12', 'monsoon', 's1', 'c1'] + ['ramp_' + f for f in T2A.FESTS]
ARIMA_ORDERS = [(0, 0, 0), (1, 0, 0), (1, 0, 1)]      # error structure chosen by AIC inside each training window
DAILY_NUM = ['t_years', 'pay0', 'pay12', 'monsoon', 's1', 'c1']

# key: (name, family, what the model is given)
MODELS = {
    'recent8': ('Mean of the last 8 weeks', 'Baseline', 'weekly totals, operating days'),
    'last_year': ('Same week of the previous year', 'Baseline', 'weekly totals, operating days'),
    'ets': ('Damped exponential smoothing', 'Time series', 'weekly totals, operating days'),
    'theta': ('Theta method', 'Time series', 'weekly totals, operating days'),
    'regarima': ('Regression with ARMA errors', 'Time series', 'weekly totals, weekly calendar features'),
    'weekly_ols': ('Weekly calendar regression', 'Statistical regression', 'weekly totals, weekly calendar features'),
    'daily_glm': ('Daily calendar regression per depot and brand', 'Statistical regression', 'daily totals, daily calendar'),
    'lgbm': ('LightGBM on weekly calendar features', 'Machine learning', 'weekly totals, weekly calendar features'),
    'bu_lgbm': ('Bottom-up order LightGBM', 'Machine learning', 'single orders, daily calendar'),
    'bench': ('Simple schedule model', 'Bottom-up', 'single orders, daily calendar'),
    'bu_fixed': ('Bottom-up order regression, hand-set constants (earlier draft)', 'Bottom-up', 'single orders, daily calendar'),
    'bu_strict': ('Bottom-up order regression', 'Bottom-up', 'single orders, daily calendar'),
}
WEEKLY_MODELS = ['recent8', 'last_year', 'ets', 'theta', 'regarima', 'weekly_ols', 'lgbm']
EXTRA = ['iso_year', 'iso_week', 'dow', 'is_operating']      # calendar columns added to the cleaned history for convenience


def core(h):
    """The cleaned history without the calendar columns, as the model code expects it."""
    return h.drop(columns=EXTRA, errors='ignore')


# ---------------------------------------------------------------------------------------------- data
def data_dir() -> Path:
    here = Path(__file__).resolve().parent
    for p in ([Path(os.environ['DATA_DIR'])] if os.environ.get('DATA_DIR') else [here / 'data', here.parent / 'data']):
        if (p / 'General Data' / 'calendar.csv').exists():
            return p
    raise FileNotFoundError('Raw data not found. Set DATA_DIR to the folder that holds "General Data", "Training Data" and "Test Data".')


def load_raw():
    d = data_dir()
    cal = pd.read_csv(d / 'General Data' / 'calendar.csv')
    assert (pd.to_datetime(cal.date).diff().dropna().dt.days == 1).all(), 'calendar.csv must hold one row per consecutive date'
    pay = cal.is_payday
    cal['pay12'] = ((pay.shift(1, fill_value=0) == 1) | (pay.shift(2, fill_value=0) == 1)).astype(int)   # the two days after a payday
    return dict(dtr=pd.read_csv(d / 'Training Data' / 'deliveries_train.csv'), dte=pd.read_csv(d / 'Test Data' / 'task1_test_inputs.csv'),
                outlets=pd.read_csv(d / 'General Data' / 'outlets.csv'), cal=cal, rows=pd.read_csv(d / 'Test Data' / 'task2a_test_inputs.csv'))


def clean_history(raw) -> pd.DataFrame:
    """Every order once (booklet rule), with the ISO week of its order date. Never-run orders of the test period, which
    are absent from the test file, are inferred from gaps in the order numbers and carry no volume."""
    h = T2A.build_history(raw['dtr'], raw['dte'], raw['outlets'])
    h = h.merge(raw['cal'][['date', 'iso_year', 'iso_week', 'dow', 'is_operating']], left_on='order_date', right_on='date', how='left').drop(columns='date')
    return h.sort_values(['order_date', 'delivery_id']).reset_index(drop=True)


def weekly_tables(hist, cal):
    """wk: one row per ISO week with features known in advance. grid: wk x 6 series with the actual total (v) and
    chilled (ch) volume of orders with a known volume."""
    c = cal.assign(win=((cal.is_payday == 1) | (cal.pay12 == 1)).astype(int))
    wk = c.groupby(['iso_year', 'iso_week']).agg(week_start=('date', 'min'), op_days=('is_operating', 'sum'), max_ramp=('festival_ramp', 'max'),
                                                 mean_ramp=('festival_ramp', 'mean'), payday_days=('win', 'sum'),
                                                 monsoon_days=('monsoon', 'sum')).reset_index().sort_values('week_start').reset_index(drop=True)
    wk['widx'] = np.arange(len(wk))
    wk['pay_share'], wk['monsoon_share'], wk['t'] = wk.payday_days / 7, wk.monsoon_days / 7, wk.widx / 52.18
    doy = pd.to_datetime(wk.week_start).dt.dayofyear
    wk['s1'], wk['c1'] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    act = T2A.weekly_actuals(core(hist), cal)
    series = act[['depot', 'brand']].drop_duplicates().sort_values(['depot', 'brand'])
    grid = wk.merge(series, how='cross').merge(act, on=KEYS, how='left').fillna({'v': 0.0, 'ch': 0.0, 'n': 0})
    grid['is_peliyagoda'] = (grid.depot == 'Peliyagoda').astype(int)
    return wk, grid


def prepare(raw, hist):
    wk, grid = weekly_tables(hist, raw['cal'])
    o = BENCH.orders_history(raw['dtr'], raw['dte'])
    c, wk_b, fests = BENCH.calendar_features(raw['cal'])
    return dict(hist=hist, cal=raw['cal'], outlets=raw['outlets'], wk=wk, grid=grid, daily=daily_panel(hist, raw['cal']),
                bench=dict(daily=BENCH.daily_panel(o, c), W=BENCH.weekly_actuals(o, c), c=c, wk=wk_b, fests=fests))


def daily_panel(hist, cal):
    """Operating days x 6 series with the total (v) and chilled (ch) volume of the day and the daily calendar features."""
    h = core(hist[hist.order_volume_m3.notna()]).copy()
    h['ch'] = np.where(h.temp_requirement == 'chilled', h.order_volume_m3, 0.0)
    d = h.groupby(['order_date', 'depot', 'brand']).agg(v=('order_volume_m3', 'sum'), ch=('ch', 'sum')).reset_index().rename(columns={'order_date': 'date'})
    C = T2A.calendar_features(cal); C = C[C.is_operating == 1]
    series = d[['depot', 'brand']].drop_duplicates()
    return C.merge(series, how='cross').merge(d, on=['date', 'depot', 'brand'], how='left').fillna({'v': 0.0, 'ch': 0.0})


# ---------------------------------------------------------------------------------------------- weekly candidates
def _ols_fit_predict(past, target, y):
    """log(volume per operating day) = trend + annual cycle + weekly calendar features, one regression per series."""
    out = np.zeros(len(target)); cols = ['t', 's1', 'c1'] + WEEKLY_X; n_par = 0
    for (d, b), h in past.groupby(['depot', 'brand']):
        sel = ((target.depot == d) & (target.brand == b)).values
        h = h[(h.op_days > 0) & (h[y] > 0)]
        if not sel.any() or len(h) < 20:
            continue
        A = np.column_stack([np.ones(len(h)), h[cols].values]); z = np.log(h[y].values / h.op_days.values)
        beta, *_ = np.linalg.lstsq(A, z, rcond=None)
        smear = float(np.exp(z - A @ beta).mean())                                    # Duan smearing
        f = target[sel]
        out[sel] = np.exp(np.column_stack([np.ones(len(f)), f[cols].values]) @ beta) * smear * f.op_days.values
        n_par += len(beta)
    return out, n_par


def _lgbm_fit_predict(past, target, y, cfg=None):
    """Gradient boosted trees on weekly calendar features, one model per brand, on volume per operating day like the
    other weekly candidates."""
    cfg = dict(LGB_WEEKLY_GRID[0] if cfg is None else cfg); rounds = cfg.pop('rounds')
    out = np.zeros(len(target))
    for b, h in past.groupby('brand'):
        sel = (target.brand == b).values
        h = h[h.op_days > 0]
        if sel.any() and h[y].sum() > 0:
            booster = lgb.train({**LGB_BASE, **cfg}, lgb.Dataset(h[LGB_FEATS], h[y] / h.op_days), rounds)
            out[sel] = booster.predict(target.loc[sel, LGB_FEATS]) * target.loc[sel, 'op_days'].values
    return np.clip(out, 0, None)


def _arima_forecast(per, X, Xf, steps, diag):
    """Regression on weekly calendar features with ARMA errors; the error structure with the lowest AIC is used."""
    best = None
    for order in ARIMA_ORDERS:
        try:
            r = ARIMA(per, exog=X, order=order, trend='ct').fit()
        except Exception:
            continue
        converged = bool(getattr(r, 'mle_retvals', None) is None or r.mle_retvals.get('converged', True))
        if best is None or r.aic < best[0]:
            best = (r.aic, order, r, converged)
    diag['arima_fits'] = diag.get('arima_fits', 0) + 1
    diag['arima_not_converged'] = diag.get('arima_not_converged', 0) + (0 if best[3] else 1)
    diag[f'arima_order_{best[1]}'] = diag.get(f'arima_order_{best[1]}', 0) + 1
    return np.asarray(best[2].forecast(steps, exog=Xf))


def weekly_forecasts(past, fut, y, clock=None, lgb_cfg=None, diag=None):
    """All weekly candidates for the rows of fut (the forecast weeks of every series), fitted on past only."""
    clock = {} if clock is None else clock
    diag = {} if diag is None else diag
    P = {k: np.zeros(len(fut)) for k in WEEKLY_MODELS}

    def timed(key, fn):
        t0 = time.perf_counter(); r = fn(); clock[key] = clock.get(key, 0.0) + time.perf_counter() - t0
        return r

    for (d, b), h in past.groupby(['depot', 'brand']):
        sel = ((fut.depot == d) & (fut.brand == b)).values
        if not sel.any() or h[y].sum() == 0:
            continue
        h, f = h.sort_values('widx'), fut[sel].sort_values('widx')
        assert (np.diff(f.widx.values) == 1).all() and f.widx.min() == h.widx.max() + 1, 'forecast weeks must follow the history without a gap'
        hh = h[h.op_days > 0]
        per, op_f, steps = (hh[y] / hh.op_days).values, f.op_days.values, len(f)
        P['recent8'][sel] = timed('recent8', lambda: per[-8:].mean() * op_f)
        ly = h.assign(per=np.where(h.op_days > 0, h[y] / h.op_days.where(h.op_days > 0, 1), np.nan)).set_index('widx').per
        P['last_year'][sel] = timed('last_year', lambda: np.nan_to_num(ly.reindex(f.widx.values - 52).values, nan=per[-8:].mean()) * op_f)
        P['ets'][sel] = timed('ets', lambda: np.asarray(ExponentialSmoothing(per, trend='add', damped_trend=True).fit().forecast(steps)) * op_f)
        P['theta'][sel] = timed('theta', lambda: np.asarray(ThetaModel(per, period=1, deseasonalize=False).fit().forecast(steps)) * op_f)
        P['regarima'][sel] = timed('regarima', lambda: _arima_forecast(per, hh[WEEKLY_X].values, f[WEEKLY_X].values, steps, diag) * op_f)
    P['weekly_ols'] = timed('weekly_ols', lambda: _ols_fit_predict(past, fut, y)[0])
    P['lgbm'] = timed('lgbm', lambda: _lgbm_fit_predict(past, fut, y, lgb_cfg))
    return {k: np.clip(v, 0, None) for k, v in P.items()}


# ---------------------------------------------------------------------------------------------- bottom-up candidates
def style_peak_weeks(train, cal, origin):
    """ISO weeks in which Style volume per operating day exceeded STYLE_PEAK_RATIO x the year's median in every complete
    calendar year before the origin."""
    years = [y for y in sorted(train.iso_year.unique()) if y < pd.Timestamp(origin).year]
    s = train[(train.brand == 'Style') & train.order_volume_m3.notna()].groupby(['iso_year', 'iso_week']).order_volume_m3.sum()
    op = cal.groupby(['iso_year', 'iso_week']).is_operating.sum()
    peaks = None
    for yr in years:
        r = (s[yr] / op[yr].reindex(s[yr].index)).replace([np.inf, -np.inf], np.nan).dropna()
        hit = set(r[r > STYLE_PEAK_RATIO * r.median()].index)
        peaks = hit if peaks is None else peaks & hit
    return tuple(sorted(int(w) for w in (peaks or ())))


def chilled_days(train, cal):
    """Per Fresh outlet: the weekdays on which it ordered chilled goods on more than CHILLED_DAY_SHARE of the operating days."""
    d0, d1 = train.order_date.min(), train.order_date.max()
    n_op = cal[(cal.is_operating == 1) & cal.date.between(d0, d1)].groupby('dow').size()
    fc = train[(train.brand == 'Fresh') & (train.temp_requirement == 'chilled')]
    days = fc.groupby(['outlet_id', 'dow']).order_date.nunique()
    share = days / days.index.get_level_values('dow').map(n_op).values
    out = {}
    for (o, w), s in share.items():
        if s > CHILLED_DAY_SHARE:
            out.setdefault(str(o), []).append(int(w))
    return out


@contextmanager
def _constants(peaks=None, half_life='keep'):
    keep = (T2A.STYLE_PEAK_WEEKS, list(T2A.SEG_BASE['Style']), T2A.CHILLED_HALF_LIFE_YEARS)
    try:
        if peaks is not None:
            T2A.STYLE_PEAK_WEEKS = tuple(peaks)
            T2A.SEG_BASE['Style'] = [x for x in keep[1] if not x.startswith('sw')] + [f'sw{w}' for w in peaks]
        if half_life != 'keep':
            T2A.CHILLED_HALF_LIFE_YEARS = 1e9 if half_life is None else float(half_life)
        yield
    finally:
        T2A.STYLE_PEAK_WEEKS, T2A.SEG_BASE['Style'], T2A.CHILLED_HALF_LIFE_YEARS = keep[0], keep[1], keep[2]


def bottom_up(D, origin, weeks, strict, half_life=1.0, dates=None, return_model=False):
    """Order schedule x expected volume per order, fitted on orders dated before the origin. strict = the three constants
    of the model are computed from the training data (and half_life is the value passed in); otherwise the hand-set constants of the earlier draft."""
    start = pd.Timestamp(origin).strftime('%Y-%m-%d')
    end = (pd.Timestamp(origin) + pd.Timedelta(days=7 * weeks - 1)).strftime('%Y-%m-%d')
    train = D['hist'][D['hist'].order_date < start]
    assert train.order_date.max() < start, 'time cut violated'
    peaks = style_peak_weeks(train, D['cal'], origin) if strict else None
    with _constants(peaks, half_life if strict else 'keep'):
        m = T2A.DemandModel().fit(core(train), D['cal'], D['outlets'])
        if strict:
            m.chilled_days = chilled_days(train, D['cal'])
        cal = D['cal']
        f = m.weekly_for_dates(cal[(cal.date >= start) & (cal.date <= end)] if dates is None else dates, cal, D['outlets'])
    m.n_parameters = sum(len(p.params) for p in m.models.values()) + len(m.tech_rate) + sum(len(v) for v in m.chilled_days.values()) + len(m.style_day)
    m.style_peaks = peaks
    return (f, m) if return_model else f


def lgbm_weekly(D, origin, weeks, cfg):
    """The weekly LightGBM candidate alone (used for tuning its settings on the selection origins)."""
    wk, grid = D['wk'], D['grid']
    w0 = int(wk[wk.week_start == origin].widx.iloc[0])
    past, fut = grid[grid.widx < w0], grid[(grid.widx >= w0) & (grid.widx < w0 + weeks)].copy().reset_index(drop=True)
    assert past.week_start.max() < origin, 'time cut violated'
    fut['total'] = _lgbm_fit_predict(past, fut, 'v', cfg)
    fresh = (fut.brand == 'Fresh').values
    fut['chilled'] = 0.0
    fut.loc[fresh, 'chilled'] = np.minimum(_lgbm_fit_predict(past[past.brand == 'Fresh'], fut[fresh], 'ch', cfg), fut.total[fresh])
    return fut[KEYS + ['total', 'chilled']]


def daily_regression(D, origin, weeks):
    """Poisson regression (log link) of the daily volume of each depot and brand on the daily calendar: weekday, trend,
    payday, monsoon, annual cycle and one ramp per festival, the calendar features of the bottom-up model without any
    outlet information. Style also gets the peak weeks found in the training data."""
    import statsmodels.api as sm
    start = pd.Timestamp(origin).strftime('%Y-%m-%d'); end = (pd.Timestamp(origin) + pd.Timedelta(days=7 * weeks - 1)).strftime('%Y-%m-%d')
    P = D['daily']; train, fut = P[P.date < start], P[(P.date >= start) & (P.date <= end)].copy()
    assert train.date.max() < start, 'time cut violated'
    peaks = style_peak_weeks(D['hist'][D['hist'].order_date < start], D['cal'], origin)
    fut['total'], fut['chilled'] = 0.0, 0.0
    n_par = 0

    def design(g, dows, ramps, weeks_):
        cols = [np.ones(len(g))] + [(g.dow.values == w).astype(float) for w in dows[1:]] + [g[c].values.astype(float) for c in DAILY_NUM + ramps]
        return np.column_stack(cols + [(g.iso_week.values == w).astype(float) for w in weeks_])

    for (d, b), h in train.groupby(['depot', 'brand']):
        sel = ((fut.depot == d) & (fut.brand == b)).values
        for y, col in [('v', 'total'), ('ch', 'chilled')]:
            if h[y].sum() == 0:
                continue
            dows = [w for w, m in h.groupby('dow')[y].mean().items() if m > 0]          # weekdays with no volume are forecast as 0
            hh = h[h.dow.isin(dows)]
            ramps = ['ramp_' + f for f in T2A.FESTS if (hh['ramp_' + f] != 0).any()]
            wk_ = [w for w in (peaks if b == 'Style' else ()) if (hh.iso_week == w).any()]
            res = sm.GLM(hh[y].values, design(hh, dows, ramps, wk_), family=sm.families.Poisson()).fit()
            n_par += len(res.params)
            f = fut[sel]; ok = f.dow.isin(dows).values
            pred = np.zeros(len(f)); pred[ok] = res.predict(design(f[ok], dows, ramps, wk_))
            fut.loc[sel, col] = pred
    fut['chilled'] = np.minimum(fut.chilled, fut.total)
    out = fut.groupby(KEYS)[['total', 'chilled']].sum().reset_index()
    out.attrs['n_parameters'] = n_par
    return out


def _order_features(X, outlets):
    X = X.copy()
    X['outlet_code'] = X.outlet_id.map({o: i for i, o in enumerate(sorted(outlets.outlet_id))}).astype(int)
    X['brand_code'] = X.brand.map({'Fresh': 0, 'Style': 1, 'Tech': 2}).astype(int)
    X['chilled'] = (X.temp_requirement == 'chilled').astype(int)
    return X


def order_lgbm(D, origin, weeks, model, cfg=None):
    """The bottom-up model with its volume regressions replaced by gradient boosted trees: the same expected orders
    (schedule of the fitted bottom-up model) and the same daily calendar features, with free interactions."""
    cfg = dict(LGB_ORDER_GRID[0] if cfg is None else cfg); rounds = cfg.pop('rounds')
    start = pd.Timestamp(origin).strftime('%Y-%m-%d'); end = (pd.Timestamp(origin) + pd.Timedelta(days=7 * weeks - 1)).strftime('%Y-%m-%d')
    cal = D['cal']; C = T2A.calendar_features(cal)
    train = core(D['hist'][(D['hist'].order_date < start) & D['hist'].order_volume_m3.notna()])
    assert train.order_date.max() < start, 'time cut violated'
    X = _order_features(train.merge(C, left_on='order_date', right_on='date', how='left'), D['outlets'])
    z = np.log(X.order_volume_m3.values)
    booster = lgb.train({**LGB_BASE, **cfg}, lgb.Dataset(X[LGB_ORDER_FEATS], z, categorical_feature=['outlet_code']), rounds)
    smear = float(np.exp(z - booster.predict(X[LGB_ORDER_FEATS])).mean())
    S = model.schedule(cal[(cal.date >= start) & (cal.date <= end)], D['outlets'])
    F = _order_features(S.merge(C, left_on='order_date', right_on='date', how='left'), D['outlets'])
    F['total'] = np.exp(booster.predict(F[LGB_ORDER_FEATS])) * smear * F.expected_count
    F['chilled'] = np.where(F.temp_requirement == 'chilled', F.total, 0.0)
    return F.groupby(KEYS)[['total', 'chilled']].sum().reset_index()


def benchmark(D, origin, weeks):
    B = D['bench']
    w0 = int(B['wk'][B['wk'].start == origin].widx.iloc[0])
    f = BENCH.forecast(BENCH.fit(B['daily'], B['fests'], w0), B['c'], list(range(w0, w0 + weeks)))
    return f[KEYS + ['total', 'chilled']]


# ---------------------------------------------------------------------------------------------- one origin, all candidates
def run_origin(D, origin, weeks=HORIZON, half_life=1.0, models=None, clock=None, strict=None, cfg=None, diag=None):
    """Forecast rows (6 series x weeks) with the actual volumes and one pair of columns per candidate."""
    models = list(MODELS) if models is None else models
    clock = {} if clock is None else clock
    cfg = cfg or {}
    wk, grid = D['wk'], D['grid']
    w0 = int(wk[wk.week_start == origin].widx.iloc[0])
    past, fut = grid[grid.widx < w0], grid[(grid.widx >= w0) & (grid.widx < w0 + weeks)].copy().reset_index(drop=True)
    assert past.week_start.max() < origin and fut.week_start.min() == origin, 'time cut violated'
    R = fut[KEYS + ['widx', 'week_start', 'op_days', 'max_ramp', 'v', 'ch']].copy()
    R.insert(0, 'origin', origin); R['h'] = R.widx - w0 + 1
    if any(k in models for k in WEEKLY_MODELS):
        tot = weekly_forecasts(past, fut, 'v', clock, cfg.get('lgbm'), diag)
        fresh = (fut.brand == 'Fresh').values
        chl = weekly_forecasts(past[past.brand == 'Fresh'], fut[fresh], 'ch', None, cfg.get('lgbm'))
        for k in WEEKLY_MODELS:
            if k in models:
                R[k + '_total'] = tot[k]
                R[k + '_chilled'] = 0.0
                R.loc[fresh, k + '_chilled'] = np.minimum(chl[k], tot[k][fresh])
    if strict is None and any(k in models for k in ('bu_strict', 'bu_lgbm')):
        t0 = time.perf_counter(); strict = bottom_up(D, origin, weeks, strict=True, half_life=half_life, return_model=True)
        clock['bu_strict'] = clock.get('bu_strict', 0.0) + time.perf_counter() - t0
    for k, fn in [('bench', lambda: benchmark(D, origin, weeks)), ('bu_fixed', lambda: bottom_up(D, origin, weeks, strict=False)),
                  ('daily_glm', lambda: daily_regression(D, origin, weeks)), ('bu_strict', lambda: strict[0]),
                  ('bu_lgbm', lambda: order_lgbm(D, origin, weeks, strict[1], cfg.get('bu_lgbm')))]:
        if k in models:
            t0 = time.perf_counter(); f = fn(); clock[k] = clock.get(k, 0.0) + time.perf_counter() - t0
            f = f.rename(columns={'total': k + '_total', 'chilled': k + '_chilled'})[KEYS + [k + '_total', k + '_chilled']]
            R = R.merge(f, on=KEYS, how='left').fillna({k + '_total': 0.0, k + '_chilled': 0.0})
    return R


def run(D, origins, **kw):
    return pd.concat([run_origin(D, o, **kw) for o in origins], ignore_index=True)


# ---------------------------------------------------------------------------------------------- scores and tests
def wape(actual, pred):
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    return float(np.abs(pred - actual).sum() / actual.sum())


def score(R, k):
    fr = R[R.brand == 'Fresh']
    return dict(total=wape(R.v, R[k + '_total']), chilled=wape(fr.ch, fr[k + '_chilled']),
                bias=float((R[k + '_total'] - R.v).sum() / R.v.sum()),
                rel_mae=float(np.abs(R[k + '_total'] - R.v).sum() / np.abs(R['last_year_total'] - R.v).sum()) if 'last_year_total' in R else np.nan)


def by_origin(R, k, kind='total'):
    if kind == 'total':
        return R.groupby('origin').apply(lambda g: wape(g.v, g[k + '_total']))
    fr = R[R.brand == 'Fresh']
    return fr.groupby('origin').apply(lambda g: wape(g.ch, g[k + '_chilled']))


def dm_hln(d, lag=4):
    """Diebold-Mariano test of a zero mean loss difference, with the Harvey-Leybourne-Newbold correction. The variance
    allows for correlation up to `lag` origins apart (10-week windows two weeks apart overlap for 4 later origins);
    Bartlett weights keep it positive. Returns mean difference, statistic, two-sided p-value (Student t, n - 1)."""
    d = np.asarray(d, float); n = len(d); e = d - d.mean()
    lrv = (e @ e) / n + 2 * sum((1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n for k in range(1, min(lag, n - 1) + 1))
    h = lag + 1
    stat = d.mean() / np.sqrt(lrv / n) * np.sqrt(max((n + 1 - 2 * h + h * (h - 1) / n) / n, 1e-12))
    return float(d.mean()), float(stat), float(2 * stats.t.sf(abs(stat), n - 1))


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); adj = np.empty(len(p)); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i]); adj[i] = min(1.0, running)
    return adj


def order_residuals(model, train, cal):
    """Residuals of the volume regressions on the log scale, per order of the training data."""
    X = core(train[train.order_volume_m3.notna()])
    with _constants(getattr(model, 'style_peaks', None)):
        X = X.merge(T2A.calendar_features(cal), left_on='order_date', right_on='date', how='left')
        X['segment'], X['fitted'] = '', np.nan
        for s, m in model.models.items():
            mk = T2A.seg_mask(X, s)
            X.loc[mk, 'segment'] = s; X.loc[mk, 'fitted'] = m.predict(X[mk])
    X['resid'] = np.log(X.order_volume_m3) - X.fitted
    return X[['delivery_id', 'order_date', 'outlet_id', 'segment', 'order_volume_m3', 'fitted', 'resid']]
