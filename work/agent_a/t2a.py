"""Task 2A: weekly depot x brand volume forecasts. Rolling-origin backtest over 10-week horizons."""
import sys, json, warnings
warnings.filterwarnings('ignore')
from common import *
import lightgbm as lgb
import statsmodels.api as sm

dl, lg, te, lt, out, cal = load()
cal['date'] = pd.to_datetime(cal.date)
o = pd.concat([dl, te], ignore_index=True)           # every order once, incl. deferred/not_run
assert o.delivery_id.is_unique
o['order_date'] = pd.to_datetime(o.order_date)
o['chilled_v'] = np.where(o.temp_requirement == 'chilled', o.order_volume_m3, 0.0)
SER = [(d, b) for d in ['Kandy', 'Peliyagoda'] for b in ['Fresh', 'Style', 'Tech']]

# ---- calendar features (daily) ----
c = cal.copy()
c['t'] = (c.date - pd.Timestamp('2024-01-01')).dt.days / 365.25
c['doy'] = c.date.dt.dayofyear
c['woy'] = c.iso_week
c['post_hol'] = c.is_holiday.shift(1, fill_value=0) | c.is_holiday.shift(2, fill_value=0)
c['pay_lag1'] = c.is_payday.shift(1, fill_value=0)
c['pay_lead1'] = c.is_payday.shift(-1, fill_value=0)
c['ramp2'] = c.festival_ramp ** 2
c['mar_evt'] = (c.iso_week == 10).astype(int)   # recurring early-March Style spike (seen 2024/25/26)
c['fest_next'] = c.festival.bfill()
FESTS = sorted(c.festival.dropna().unique())
for _f in FESTS: c['fr_' + _f] = c.festival_ramp * (c.fest_next == _f)
week_of = c[['date', 'iso_year', 'iso_week']]
wk = c.groupby(['iso_year', 'iso_week']).agg(start=('date', 'min')).reset_index().sort_values('start').reset_index(drop=True)
wk['widx'] = np.arange(len(wk))
c = c.merge(wk[['iso_year', 'iso_week', 'widx']], on=['iso_year', 'iso_week'])

# ---- daily panel (operating days) ----
dd = o.groupby(['order_date', 'depot', 'brand']).agg(n=('delivery_id', 'size'), v=('order_volume_m3', 'sum'),
                                                     ch=('chilled_v', 'sum')).reset_index().rename(columns={'order_date': 'date'})
grid = pd.MultiIndex.from_product([c.date[c.is_operating == 1], ['Kandy', 'Peliyagoda'], ['Fresh', 'Style', 'Tech']],
                                  names=['date', 'depot', 'brand']).to_frame(index=False)
daily = grid.merge(dd, how='left').fillna({'n': 0, 'v': 0, 'ch': 0}).merge(c, on='date')
last_date = o.order_date.max()
daily = daily[daily.date <= '2026-06-28']
hist_mask_all = daily.date <= last_date

# ---- weekly actuals ----
W = o.merge(cal[['date', 'iso_year', 'iso_week']], left_on='order_date', right_on='date').groupby(
    ['iso_year', 'iso_week', 'depot', 'brand']).agg(v=('order_volume_m3', 'sum'), ch=('chilled_v', 'sum')).reset_index()
W = W.merge(wk, on=['iso_year', 'iso_week'])
cw = c.groupby('widx').agg(op=('is_operating', 'sum'), ramp=('festival_ramp', 'sum'), pay=('is_payday', 'sum'),
                           hol=('is_holiday', 'sum'), mon=('monsoon', 'mean'), mar=('mar_evt', 'max'),
                           t=('t', 'mean')).reset_index()

# ----------------------------------------------------------------------------------
def expected_n(hist, dates_df):
    """expected order count per depot/brand/dow = mean over last 26 weeks of history (order schedules are fixed)."""
    h = hist[hist.date > hist.date.max() - pd.Timedelta(days=182)]
    m = h.groupby(['depot', 'brand', 'dow']).n.mean().rename('n_hat').reset_index()
    return dates_df.merge(m, on=['depot', 'brand', 'dow'], how='left').fillna({'n_hat': 0})

XD = ['festival_ramp', 'ramp2', 'is_payday', 'pay_lag1', 'post_hol', 'is_holiday', 'monsoon', 't', 'mar_evt']
XD_FS = ['fr_' + f for f in FESTS] + ['is_payday', 'pay_lag1', 'post_hol', 'is_holiday', 'monsoon', 't', 'mar_evt']

def daily_ols(hist, fut, xd=None):
    xd = xd or XD
    """per-brand multiplicative model on volume-per-order: log(vpo) ~ calendar + dow + depot + trend"""
    preds = []
    for b in ['Fresh', 'Style', 'Tech']:
        h = hist[(hist.brand == b) & (hist.n > 0)].copy(); f = fut[fut.brand == b].copy()
        def X(d):
            x = d[xd].astype(float).copy()
            x['kandy'] = (d.depot == 'Kandy').astype(float)
            for k in range(1, 6): x[f'dow{k}'] = (d.dow == k).astype(float)
            if b != 'Style': x = x.drop(columns=['mar_evt'])
            return sm.add_constant(x, has_constant='add')
        w = h.n.values
        y = np.log(h.v / h.n)
        m = sm.WLS(y, X(h), weights=w).fit()
        smear = np.average(np.exp(y - m.predict(X(h))), weights=w)
        f['vpo_hat'] = np.exp(m.predict(X(f))) * smear
        preds.append(f)
    f = pd.concat(preds)
    f['v_hat'] = f.n_hat * f.vpo_hat
    return f

def daily_lgb(hist, fut):
    """LGBM on detrended volume-per-order (trend from the OLS fit), calendar features, pooled across series."""
    preds = []
    for b in ['Fresh', 'Style', 'Tech']:
        h = hist[(hist.brand == b) & (hist.n > 0)].copy(); f = fut[fut.brand == b].copy()
        # linear trend in log vpo
        tr = np.polyfit(h.t, np.log(h.v / h.n), 1)
        h['y'] = h.v / h.n / np.exp(np.polyval(tr, h.t))
        feats = ['festival_ramp', 'is_payday', 'pay_lag1', 'post_hol', 'is_holiday', 'monsoon', 'dow', 'mar_evt', 'kandy']
        h['kandy'] = (h.depot == 'Kandy').astype(int); f['kandy'] = (f.depot == 'Kandy').astype(int)
        m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=20, verbose=-1,
                              n_jobs=1).fit(h[feats], h.y, sample_weight=h.n)
        f['vpo_hat'] = m.predict(f[feats]) * np.exp(np.polyval(tr, f.t))
        preds.append(f)
    f = pd.concat(preds)
    f['v_hat'] = f.n_hat * f.vpo_hat
    return f

def agg_week(f):
    return f.groupby(['widx', 'depot', 'brand']).v_hat.sum().rename('pred').reset_index()

def forecast(origin_widx, method, H=10):
    """history = weeks < origin_widx. returns df widx, depot, brand, pred (total)."""
    hw = W[W.widx < origin_widx]
    fw = pd.MultiIndex.from_product([range(origin_widx, origin_widx + H), ['Kandy', 'Peliyagoda'], ['Fresh', 'Style', 'Tech']],
                                    names=['widx', 'depot', 'brand']).to_frame(index=False)
    if method == 'seasonal_naive':
        m = hw.set_index(['widx', 'depot', 'brand']).v
        # same iso week last year (52 weeks back; 2026 w1 aligns with 2025 w1 as both are 52-week years)
        fw['pred'] = [m.get((w - 52, d, b), np.nan) for w, d, b in fw[['widx', 'depot', 'brand']].values]
        return fw
    if method == 'recent_mean8':
        m = hw[hw.widx >= origin_widx - 8].groupby(['depot', 'brand']).v.mean().rename('pred').reset_index()
        return fw.merge(m)
    if method == 'recent_mean8_opadj':
        m = hw[hw.widx >= origin_widx - 8].merge(cw, on='widx')
        m = (m.v / m.op).groupby([m.depot, m.brand]).mean().rename('per_op').reset_index()
        fw = fw.merge(m).merge(cw, on='widx'); fw['pred'] = fw.per_op * fw.op
        return fw[['widx', 'depot', 'brand', 'pred']]
    if method == 'weekly_ols':
        # per series: v ~ op + ramp + pay + hol + mar + t  (weekly calendar regression)
        res = []
        for d, b in SER:
            h = hw[(hw.depot == d) & (hw.brand == b)].merge(cw, on='widx')
            X = sm.add_constant(h[['op', 'ramp', 'pay', 'hol', 'mar', 't']].astype(float), has_constant='add')
            mm = sm.OLS(h.v, X).fit()
            f = fw[(fw.depot == d) & (fw.brand == b)].merge(cw, on='widx')
            f['pred'] = mm.predict(sm.add_constant(f[['op', 'ramp', 'pay', 'hol', 'mar', 't']].astype(float), has_constant='add'))
            res.append(f[['widx', 'depot', 'brand', 'pred']])
        return pd.concat(res)
    if method == 'weekly_lgb':
        # global LGBM on weekly calendar features + series level (mean of last 8 weeks of history) -> ratio target
        rows = []
        for d, b in SER:
            h = hw[(hw.depot == d) & (hw.brand == b)].sort_values('widx').merge(cw, on='widx')
            h['lvl'] = h.v.shift(1).rolling(26, min_periods=8).mean()  # trailing level (known at forecast time for h>=1 approx)
            rows.append(h)
        h = pd.concat(rows).dropna(subset=['lvl'])
        h['y'] = h.v / h.lvl
        h['bcode'] = h.brand.map({'Fresh': 0, 'Style': 1, 'Tech': 2}); h['kandy'] = (h.depot == 'Kandy').astype(int)
        F = ['op', 'ramp', 'pay', 'hol', 'mar', 'bcode', 'kandy', 'mon']
        m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=10, verbose=-1, n_jobs=1).fit(h[F], h.y)
        lvl = hw[hw.widx >= origin_widx - 26].groupby(['depot', 'brand']).v.mean().rename('lvl').reset_index()
        f = fw.merge(cw, on='widx').merge(lvl)
        f['bcode'] = f.brand.map({'Fresh': 0, 'Style': 1, 'Tech': 2}); f['kandy'] = (f.depot == 'Kandy').astype(int)
        f['pred'] = m.predict(f[F]) * f.lvl
        return f[['widx', 'depot', 'brand', 'pred']]
    # daily models
    hist = daily[daily.widx < origin_widx]
    fut = daily[(daily.widx >= origin_widx) & (daily.widx < origin_widx + H)].drop(columns=['n', 'v', 'ch'])
    fut = expected_n(hist, fut)
    if method == 'daily_ols_fest':
        return fw.merge(agg_week(daily_ols(hist, fut, XD_FS)), how='left').fillna({'pred': 0})
    if method == 'daily_ols':
        return fw.merge(agg_week(daily_ols(hist, fut)), how='left').fillna({'pred': 0})
    if method == 'daily_lgb':
        return fw.merge(agg_week(daily_lgb(hist, fut)), how='left').fillna({'pred': 0})
    if method == 'daily_blend':
        a = agg_week(daily_ols(hist, fut)); b_ = agg_week(daily_lgb(hist, fut))
        a['pred'] = (a.pred + b_.pred) / 2
        return fw.merge(a, how='left').fillna({'pred': 0})
    raise ValueError(method)

def chilled_dow(origin_widx, H=10, weeks=26):
    """daily chilled = daily A-fest total x (depot, dow) chilled share over last `weeks` weeks (share varies 0.32 Fri..0.39 Tue)."""
    hist = daily[daily.widx < origin_widx]
    fut = daily[(daily.widx >= origin_widx) & (daily.widx < origin_widx + H)].drop(columns=['n', 'v', 'ch'])
    fut = expected_n(hist, fut)
    f = daily_ols(hist, fut, XD_FS)
    h = hist[(hist.brand == 'Fresh') & (hist.widx >= origin_widx - weeks)]
    sh = (h.groupby(['depot', 'dow']).ch.sum() / h.groupby(['depot', 'dow']).v.sum()).rename('sh').reset_index()
    f = f.merge(sh, on=['depot', 'dow'], how='left')
    f['c_hat'] = np.where(f.brand == 'Fresh', f.v_hat * f.sh, 0)
    return f.groupby(['widx', 'depot', 'brand']).c_hat.sum().rename('pch_dow').reset_index()

def chilled_share(origin_widx):
    h = W[(W.widx < origin_widx) & (W.widx >= origin_widx - 26) & (W.brand == 'Fresh')]
    return (h.groupby('depot').ch.sum() / h.groupby('depot').v.sum()).to_dict()

METHODS = ['daily_ols_fest', 'seasonal_naive', 'recent_mean8', 'recent_mean8_opadj', 'weekly_ols', 'weekly_lgb', 'daily_ols', 'daily_lgb', 'daily_blend']

def backtest():
    last_w = W.widx.max()
    # origins: every 5 weeks going back over ~1 year, plus the exact seasonal mirror of the test (2025 wk14)
    mirror = wk[(wk.iso_year == 2025) & (wk.iso_week == 14)].widx.item()
    origins = sorted(set([mirror] + list(range(last_w - 9, last_w - 60, -5))))
    rows = []
    for org in origins:
        act = W[(W.widx >= org) & (W.widx < org + 10)]
        sh = chilled_share(org)
        for meth in METHODS:
            p = forecast(org, meth).merge(act, on=['widx', 'depot', 'brand'])
            p['pch'] = np.where(p.brand == 'Fresh', p.pred * p.depot.map(sh), 0)
            for tgt, pc, ac in [('total', 'pred', 'v'), ('chilled', 'pch', 'ch')]:
                q = p if tgt == 'total' else p[p.brand == 'Fresh']
                e = (q[pc] - q[ac]).abs()
                rows.append(dict(origin=org, mirror=org == mirror, method=meth, target=tgt, MAE=e.mean(),
                                 WAPE=e.sum() / q[ac].sum(), MAPE=(e / q[ac]).mean(),
                                 RMSE=np.sqrt(((q[pc] - q[ac]) ** 2).mean())))
    r = pd.DataFrame(rows)
    summ = r.groupby(['target', 'method'])[['MAE', 'RMSE', 'WAPE', 'MAPE']].mean().round(4)
    mir = r[r.mirror].groupby(['target', 'method'])[['MAE', 'WAPE', 'MAPE']].mean().round(4)
    print('origins', origins, 'mirror', mirror)
    print('== mean over all origins'); print(summ.to_string())
    print('== seasonal mirror origin (2025 wk14-23)'); print(mir.to_string())
    r.to_csv('t2a_backtest.csv', index=False)
    return r

def final(method='daily_blend'):
    t2 = pd.read_csv(D + 'Test Data/task2a_test_inputs.csv').merge(wk, on=['iso_year', 'iso_week'])
    org = W.widx.max() + 1
    assert t2.widx.min() == org, (t2.widx.min(), org)
    p = forecast(org, method, H=t2.widx.max() - org + 1)
    sh = chilled_share(org)
    t2 = t2.merge(p, on=['widx', 'depot', 'brand'], how='left')
    t2['pred_total_volume_m3'] = t2.pred.round(3)
    t2['pred_chilled_volume_m3'] = np.where(t2.brand == 'Fresh', (t2.pred * t2.depot.map(sh)).round(3), 0.0)
    tmpl = pd.read_csv(D + 'Submission Templates/submission_task2a.csv')[['row_id']]
    sub = tmpl.merge(t2[['row_id', 'pred_total_volume_m3', 'pred_chilled_volume_m3']], on='row_id', how='left')
    assert sub.notna().all().all() and len(sub) == len(tmpl)
    sub.to_csv('submission_task2a.csv', index=False)
    print(t2[['row_id', 'depot', 'brand', 'iso_week', 'pred_total_volume_m3', 'pred_chilled_volume_m3']].to_string())

if __name__ == '__main__':
    if 'final' in sys.argv: final(*(sys.argv[2:3]))
    else: backtest()
