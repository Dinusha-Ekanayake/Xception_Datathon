"""Helpers for Demand_Deep_Dive.ipynb: loading, calendar features, order-size models, weekly decomposition, chart style.
Reads the original competition files and never writes to them."""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

HERE = os.path.dirname(os.path.abspath(__file__))
# the competition data: this repository's data/ folder when it is complete, otherwise the original download
_CANDIDATES = [os.path.join(HERE, '..', 'data'), 'E:/Projects/Xception-WaypointGo/competition-docs/data-20260925T115534Z-1-001/data']
DATA = next((p for p in _CANDIDATES if os.path.exists(os.path.join(p, 'Training Data', 'deliveries_train.csv'))), _CANDIDATES[-1])
CHARTS = os.path.join(HERE, 'charts')
os.makedirs(CHARTS, exist_ok=True)

FESTS = ['thai_pongal', 'new_year', 'vesak', 'poson', 'esala', 'deepavali', 'christmas']
FEST_LABEL = {'thai_pongal': 'Thai Pongal', 'new_year': 'New Year (April)', 'vesak': 'Vesak', 'poson': 'Poson',
              'esala': 'Esala (Kandy Perahera)', 'deepavali': 'Deepavali', 'christmas': 'Christmas'}
SEGS = ['Fresh ambient', 'Fresh chilled', 'Style', 'Tech']
STYLE_WEEKS = (10, 32)

# chart colours: categorical slots 1-4 of the reference palette (validated), ink and neutrals
BLUE, ORANGE, AQUA, YELLOW = '#2a78d6', '#eb6834', '#1baf7a', '#eda100'
RED = '#e34948'
INK, INK2, MUTED, GRID, SURFACE, NEUTRAL = '#0b0b0b', '#52514e', '#8a8984', '#e6e5e0', '#fcfcfb', '#d9d8d2'
SEG_COLOR = {'Fresh ambient': BLUE, 'Fresh chilled': ORANGE, 'Style': AQUA, 'Tech': YELLOW}


def style():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK2,
                         'axes.titlecolor': INK, 'axes.titlesize': 11, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
                         'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True,
                         'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
                         'legend.frameon': False, 'figure.dpi': 110})


def save(fig, name):
    fig.savefig(os.path.join(CHARTS, name + '.png'), dpi=150, bbox_inches='tight')


# ------------------------------------------------------------------------------------------------ data
def load():
    cal = pd.read_csv(f'{DATA}/General Data/calendar.csv', parse_dates=['date'])
    outlets = pd.read_csv(f'{DATA}/General Data/outlets.csv')
    vehicles = pd.read_csv(f'{DATA}/General Data/vehicles.csv')
    tr = pd.read_csv(f'{DATA}/Training Data/deliveries_train.csv', parse_dates=['order_date', 'dispatch_date'])
    te = pd.read_csv(f'{DATA}/Test Data/task1_test_inputs.csv', parse_dates=['order_date', 'dispatch_date'])
    tr['part'], te['part'] = 'train', 'test'
    o = pd.concat([tr, te], ignore_index=True)
    o['seg'] = np.where(o.brand == 'Fresh', 'Fresh ' + o.temp_requirement, o.brand)
    o['lv'] = np.log(o.order_volume_m3)
    return cal, outlets, vehicles, o


def calendar_terms(cal):
    """One row per date with every calendar feature used in the study."""
    c = cal.copy()
    pays = c.date[c.is_payday == 1].values
    last = np.searchsorted(pays, c.date.values, side='right') - 1
    c['pay_since'] = np.where(last >= 0, (c.date.values - pays[np.clip(last, 0, None)]) / np.timedelta64(1, 'D'), 99).astype(int)
    dd = (c.date.values[:, None] - pays[None, :]) / np.timedelta64(1, 'D')
    c['pay_nearest'] = dd[np.arange(len(c)), np.abs(dd).argmin(axis=1)].astype(int)
    for k in range(4):
        c[f'ps{k}'] = (c.pay_since == k).astype(int)          # days since the LAST payday
        c[f'pn{k}'] = (c.pay_nearest == k).astype(int)        # days after the NEAREST payday (the rule of our submitted model)
    c['payday_window'] = (c.pay_since <= 2).astype(int)
    fest = c[c.festival.notna()][['date', 'festival']].reset_index(drop=True)
    fd = fest.date.values
    rel = (c.date.values[:, None] - fd[None, :]) / np.timedelta64(1, 'D')
    k = np.abs(rel).argmin(axis=1)
    c['fest_rel'] = rel[np.arange(len(c)), k].astype(int)
    c['fest_near'] = fest.festival.values[k]
    nxt = np.searchsorted(fd, c.date.values, side='left')
    c['next_fest'] = [fest.festival.iloc[i] if i < len(fest) else 'none' for i in nxt]
    for f in FESTS:
        c['ramp_' + f] = np.where(c.next_fest == f, c.festival_ramp, 0.0)
    doy = c.date.dt.dayofyear
    c['t_years'] = (c.date - pd.Timestamp('2024-01-01')).dt.days / 365.25
    for h in (1, 2):
        c[f's{h}'], c[f'c{h}'] = np.sin(2 * np.pi * h * doy / 365.25), np.cos(2 * np.pi * h * doy / 365.25)
    for w in (10, 15, 32):
        c[f'sw{w}'] = (c.iso_week == w).astype(int)
    c['week_start'] = c.date - pd.to_timedelta(c.dow, unit='D')
    return c


def merge_calendar(o, ct):
    return o.merge(ct.rename(columns={'date': 'order_date'}), on='order_date', how='left')


# ------------------------------------------------------------------------------------------------ models of order size
BASE = 'lv ~ C(outlet_id) + C(dow) + t_years + monsoon + s1 + c1 + s2 + c2'
PAY_NEAREST = ' + pn0 + pn1 + pn2 + pn3'
PAY_SINCE = ' + ps0 + ps1 + ps2'
FEST = ' + ' + ' + '.join('ramp_' + f for f in FESTS)
STYLE_W = ' + sw10 + sw32'


def fit_by_segment(o, formula, resid_col=None, segs=SEGS, extra=None):
    """OLS of log order size per segment. Style gets the extra terms in `extra` (dict seg -> string)."""
    fits = {}
    if resid_col:
        o[resid_col] = np.nan
    for s in segs:
        d = o[(o.seg == s) & o.lv.notna()]
        f = smf.ols(formula + ((extra or {}).get(s, '')), data=d).fit()
        fits[s] = f
        if resid_col:
            o.loc[d.index, resid_col] = f.resid
    return fits


def pct(x):
    return 100 * (np.exp(x) - 1)


def effect_table(fits, terms):
    rows = []
    for s, f in fits.items():
        ci = f.conf_int()
        for t in terms:
            if t in f.params:
                rows.append({'segment': s, 'term': t, 'effect %': pct(f.params[t]), 'low %': pct(ci.loc[t, 0]),
                             'high %': pct(ci.loc[t, 1]), 't': f.params[t] / f.bse[t]})
    return pd.DataFrame(rows)


def day_z(o, col, seg):
    """Daily mean residual of a segment and its z score against pure order-level noise."""
    d = o[o.seg == seg]
    sd = d[col].std()
    g = d.groupby('order_date')[col].agg(['mean', 'count'])
    g['z'] = g['mean'] / (sd / np.sqrt(g['count']))
    g['pct'] = pct(g['mean'])
    return g


# ------------------------------------------------------------------------------------------------ weekly decomposition
GROUPS = {'festival': ['ramp_' + f for f in FESTS], 'payday': ['ps0', 'ps1', 'ps2'], 'style_week': ['sw10', 'sw32']}


def schedule_grid(o, ct, start=None, end=None):
    """Every order the fixed schedules call for, Monday to Saturday, open or closed: Fresh ambient every day, Fresh chilled
    on each outlet's four weekdays, Style on its weekday. Tech has no schedule: each Tech outlet gets every day, weighted
    by its order rate per operating day."""
    start = pd.Timestamp(start) if start is not None else o.order_date.min()
    end = pd.Timestamp(end) if end is not None else o.order_date.max()
    days = ct[(ct.dow <= 5) & (ct.date >= start) & (ct.date <= end)][['date', 'dow', 'is_operating']]
    n_open = int(ct[(ct.date >= o.order_date.min()) & (ct.date <= o.order_date.max())].is_operating.sum())
    rows = []
    for s in ['Fresh ambient', 'Fresh chilled', 'Style', 'Tech']:
        d = o[o.seg == s]
        cnt = d.groupby(['outlet_id', 'dow']).size().unstack(fill_value=0)
        share = cnt.div(cnt.sum(axis=1), axis=0)                         # share of an outlet's orders on each weekday
        for oid, r in share.iterrows():
            if s == 'Tech':
                wd, w = list(range(6)), len(d[d.outlet_id == oid]) / n_open
            else:
                wd, w = [k for k in r.index if r[k] > 0.05], 1.0
            g = days[days.dow.isin(wd)].assign(outlet_id=oid, seg=s, weight=w)
            rows.append(g)
    g = pd.concat(rows, ignore_index=True).rename(columns={'date': 'order_date'})
    meta = o.drop_duplicates('outlet_id')[['outlet_id', 'brand', 'depot']]
    return merge_calendar(g.merge(meta, on='outlet_id').drop(columns=['dow', 'is_operating']), ct)


def _predict(fit, df, on):
    d = df.copy()
    for grp, terms in GROUPS.items():
        if grp not in on:
            for t in terms:
                d[t] = 0
    smear = np.mean(np.exp(fit.resid))
    return np.exp(fit.predict(d)) * smear


def shapley_parts(fit, df, groups=('festival', 'payday', 'style_week')):
    """Exact Shapley split of (prediction with every group) - (prediction with none) over the event groups."""
    from itertools import combinations
    from math import factorial
    n = len(groups)
    pred = {S: _predict(fit, df, set(S)).values for k in range(n + 1) for S in combinations(groups, k)}
    parts = {}
    for g in groups:
        tot = np.zeros(len(df))
        others = [x for x in groups if x != g]
        for k in range(n):
            for S in combinations(others, k):
                w = factorial(k) * factorial(n - k - 1) / factorial(n)
                with_g = tuple(x for x in groups if x in S or x == g)
                tot += w * (pred[with_g] - pred[tuple(x for x in groups if x in S)])
        parts[g] = tot
    return pred[()], pred[tuple(groups)], parts


def weekly_decomposition(o, ct, fits):
    """Volume per depot, brand and ISO week split into: baseline (a full normal week), closed days, order count by chance
    (Tech), festival, payday, Style peak week, and the part no driver explains (with its z score)."""
    grid = schedule_grid(o, ct)
    keys = ['depot', 'brand', 'iso_year', 'iso_week']
    acts, grids = [], []
    for s, f in fits.items():
        a = o[(o.seg == s) & o.lv.notna()].copy()
        none, full, parts = shapley_parts(f, a)
        a['v'] = a.order_volume_m3; a['v_none'] = none; a['v_full'] = full
        for g, p in parts.items():
            a[g] = p
        a['var'] = full ** 2 * (np.exp(f.scale) - 1)
        acts.append(a)
        g = grid[grid.seg == s].copy()
        g['v_none'] = _predict(f, g, set()).values * g.weight
        g['closed'] = g.order_date.map(ct.set_index('date').is_operating).eq(0)
        grids.append(g)
    A = pd.concat(acts).groupby(keys)[['v', 'v_none', 'v_full', 'festival', 'payday', 'style_week', 'var']].sum()
    G = pd.concat(grids)
    B = G.groupby(keys).v_none.sum().rename('baseline')
    C = (-G[G.closed].groupby(keys).v_none.sum()).rename('closed_days')
    W = A.join(B, how='outer').join(C, how='left').fillna({'closed_days': 0})
    W = W.dropna(subset=['v'])
    W['order_count'] = W.v_none - (W.baseline + W.closed_days)          # orders present vs scheduled (Tech: chance)
    W['unexplained'] = W.v - W.v_full
    W['z'] = W.unexplained / np.sqrt(W['var'])
    W['deviation'] = W.v / W.baseline - 1
    for c in ['closed_days', 'order_count', 'festival', 'payday', 'style_week', 'unexplained']:
        W[c + ' %'] = 100 * W[c] / W.baseline
    W['deviation %'] = 100 * W.deviation
    return W.reset_index()
