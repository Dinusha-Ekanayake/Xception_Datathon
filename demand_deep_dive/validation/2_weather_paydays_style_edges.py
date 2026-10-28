"""Weather against the regional swings; the two paydays; the dip before the Style peak weeks."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
import sys, json
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
sys.path.insert(0, os.path.join(HERE, '..'))
import deep_dive_lib as L
D = os.path.join(HERE, 'weather') + os.sep
cal, outlets, vehicles, o = L.load(); ct = L.calendar_terms(cal); o = L.merge_calendar(o, ct); c2 = ct.set_index('date')

print('== real weather against the depot swings')
sw = pd.read_csv(os.path.join(HERE, 'depot_swings.csv'), parse_dates=['order_date']).set_index('order_date')
for city, dep in [('Colombo', 'Peliyagoda'), ('Kandy', 'Kandy')]:
    w = json.load(open(D + f'weather_{city}.json'))['daily']
    w = pd.DataFrame(w).assign(time=lambda x: pd.to_datetime(x.time)).set_index('time')
    w['rain3'] = w.precipitation_sum.rolling(3).sum()
    j = sw[[dep]].join(w, how='inner').dropna()
    out = {k: round(j[dep].corr(j[k]), 3) for k in ['precipitation_sum', 'rain3', 'temperature_2m_max']}
    lag = {f'rain lag {k}': round(j[dep].corr(j.precipitation_sum.shift(k)), 3) for k in (1, 2)}
    heavy = j[j.precipitation_sum > j.precipitation_sum.quantile(0.9)][dep]
    t = stats.ttest_ind(heavy, j[j.precipitation_sum <= j.precipitation_sum.quantile(0.9)][dep])
    print(f'{dep} vs {city} weather ({len(j)} days): {out} {lag} | heaviest-rain tenth of days: {L.pct(heavy.mean()):+.2f}% (p {t.pvalue:.2f})')
    print(f'   rain days per year {int((w.precipitation_sum > 1).sum() / 2.24)}, total {w.precipitation_sum.sum():.0f} mm over the period')

print('\n== the two paydays: same effect?')
pays = ct[ct.is_payday == 1].date
kind = pd.Series(np.where(pays.dt.day >= 28, 'month end', '25th (or 24th)'), index=pays.values)
last = np.searchsorted(pays.values, ct.date.values, side='right') - 1
ct['pay_kind'] = [kind.iloc[l] if l >= 0 else 'none' for l in last]
o['pay_kind'] = o.order_date.map(ct.set_index('date').pay_kind)
for k_ in ['25th (or 24th)', 'month end']:
    o[f'w_{k_[:3]}'] = ((o.pay_since <= 2) & (o.pay_kind == k_)).astype(int)
for s in ['Fresh ambient', 'Fresh chilled', 'Tech']:
    f = smf.ols(L.BASE + ' + w_25t + w_mon' + L.FEST, data=o[o.seg == s]).fit()
    print(f'{s:<14} payday of the 25th: {L.pct(f.params.w_25t):+.1f}% | month-end payday: {L.pct(f.params.w_mon):+.1f}% | difference p = {f.t_test("w_25t - w_mon = 0").pvalue:.2f}')

print('\n== Style: the Saturday before each peak week, and the Monday after')
fits = L.fit_by_segment(o, L.BASE + L.PAY_SINCE + L.FEST, 'r_full', segs=['Style'])
st = o[o.seg == 'Style']
mons = [c2.index[(c2.iso_year == y) & (c2.iso_week == w)].min() for y in (2024, 2025, 2026) for w in (10, 32)]
mons = [m for m in mons if pd.notna(m) and m <= o.order_date.max()]
for name, off in [('Saturday before (day -2)', -2), ('week before, Mon to Sat', None), ('Monday after (day 7)', 7), ('week after, Mon to Sat', 'after')]:
    if off is None: ds = {m + pd.Timedelta(days=k) for m in mons for k in range(-7, -1)}
    elif off == 'after': ds = {m + pd.Timedelta(days=k) for m in mons for k in range(7, 13)}
    else: ds = {m + pd.Timedelta(days=off) for m in mons}
    x = st[st.order_date.isin(ds) & (st.festival_ramp == 0)]
    t = stats.ttest_1samp(x.r_full, 0)
    print(f'{name:<26} {len(x):>3} orders: {L.pct(x.r_full.mean()):+.1f}% (p {t.pvalue:.3f})')
# volume over the three weeks around each peak, per Style outlet: does the peak pull orders from neighbouring weeks?
rows = []
for m in mons:
    for k, lab in [(-7, 'week before'), (0, 'peak week'), (7, 'week after')]:
        x = st[st.order_date.between(m + pd.Timedelta(days=k), m + pd.Timedelta(days=k + 5))]
        rows.append({'peak': f'{m:%d %b %Y}', 'week': lab, 'units per outlet': x.order_units.sum() / max(x.outlet_id.nunique(), 1)})
print(pd.DataFrame(rows).pivot(index='peak', columns='week', values='units per outlet')[['week before', 'peak week', 'week after']].round(1).to_string())
