"""Looks for the reasons behind the Style peak weeks, the payday rule, and the regional swings."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
import sys
import numpy as np, pandas as pd
import statsmodels.formula.api as smf, statsmodels.api as sm
sys.path.insert(0, os.path.join(HERE, '..'))
import deep_dive_lib as L
pd.set_option('display.width', 220); pd.set_option('display.max_columns', 30)
cal, outlets, vehicles, o = L.load(); ct = L.calendar_terms(cal); o = L.merge_calendar(o, ct); c2 = ct.set_index('date')
o = o.merge(outlets[['outlet_id', 'dock_type', 'parking_constraint', 'mall_window']], on='outlet_id')
fits = L.fit_by_segment(o, L.BASE + L.PAY_SINCE + L.FEST, 'r_full')     # no Style weeks

print('== A. Style peak weeks: what changes')
st = o[o.seg == 'Style'].copy()
st['vpu'] = st.order_volume_m3 / st.order_units; st['kpv'] = st.order_weight_kg / st.order_volume_m3
st['peak'] = np.where(st.iso_week == 10, 'week 10', np.where(st.iso_week == 32, 'week 32', 'other'))
g = st[st.festival_ramp == 0].groupby('peak')
print(pd.DataFrame({'orders': g.size(), 'units (median)': g.order_units.median(), 'm3 per unit': g.vpu.mean(), 'kg per m3': g.kpv.mean(), 'size vs model %': L.pct(g.r_full.mean())}).round(3))
st['lu'] = np.log(st.order_units)
fu = smf.ols('lu ~ C(outlet_id) + C(dow) + t_years + monsoon + s1 + c1 + s2 + c2 + ps0 + ps1 + ps2' + L.FEST + ' + sw10 + sw32', data=st).fit()
fv = smf.ols('np.log(vpu) ~ C(outlet_id) + t_years + sw10 + sw32', data=st).fit()
print(f'units: week 10 {L.pct(fu.params.sw10):+.1f}% (t {fu.tvalues.sw10:.1f}), week 32 {L.pct(fu.params.sw32):+.1f}% (t {fu.tvalues.sw32:.1f}) | m3 per unit: week 10 {L.pct(fv.params.sw10):+.1f}% (t {fv.tvalues.sw10:.1f}), week 32 {L.pct(fv.params.sw32):+.1f}% (t {fv.tvalues.sw32:.1f})')
print('by depot (size vs model %):'); print(L.pct(st[st.peak != 'other'].groupby(['peak', 'depot']).r_full.mean()).round(1).unstack())
print('by dock type:'); print(L.pct(st[st.peak != 'other'].groupby(['peak', 'dock_type']).r_full.mean()).round(1).unstack())
print('by district:'); print(L.pct(st[st.peak != 'other'].groupby(['peak', 'district']).r_full.mean()).round(0).unstack())
# boundaries: days just before and after, every year
rows = []
for y in (2024, 2025, 2026):
    for w in (10, 32):
        mon = c2.index[(c2.iso_year == y) & (c2.iso_week == w)].min()
        if pd.isna(mon) or mon > o.order_date.max(): continue
        for k in range(-9, 16):
            d = mon + pd.Timedelta(days=k)
            x = st[st.order_date == d]
            if len(x): rows.append({'year': y, 'week': w, 'day': k, 'date': d.strftime('%a %d %b'), 'pct': L.pct(x.r_full.mean()), 'n': len(x)})
B = pd.DataFrame(rows)
print('boundary check, day 0 = Monday of the peak week (size vs model %):')
print(B.pivot_table(index='day', columns=['year', 'week'], values='pct').round(0).to_string())
# alternative alignment: fixed calendar dates (8 March; first full week of August; week after the first Sunday of August)
for y in (2024, 2025, 2026):
    print(y, '8 March is a', pd.Timestamp(f'{y}-03-08').strftime('%A'), '| first Sunday of August', (pd.Timestamp(f'{y}-08-01') + pd.Timedelta(days=(6 - pd.Timestamp(f'{y}-08-01').dayofweek) % 7)).strftime('%d %b'))
# other weeks with a smaller Style effect that recur? weeks where both 2024 and 2025 are > +15%
w = L.pct(st.groupby(['iso_week', 'iso_year']).r_full.mean().unstack())
print('weeks where Style is above +12% in both 2024 and 2025:', w[(w[2024] > 12) & (w[2025] > 12)].round(1).to_dict('index'))
print('weeks where Style is below -10% in both:', w[(w[2024] < -10) & (w[2025] < -10)].round(1).to_dict('index'))

print('\n== C. regional swings')
fr = o[o.seg.isin(['Fresh ambient', 'Fresh chilled'])]
dd = fr.groupby(['order_date', 'depot']).r_full.mean().unstack()
for dep in dd.columns:
    x = dd[dep].dropna().values
    ar = sm.tsa.AutoReg(x - x.mean(), lags=2).fit()
    pg = np.abs(np.fft.rfft(x - x.mean())) ** 2; fq = np.fft.rfftfreq(len(x))
    top = sorted(zip(pg[1:], 1 / fq[1:]), reverse=True)[:5]
    print(f'{dep}: AR(2) coefs {np.round(ar.params[1:], 2)}, innovation SD {100 * ar.sigma2 ** 0.5:.2f}% | strongest periods (operating days): {[round(p, 1) for _, p in top]}')
# cross-check with the delivery side: daily delays and service time per depot (Task 1 data)
legs = pd.read_csv(f'{L.DATA}/Training Data/route_legs_train.csv', parse_dates=['date'])
m = lambda s: pd.to_timedelta(s + ':00').dt.total_seconds() / 60
legs['travel_ratio'] = legs.actual_travel_duration_min / legs.planned_travel_duration_min
legs['dep_delay'] = m(legs.actual_depart_time) - m(legs.planned_depart_time)
legs['stay'] = m(legs.leave_outlet_time) - m(legs.arrival_time)
dl = legs.groupby(['date', 'depot']).agg(travel_ratio=('travel_ratio', 'mean'), dep_delay=('dep_delay', 'mean'), stay=('stay', 'mean')).unstack()
for dep in dd.columns:
    j = pd.DataFrame({'demand': dd[dep]}).join(dl.xs(dep, axis=1, level=1), how='inner').dropna()
    print(dep, 'corr of demand swing with: ', {c: round(j.demand.corr(j[c]), 3) for c in ['travel_ratio', 'dep_delay', 'stay']},
          '| with 5-day smoothing:', {c: round(j.demand.rolling(5).mean().corr(j[c].rolling(5).mean()), 3) for c in ['travel_ratio', 'dep_delay']})
rc = pd.read_csv(f'{L.DATA}/General Data/road_conditions.csv', parse_dates=['date'])
dep_of = outlets.drop_duplicates('district').set_index('district').depot
rc['depot'] = rc.district.map(dep_of)
rd = rc.groupby(['date', 'depot']).disruption_index.mean().unstack()
for dep in dd.columns:
    j = pd.DataFrame({'demand': dd[dep], 'road': rd[dep]}).dropna()
    print(dep, 'demand swing vs mean road index of its districts: corr', round(j.demand.corr(j.road), 3), '| 5-day', round(j.demand.rolling(5).mean().corr(j.road.rolling(5).mean()), 3))
dd.to_csv(os.path.join(HERE, 'depot_swings.csv'))
# does the swing scale with order size? (multiplicative shock) and is it the same for ambient and chilled?
for dep in dd.columns:
    t = fr[fr.depot == dep].groupby(['order_date', 'seg']).r_full.mean().unstack()
    f = smf.ols('Q("Fresh chilled") ~ Q("Fresh ambient")', data=t).fit()
    print(dep, 'chilled swing on ambient swing slope', round(f.params.iloc[1], 2), '(1 would mean one shared shock)')
