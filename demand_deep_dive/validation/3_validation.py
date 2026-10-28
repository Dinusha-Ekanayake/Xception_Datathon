"""Validation of the three explanations: Style peak weeks, payday flaw, regional swings."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
import sys, json
import numpy as np, pandas as pd
import statsmodels.formula.api as smf, statsmodels.api as sm
from scipy import stats
sys.path.insert(0, os.path.join(HERE, '..'))
import deep_dive_lib as L
D = os.path.join(HERE, 'weather') + os.sep
rng = np.random.default_rng(0)
cal, outlets, vehicles, o = L.load(); ct = L.calendar_terms(cal); o = L.merge_calendar(o, ct); c2 = ct.set_index('date')
hol = pd.read_csv(os.path.join(HERE, '..', 'sri_lanka_public_holidays_2024_2026.csv'), parse_dates=['date'])
L.fit_by_segment(o, L.BASE + L.PAY_SINCE + L.FEST, 'r_full')        # no Style weeks

print('== 1. STYLE PEAK WEEKS')
st = o[o.seg == 'Style']
W = st.groupby(['iso_year', 'iso_week']).r_full.mean().unstack('iso_year')
# 1a. is "a week that is high in both 2024 and 2025" possible by chance? permutation of week labels within each year
both = W[[2024, 2025]].dropna()
mins = both.min(axis=1).sort_values(ascending=False)
o1, o2 = mins.iloc[0], mins.iloc[1]
c1 = c2_ = 0; N = 20000
for _ in range(N):
    a = rng.permutation(both[2024].values); b = rng.permutation(both[2025].values)
    mm = np.sort(np.minimum(a, b))[::-1]
    c1 += mm[0] >= o1; c2_ += mm[1] >= o2
print(f'1a. the two weeks high in both 2024 and 2025: week {mins.index[0]} ({L.pct(o1):+.1f}% in its weaker year), week {mins.index[1]} ({L.pct(o2):+.1f}%)')
print(f'    permutation (week labels shuffled within each year, {N} times): P(some week >= {L.pct(o1):+.1f}% in both years) = {c1 / N:.4f}; P(two weeks reach the observed pair) = {c2_ / N:.4f}')
# 1b. 2026 replication: week 10 of 2026 was not used to find the week
others = W.stack()[lambda s: ~s.index.get_level_values('iso_week').isin([10, 32])]
p26 = (others >= W.loc[10, 2026]).mean()
print(f'1b. 2026 week 10 = {L.pct(W.loc[10, 2026]):+.1f}%; share of all other Style weeks at least that high: {p26:.4f} ({int((others >= W.loc[10, 2026]).sum())} of {len(others)})')
# 1c. window: ISO week (Mon-Sat) or "the 7 days up to 8 March"?
rows = []
for y in (2024, 2025, 2026):
    d8 = pd.Timestamp(f'{y}-03-08'); mon = c2.index[(c2.iso_year == y) & (c2.iso_week == 10)].min()
    iso = set(pd.date_range(mon, mon + pd.Timedelta(days=5)))
    pre = set(pd.date_range(d8 - pd.Timedelta(days=6), d8))
    for lab, ds in [('in ISO week 10, not in the 7 days to 8 March', iso - pre), ('in the 7 days to 8 March, not in ISO week 10', pre - iso)]:
        x = st[st.order_date.isin(ds)]
        rows.append({'year': y, 'days': lab, 'dates': ', '.join(sorted(d.strftime('%a %d') for d in ds if c2.is_operating.get(d, 0))), 'orders': len(x), 'size vs model %': L.pct(x.r_full.mean()) if len(x) else np.nan})
print('1c.'); print(pd.DataFrame(rows).to_string(index=False))
# 1d. holidays inside ISO week 32 and ISO week 10
for y in (2024, 2025, 2026):
    for w in (10, 32):
        m = c2.index[(c2.iso_year == y) & (c2.iso_week == w)].min()
        if pd.isna(m) or m > o.order_date.max(): continue
        h = hol[(hol.date >= m) & (hol.date <= m + pd.Timedelta(days=6))]
        print(f'1d. {y} ISO week {w} ({m:%d %b} to {m + pd.Timedelta(days=6):%d %b}): official holidays: {", ".join(f"{r.name} ({r.date:%d %b})" for r in h.itertuples()) or "none"}; calendar festivals: {", ".join(c2.loc[m:m + pd.Timedelta(days=6)].festival.dropna()) or "none"}')
# 1e. equal in both depots (test of the difference)
pk = st[st.iso_week.isin([10, 32]) & (st.festival_ramp == 0)]
t = stats.ttest_ind(pk[pk.depot == 'Kandy'].r_full, pk[pk.depot == 'Peliyagoda'].r_full)
print(f'1e. peak weeks, Kandy {L.pct(pk[pk.depot == "Kandy"].r_full.mean()):+.1f}% vs Peliyagoda {L.pct(pk[pk.depot == "Peliyagoda"].r_full.mean()):+.1f}% (difference p = {t.pvalue:.2f})')
# 1f. week 32 in 2025 overlaps the Esala build-up: is the week-32 lift the same in 2024 (no overlap) and 2025?
for y in (2024, 2025):
    x = st[(st.iso_year == y) & (st.iso_week == 32)]
    print(f'1f. {y} week 32: size vs model without Esala credit {L.pct(x.r_full.mean() + 0):+.1f}%; Esala ramp in the week: {x.festival_ramp.max():.1f}')

print('\n== 2. PAYDAY')
pays = ct[ct.is_payday == 1].date
print('2a. February paydays:', {y: ', '.join(pays[(pays.dt.year == y) & (pays.dt.month == 2)].dt.strftime('%a %d')) for y in (2024, 2025, 2026)})
gaps = pays.diff().dt.days.dropna()
print('2b. days between consecutive paydays (25th to month end):', pays.diff().dt.days[pays.dt.day >= 28].value_counts().sort_index().to_dict())
dis = ct[(ct.pay_since <= 2) != ct.pay_nearest.between(0, 2)]
print('2c. every date where the nearest rule and the since-last rule disagree (whole calendar to 28 Jun 2026):')
for r in dis.itertuples():
    print(f'     {r.date:%a %d %b %Y}: days since last payday {r.pay_since}, nearest-payday offset {r.pay_nearest:+d}, depots {"open" if r.is_operating else "closed"}')
hz = dis[(dis.date >= '2026-03-30') & (dis.date <= '2026-06-07')]
print(f'2d. disagreements inside the forecast weeks (30 Mar to 7 Jun 2026): {len(hz)}')
src = open(os.path.join(HERE, '..', '..', 'Xception_Datathon_Final', 'mc_task1.py'), encoding='utf-8').read()
print('2e. Task 1 payday code uses the last payday on or before the date:', "searchsorted(pay, cal.d.values, side=\"right\") - 1" in src)
src2 = open(os.path.join(HERE, '..', '..', 'Xception_Datathon_Final', 'task2a_demand.py'), encoding='utf-8').read()
print('2f. Task 2A payday code uses the nearest payday:', "argmin(axis=1)" in src2 and 'd_from_pay' in src2)
sun = [d for d in pays if d.day in (24, 30, 29, 28) and (d + pd.Timedelta(days=1)).dayofweek == 6 and (d.day == 24 or (d + pd.Timedelta(days=1)).month != d.month)]
print('2g. paydays moved from a Sunday to the Saturday before:', len(sun), '| paydays on a closed day not moved:', ', '.join(d.strftime('%d %b %Y') for d in pays if c2.is_operating.get(d, 1) == 0))

print('\n== 3. REGIONAL SWINGS')
fr = o[o.seg.isin(['Fresh ambient', 'Fresh chilled'])]
dd = fr.groupby(['order_date', 'depot']).r_full.mean().unstack()
n_day = fr.groupby(['order_date', 'depot']).size().unstack().mean()
sd = fr.r_full.std()
for dep in dd.columns:
    x = dd[dep].dropna()
    ac1 = x.autocorr(1); se = 1 / np.sqrt(len(x))
    exp_sd = sd / np.sqrt(n_day[dep])
    print(f'3a. {dep}: lag-1 autocorrelation {ac1:.2f} (pure noise: 0 +/- {1.96 * se:.2f}); daily SD {100 * x.std():.2f}% vs {100 * exp_sd:.2f}% expected from order noise alone')
# simulate: shuffle residuals across days within depot (keeps order noise, removes any day structure)
for dep in dd.columns:
    f = fr[fr.depot == dep][['order_date', 'r_full']].copy()
    sims = []
    for _ in range(300):
        f['s'] = rng.permutation(f.r_full.values)
        sims.append(f.groupby('order_date').s.mean().autocorr(1))
    print(f'3b. {dep}: lag-1 autocorrelation if residuals were shuffled across days: mean {np.mean(sims):+.3f}, max of 300 {np.max(sims):+.3f}')
# weather in all 12 districts
wd = json.load(open(D + 'weather_districts.json'))
names = ['Colombo', 'Gampaha', 'Kalutara', 'Galle', 'Matara', 'Kurunegala', 'Puttalam', 'Kandy', 'Matale', 'Nuwara Eliya', 'Badulla', 'Kegalle']
rain = pd.DataFrame({n: pd.Series(w['daily']['precipitation_sum'], index=pd.to_datetime(w['daily']['time'])) for n, w in zip(names, wd)})
dr = fr.groupby(['order_date', 'district']).r_full.mean().unstack()
rows = []
for n in names:
    j = pd.DataFrame({'r': dr[n], 'rain': rain[n]}).dropna()
    j['rain3'] = j.rain.rolling(3).sum(); j['lag1'] = j.rain.shift(1)
    heavy = j.rain > j.rain.quantile(0.9)
    rows.append({'district': n, 'corr same day': j.r.corr(j.rain), 'corr 3-day rain': j.r.corr(j.rain3), 'corr rain day before': j.r.corr(j.lag1),
                 'heaviest-rain tenth vs other days %': L.pct(j.r[heavy].mean() - j.r[~heavy].mean()), 'p': stats.ttest_ind(j.r[heavy], j.r[~heavy]).pvalue,
                 'mm per year': rain[n].sum() / (len(rain) / 365.25)})
R = pd.DataFrame(rows).set_index('district')
print('3c. district residual against district rainfall:'); print(R.round(3).to_string())
from statsmodels.stats.multitest import multipletests
print('    smallest p after Holm over 12 districts:', round(multipletests(R.p, method='holm')[1].min(), 3))
