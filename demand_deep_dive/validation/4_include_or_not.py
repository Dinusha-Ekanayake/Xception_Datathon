"""Out-of-sample ablation: does adding the other holidays (or dropping the Style weeks, or the old payday rule) change forecast accuracy?
Fit before 29 Sep 2025, predict 29 Sep 2025 to 28 Mar 2026. Order counts are the actual ones, so only the size model is compared."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
import sys
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
sys.path.insert(0, os.path.join(HERE, '..'))
import deep_dive_lib as L
cal, outlets, vehicles, o = L.load(); ct = L.calendar_terms(cal); o = L.merge_calendar(o, ct)
hol = pd.read_csv(os.path.join(HERE, '..', 'sri_lanka_public_holidays_2024_2026.csv'), parse_dates=['date'])
inc = set(cal.date[cal.festival.notna() | (cal.is_holiday == 1)])
miss = hol[~hol.date.isin(inc)]
grp = {'Poya day': 'poya', 'Eid al-Fitr (Ramazan)': 'islamic', 'Eid al-Adha (Hajj)': 'islamic', 'Milad-un-Nabi': 'islamic'}
miss = miss.assign(g=miss.group.map(grp).fillna('other'))
for g, sub in miss.groupby('g'):
    day = set(sub.date); before = {d - pd.Timedelta(days=k) for d in sub.date for k in (1, 2, 3)}
    o[f'h_{g}'] = o.order_date.isin(day).astype(int); o[f'hb_{g}'] = o.order_date.isin(before).astype(int)
ram = [('2024-03-11', '2024-04-09'), ('2025-03-01', '2025-03-30'), ('2026-02-18', '2026-03-19')]
o['ramazan'] = o.order_date.isin({d for a, b in ram for d in pd.date_range(a, b)}).astype(int)
HOL = ' + ' + ' + '.join(c for c in o.columns if c.startswith(('h_', 'hb_'))) + ' + ramazan'
print('test period contains: missing holidays', sorted(miss[(miss.date >= '2025-09-29') & (miss.date <= '2026-03-28')].name.tolist()))
CUT = pd.Timestamp('2025-09-29')
tr, te = o[(o.order_date < CUT) & o.lv.notna()], o[(o.order_date >= CUT) & o.lv.notna()].copy()
variants = {
    'A. our approach (calendar festivals, payday since last, Style weeks)': (L.BASE + L.PAY_SINCE + L.FEST, True),
    'B. A + the 42 holidays missing from the calendar + Ramazan month': (L.BASE + L.PAY_SINCE + L.FEST + HOL, True),
    'C. A without the Style peak weeks': (L.BASE + L.PAY_SINCE + L.FEST, False),
    'D. A with the nearest-payday rule (as submitted)': (L.BASE + L.PAY_NEAREST + L.FEST, True),
}
res = {}
for name, (form, sw) in variants.items():
    te[name] = np.nan
    for s in L.SEGS:
        f = form + (L.STYLE_W if (sw and s == 'Style') else '')
        d = tr[tr.seg == s]
        m = smf.ols(f, data=d).fit()
        idx = te.seg == s
        te.loc[idx, name] = np.exp(m.predict(te[idx])) * np.mean(np.exp(m.resid))
    w = te.groupby(['depot', 'brand', 'iso_year', 'iso_week']).agg(v=('order_volume_m3', 'sum'), p=(name, 'sum'))
    res[name] = {b: 100 * (w.loc[w.index.get_level_values('brand') == b].eval('abs(v - p)').sum() / w.loc[w.index.get_level_values('brand') == b].v.sum()) for b in ['Fresh', 'Style', 'Tech']}
    res[name]['all'] = 100 * (w.v - w.p).abs().sum() / w.v.sum()
    res[name]['order log RMSE'] = float(np.sqrt(((te.lv - np.log(te[name])) ** 2).mean()))
R = pd.DataFrame(res).T
print('\nweekly WAPE (%) on 29 Sep 2025 to 28 Mar 2026, 26 weeks x 6 series, order counts as they happened:')
print(R.round(3).to_string())
# days the variants are meant for
for lab, days in [('Style week 10, 2026', te.seg.eq('Style') & te.iso_week.eq(10)), ('27 Feb 2026 (payday flaw)', te.order_date.eq('2026-02-27') & te.brand.eq('Fresh')),
                  ('missing holidays and 3 days before', (te[[c for c in te.columns if c.startswith(('h_', 'hb_'))]].sum(axis=1) > 0) & te.brand.eq('Fresh')),
                  ('Ramazan 2026', te.ramazan.eq(1) & te.brand.eq('Fresh'))]:
    x = te[days]
    print(f'{lab:<38} actual {x.order_volume_m3.sum():8.1f} m3 | ' + ' | '.join(f'{n[:2]} {100 * (x[n].sum() / x.order_volume_m3.sum() - 1):+.1f}%' for n in variants))
