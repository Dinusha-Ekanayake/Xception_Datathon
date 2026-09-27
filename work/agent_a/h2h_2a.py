import os, sys, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
HERE = os.getcwd(); B = '/home/user/Temp/work/agent_b'
import t2a as A
os.chdir(B); sys.path.insert(0, B)
_mine = sys.modules.pop("common")
import task2a as TB
sys.modules["common"] = _mine
os.chdir(HERE)
wk = A.wk; W = A.W
b_orig = ['2024-09-30', '2024-12-02', '2025-02-03', '2025-03-31', '2025-06-02', '2025-08-04', '2025-10-06', '2025-12-01', '2026-01-19']
a_orig_w = [57, 62, 65, 67, 72, 77, 82, 87, 92, 97, 102, 107]
start_of = wk.set_index('widx').start
origins = sorted(set(pd.to_datetime(b_orig)) | set(start_of.loc[a_orig_w]))
rows = []
for o in origins:
    ow = int(wk[wk.start == o].widx.iloc[0])
    if ow + 10 > W.widx.max() + 1: continue
    pa = A.forecast(ow, 'daily_ols'); sh = A.chilled_share(ow)
    pf = A.forecast(ow, 'daily_ols_fest').rename(columns={'pred': 'af_v'}); pa = pa.merge(pf, on=['widx', 'depot', 'brand'])
    pa['af_c'] = np.where(pa.brand == 'Fresh', pa.af_v * pa.depot.map(sh), 0)
    pa = pa.merge(A.chilled_dow(ow), on=['widx', 'depot', 'brand'], how='left').fillna({'pch_dow': 0})
    pa['pch'] = np.where(pa.brand == 'Fresh', pa.pred * pa.depot.map(sh), 0)
    ds = o.strftime('%Y-%m-%d')
    hist = TB.dd[TB.dd.date < ds]; fut = TB.future_frame(ds)
    pb = TB.m_glm(hist, fut, True)
    wb = pd.concat([TB.weekly(pb, 'p_v').rename('b_v'), TB.weekly(pb, 'p_c').rename('b_c')], axis=1).reset_index().merge(wk, on=['iso_year', 'iso_week'])
    x = pa.merge(wb[['widx', 'depot', 'brand', 'b_v', 'b_c']], on=['widx', 'depot', 'brand']).merge(W[['widx', 'depot', 'brand', 'v', 'ch']], on=['widx', 'depot', 'brand'])
    x['b_c'] = np.where(x.brand == 'Fresh', x.b_c, 0)
    x['origin'] = ds; x['h'] = x.widx - ow
    rows.append(x)
r = pd.concat(rows)
cw = A.cw.set_index('widx')
r['hol_week'] = r.widx.map((cw.op < 6) | (cw.ramp > 0)).astype(bool)
r['blend_v'] = (r.af_v + r.b_v) / 2; r['blend_c'] = (r.af_c + r.b_c) / 2
def wape(g, p, a): return (g[p] - g[a]).abs().sum() / g[a].sum()
def tab(g):
    return pd.Series({'A_tot': wape(g, 'pred', 'v'), 'Af_tot': wape(g, 'af_v', 'v'), 'Af_chl': wape(g[g.brand == 'Fresh'], 'af_c', 'ch'), 'Afdow_chl': wape(g[g.brand == 'Fresh'], 'pch_dow', 'ch'), 'mixdow_chl': wape(g[g.brand == 'Fresh'].assign(q=lambda z: (z.pch_dow + z.b_c) / 2), 'q', 'ch'), 'B_tot': wape(g, 'b_v', 'v'), 'blend_tot': wape(g, 'blend_v', 'v'),
                      'A_chl': wape(g[g.brand == 'Fresh'], 'pch', 'ch'), 'B_chl': wape(g[g.brand == 'Fresh'], 'b_c', 'ch'),
                      'blend_chl': wape(g[g.brand == 'Fresh'], 'blend_c', 'ch'), 'n': len(g)})
pd.set_option('display.width', 200)
print('origins', sorted(r.origin.unique()))
print('== overall'); print(tab(r).round(4).to_string())
print('== per series'); print(r.groupby(['depot', 'brand'], group_keys=True)[r.columns.tolist()].apply(tab).round(4).to_string())
print('== festival/holiday weeks vs normal'); print(r.groupby('hol_week')[r.columns.tolist()].apply(tab).round(4).to_string())
print('== analog origin 2025-03-31'); print(tab(r[r.origin == '2025-03-31']).round(4).to_string())
print('== per origin (total WAPE)'); print(r.groupby('origin')[r.columns.tolist()].apply(tab)[['A_tot', 'Af_tot', 'B_tot', 'blend_tot']].round(4).to_string())
m = r.groupby('brand')[r.columns.tolist()].apply(lambda g: pd.Series({'A_MAPE': ((g.pred - g.v).abs() / g.v).mean(), 'Af_MAPE': ((g.af_v - g.v).abs() / g.v).mean(), 'B_MAPE': ((g.b_v - g.v).abs() / g.v).mean(), 'blend_MAPE': ((g.blend_v - g.v).abs() / g.v).mean()}))
print('== MAPE by brand'); print(m.round(4).to_string())
r.to_csv('h2h_2a.csv', index=False)
