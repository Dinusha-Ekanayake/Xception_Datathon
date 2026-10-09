"""Test 2 addendum: A-lite with the held-out district registered as a category (no training rows)."""
from common import *
D = load(); g = D['g']; ts = g['traffic_speed']; DA = D['DA']; CUT = '2025-10-01'; DIST = 'Kurunegala'
tr = DA[(DA.date < CUT) & (DA.district.astype(str) != DIST)]
cats = features_a.categories(tr); cats['district'] = sorted(ts.district.unique())
ma = fit_A(tr, ts, cats=cats); pa = pred_A(ma, DA[DA.date >= CUT], ts).set_index('delivery_id')
P = pd.read_pickle(CACHE / f'P_t2_{DIST}.pkl')
P['Alite_svc'] = pa.Alite_svc.reindex(P.index).values; P['Alite_late'] = pa.Alite_late.reindex(P.index).values
P['Alite_psim'] = pa.Alite_psim.reindex(P.index).values
P.to_pickle(CACHE / f'P_t2_{DIST}.pkl')
for msk in [P.district == DIST, P.district != DIST]:
    print(metrics(P.y_svc[msk], P.Alite_svc[msk], P.y_late[msk], P.Alite_late[msk]), metrics(P.y_svc[msk], P.Alite_svc[msk], P.y_late[msk], P.Alite_psim[msk]))
log('done')
