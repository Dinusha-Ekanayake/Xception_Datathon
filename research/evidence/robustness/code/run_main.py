"""Main split: train < 2025-10-01, test 2025-10-01..2026-02-14. Fits and caches all models; baseline predictions."""
from common import *

D = load(); g, fests = D['g'], D['fests']; ts = g['traffic_speed']
log('frames loaded', D['XB'].shape, D['DA'].shape)
CUT = '2025-10-01'
XB, XBn, DA, DAn = D['XB'], D['XBn'], D['DA'], D['DAn']
tr, te = XB[XB.date < CUT], XB[XB.date >= CUT]
P = te.set_index('delivery_id')[['svc', 'late', 'date', 'district', 'outlet_id', 'monsoon', 'festival_ramp']].rename(columns={'svc': 'y_svc', 'late': 'y_late'})
m0 = fit_M0b(tr); p = pred_M0b(m0, te); P['M0b_svc'] = p.svc.values; P['M0b_late'] = p.late.values
for name, fit_frame, pred_frame, fixed in [('B', tr, te, False), ('Bn', XBn[XBn.date < CUT], XBn[XBn.date >= CUT], False), ('Bfix', tr, te, True)]:
    m = loadc(f'main_{name}.pkl')
    if m is None:
        m = fit_B(fit_frame, g, fests, fixed=fixed); save(m, f'main_{name}.pkl')
    log('fitted', name)
    pb = pred_B(m, pred_frame); pb.index = pred_frame.delivery_id.values
    sfx = {'B': '', 'Bn': '_fallback', 'Bfix': 'fix'}[name]
    for mm in ['M2', 'M3', 'M4']:
        for k in ['svc', 'late']:
            P[f'{mm}{sfx}_{k}'] = pb[f'{mm}_{k}'].reindex(P.index).values
for name, dd in [('A', DA), ('An', DAn)]:
    m = loadc(f'main_{name}.pkl')
    if m is None:
        m = fit_A(dd[dd.date < CUT], ts); save(m, f'main_{name}.pkl')
    log('fitted', name)
    pa = pred_A(m, dd[dd.date >= CUT], ts).set_index('delivery_id')
    sfx = '' if name == 'A' else '_fallback'
    P[f'Alite{sfx}_svc'] = pa.Alite_svc.reindex(P.index).values; P[f'Alite{sfx}_late'] = pa.Alite_late.reindex(P.index).values
P.to_pickle(CACHE / 'P_main.pkl')
for c in [c for c in P.columns if c.endswith('_late') and c != 'y_late']:
    print(c, metrics(P.y_svc, P[c.replace('_late', '_svc')], P.y_late, P[c]))
log('done')
