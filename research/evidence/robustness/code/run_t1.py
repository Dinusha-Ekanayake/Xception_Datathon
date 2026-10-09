"""Test 1: unseen outlets (cold start). Usage: py run_t1.py <rep>"""
from common import *
rep = int(sys.argv[1])
D = load(); g, fests = D['g'], D['fests']; ts = g['traffic_speed']
CUT = '2025-10-01'; XB, DA = D['XB'], D['DA']
rng = np.random.default_rng(100 + rep)
ob = XB.groupby('outlet_id').brand.first()
U = set()
for b, grp in ob.groupby(ob):
    ids = sorted(grp.index); U |= set(rng.choice(ids, int(round(0.2 * len(ids))), replace=False))
log('rep', rep, 'unseen outlets', len(U), sorted(U))
tr = XB[(XB.date < CUT) & ~XB.outlet_id.isin(U)]; te = XB[XB.date >= CUT]
P = te.set_index('delivery_id')[['svc', 'late', 'route_id', 'seq', 'outlet_id']].rename(columns={'svc': 'y_svc', 'late': 'y_late'})
P['unseen'] = P.outlet_id.isin(U)
first_unseen = P[P.unseen].groupby('route_id').seq.min()
P['seen_after_unseen'] = (~P.unseen) & (P.seq > P.route_id.map(first_unseen).fillna(1e9))
P['seen_pure'] = (~P.unseen) & ~P.route_id.isin(first_unseen.index)
m0 = fit_M0b(tr); p = pred_M0b(m0, te); P['M0b_svc'] = p.svc.values; P['M0b_late'] = p.late.values
crash = {}
for name, fixed in [('B', False), ('Bfix', True)]:
    try:
        m = fit_B(tr, g, fests, fixed=fixed); pb = pred_B(m, te); pb.index = te.delivery_id.values
        sfx = '' if name == 'B' else 'fix'
        for mm in (['M2', 'M3', 'M4'] if name == 'B' else ['M2', 'M4']):
            for k in ['svc', 'late']:
                P[f'{mm}{sfx}_{k}'] = pb[f'{mm}_{k}'].reindex(P.index).values
        if name == 'B':
            P['mu0'] = m['sim'].mu0(te.set_index('delivery_id').loc[P.index].reset_index())
        crash[name] = 'no'
    except Exception as e:
        crash[name] = f'yes: {type(e).__name__}: {e}'
    log('fitted', name, crash[name])
try:
    ma = fit_A(DA[(DA.date < CUT) & ~DA.outlet_id.astype(str).isin(U)], ts)
    pa = pred_A(ma, DA[DA.date >= CUT], ts).set_index('delivery_id')
    P['Alite_svc'] = pa.Alite_svc.reindex(P.index).values; P['Alite_late'] = pa.Alite_late.reindex(P.index).values
    crash['A'] = 'no'
except Exception as e:
    crash['A'] = f'yes: {type(e).__name__}: {e}'
log('fitted A', crash['A'])
P.to_pickle(CACHE / f'P_t1_rep{rep}.pkl')
rows = []
for sub in ['unseen', 'seen_after_unseen', 'seen_pure']:
    rows += score_all(P[P[sub]], None, dict(test='1_cold_start_outlet', scenario=sub, rep=rep))
R = pd.DataFrame(rows); R['crash_info'] = str(crash)
R.to_csv(OUT / f't1_rep{rep}.csv', index=False)
print(R.round(4).to_string())
log('done')
