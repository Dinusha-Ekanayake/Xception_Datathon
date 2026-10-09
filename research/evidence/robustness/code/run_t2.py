"""Test 2: unseen district (in the general tables, absent from training)."""
from common import *
import traceback
D = load(); g, fests = D['g'], D['fests']; ts = g['traffic_speed']
CUT = '2025-10-01'; XB, DA = D['XB'], D['DA']
DIST = sys.argv[1] if len(sys.argv) > 1 else 'Kurunegala'
tr = XB[(XB.date < CUT) & (XB.district != DIST)]; te = XB[XB.date >= CUT]
P = te.set_index('delivery_id')[['svc', 'late', 'district']].rename(columns={'svc': 'y_svc', 'late': 'y_late'})
m0 = fit_M0b(tr); p = pred_M0b(m0, te); P['M0b_svc'] = p.svc.values; P['M0b_late'] = p.late.values
crash = {}
for name, fixed in [('B', False), ('Bfix', True)]:
    sfx = '' if name == 'B' else 'fix'
    try:
        m = fit_B(tr, g, fests, fixed=fixed)
    except Exception as e:
        crash[name + '_fit'] = f'{type(e).__name__}: {e}'; log(name, 'fit crash', crash[name + '_fit']); continue
    try:
        pb = pred_B(m, te); pb.index = te.delivery_id.values
        for mm in ['M2', 'M3', 'M4']:
            for k in ['svc', 'late']:
                P[f'{mm}{sfx}_{k}'] = pb[f'{mm}_{k}'].reindex(P.index).values
        crash[name] = 'no'
    except Exception as e:
        crash[name] = f'yes: {type(e).__name__}: {e!r}'; traceback.print_exc()
        # M3 needs no simulator: score it anyway
        Z = task1_b.prep(te, m['cats'])
        P['M3_late'] = pd.Series(m['late_direct'].predict(Z), index=te.delivery_id.values).reindex(P.index).values
        P['M3_svc'] = pd.Series(0.5 * (m['m3_l1'].predict(Z) + m['m3_l2'].predict(Z)), index=te.delivery_id.values).reindex(P.index).values
    log(name, crash[name])
try:
    ma = fit_A(DA[(DA.date < CUT) & (DA.district.astype(str) != DIST)], ts)
    pa = pred_A(ma, DA[DA.date >= CUT], ts).set_index('delivery_id')
    P['Alite_svc'] = pa.Alite_svc.reindex(P.index).values; P['Alite_late'] = pa.Alite_late.reindex(P.index).values
    P['Alite_psim'] = pa.Alite_psim.reindex(P.index).values
    crash['A'] = 'no'
except Exception as e:
    crash['A'] = f'yes: {type(e).__name__}: {e!r}'; traceback.print_exc()
log('A', crash['A'])
P.to_pickle(CACHE / f'P_t2_{DIST}.pkl')
rows = []
for sub, msk in [('unseen_district', P.district == DIST), ('other_districts', P.district != DIST)]:
    rows += score_all(P[msk], None, dict(test='2_unseen_district', scenario=f'{sub} ({DIST})'))
R = pd.DataFrame(rows); R['crash_info'] = str(crash)
R.to_csv(OUT / f't2_{DIST}.csv', index=False)
print(R.round(4).to_string()); log('done')
