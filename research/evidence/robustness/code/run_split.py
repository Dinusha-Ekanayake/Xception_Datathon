"""Generic split fit: py run_split.py <tag> <train_end_exclusive> <test_start> <test_end_inclusive>
Fits M0b, B, Bfix, A-lite and writes per-row predictions (used for test 4a Avurudu and test 7 normal fold)."""
from common import *
tag, CUT, T0_, T1_ = sys.argv[1:5]
D = load(); g, fests = D['g'], D['fests']; ts = g['traffic_speed']; XB, DA = D['XB'], D['DA']
tr = XB[XB.date < CUT]; te = XB[(XB.date >= T0_) & (XB.date <= T1_)]
P = te.set_index('delivery_id')[['svc', 'late', 'date', 'festival_ramp', 'monsoon', 'outlet_id']].rename(columns={'svc': 'y_svc', 'late': 'y_late'})
m0 = fit_M0b(tr); p = pred_M0b(m0, te); P['M0b_svc'] = p.svc.values; P['M0b_late'] = p.late.values
for name, fixed in [('B', False), ('Bfix', True)]:
    m = fit_B(tr, g, fests, fixed=fixed); pb = pred_B(m, te); pb.index = te.delivery_id.values
    sfx = '' if name == 'B' else 'fix'
    for mm in ['M2', 'M3', 'M4']:
        for k in ['svc', 'late']:
            P[f'{mm}{sfx}_{k}'] = pb[f'{mm}_{k}'].reindex(P.index).values
    log(name)
ma = fit_A(DA[DA.date < CUT], ts); pa = pred_A(ma, DA[(DA.date >= T0_) & (DA.date <= T1_)], ts).set_index('delivery_id')
P['Alite_svc'] = pa.Alite_svc.reindex(P.index).values; P['Alite_late'] = pa.Alite_late.reindex(P.index).values
P.to_pickle(CACHE / f'P_split_{tag}.pkl')
R = pd.DataFrame(score_all(P, None, dict(scenario=tag)))
print(R.round(4).to_string()); log('done')
