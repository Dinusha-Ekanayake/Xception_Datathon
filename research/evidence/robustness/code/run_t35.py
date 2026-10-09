"""Tests 3 (missing / stale road feed), 4 in-split shift subsets (monsoon vs dry, Dec-Jan festival ramp), 5 (input noise).
Uses the main-split models cached by run_main.py (train < 2025-10-01)."""
from common import *
import copy
D = load(); g0, fests = D['g'], D['fests']; t = D['t']
CUT = '2025-10-01'
P = pd.read_pickle(CACHE / 'P_main.pkl')
mB, mBn, mA, mAn, mBf = [loadc(f'main_{k}.pkl') for k in ['B', 'Bn', 'A', 'An', 'Bfix']]
ltr = t['ltr'][t['ltr'].date >= CUT]; dtr = t['dtr'][t['dtr'].route_id.isin(ltr.route_id)]


def build(g):
    xb = features_b.build([('train', dtr, ltr)], g)
    xa = features_a.build([('train', ltr)], [dtr], g)
    return xb, xa


def predict_all(g, mb=mB, ma=mA, ts=None, sim_st=None, tag=''):
    xb, xa = build(g)
    m = mb
    if sim_st is not None:
        m = dict(mb); m['sim'] = copy.copy(mb['sim']); m['sim'].st = sim_st
    pb = pred_B(m, xb); pb.index = xb.delivery_id.values
    pa = pred_A(ma, xa, ts if ts is not None else g['traffic_speed']).set_index('delivery_id')
    Q = P[['y_svc', 'y_late']].copy()
    for mm in ['M2', 'M3', 'M4']:
        for k in ['svc', 'late']:
            Q[f'{mm}_{k}'] = pb[f'{mm}_{k}'].reindex(Q.index).values
    Q['Alite_svc'] = pa.Alite_svc.reindex(Q.index).values; Q['Alite_late'] = pa.Alite_late.reindex(Q.index).values
    return Q


rows = []
base_cols = {mm: (P[mm + '_svc'], P[mm + '_late']) for mm in ['M0b', 'M2', 'M3', 'M4', 'Alite']}
for mm, (s, l) in base_cols.items():
    rows.append(dict(test='0_reference', scenario='main split, full feed', model=mm, **metrics(P.y_svc, s, P.y_late, l)))
# ---------------- test 3
for mm in ['M2', 'M3', 'M4', 'Alite']:
    rows.append(dict(test='3_missing_feed', scenario='a: fallback model (train+predict disruption=100)', model=mm,
                     **metrics(P.y_svc, P[mm + '_fallback_svc'], P.y_late, P[mm + '_fallback_late'])))
rc = g0['road_conditions'].copy()
hist_mean = rc[rc.date < CUT].groupby('district').disruption_index.mean()
scen = {}
r_b = rc.copy(); r_b.loc[r_b.date >= CUT, 'disruption_index'] = 100.0; scen['b: full model, feed missing -> 100 at prediction'] = r_b
r_c = rc.copy(); msk = r_c.date >= CUT; r_c.loc[msk, 'disruption_index'] = r_c.loc[msk, 'district'].map(hist_mean); scen['c: full model, district historical mean'] = r_c
r_d = rc.sort_values(['district', 'date']).copy(); prev = r_d.groupby('district').disruption_index.shift(1)
r_d.loc[r_d.date >= CUT, 'disruption_index'] = prev[r_d.date >= CUT]; scen['d: full model, stale feed (previous day)'] = r_d
for name, r in scen.items():
    g = dict(g0); g['road_conditions'] = r
    Q = predict_all(g)
    for mm in ['M2', 'M3', 'M4', 'Alite']:
        rows.append(dict(test='3_missing_feed', scenario=name, model=mm, **metrics(Q.y_svc, Q[mm + '_svc'], Q.y_late, Q[mm + '_late'])))
    log('t3', name)
# ---------------- test 4 (in-split subsets)
for sub, msk in [('monsoon months (Oct-Nov 2025)', P.monsoon == 1), ('dry months (Dec 2025-Feb 2026)', P.monsoon == 0),
                 ('festival ramp days Dec 2025-Jan 2026 (christmas, thai pongal)', (P.festival_ramp > 0) & (P.date >= '2025-12-01')),
                 ('non-ramp days Dec 2025-Feb 2026', (P.festival_ramp == 0) & (P.date >= '2025-12-01')),
                 ('festival ramp days Oct 2025 (deepavali)', (P.festival_ramp > 0) & (P.date < '2025-11-01'))]:
    for mm, (s, l) in base_cols.items():
        rows.append(dict(test='4_shift', scenario=sub, model=mm, **metrics(P.y_svc[msk], s[msk], P.y_late[msk], l[msk])))
log('t4 done')
# ---------------- test 5
ts0 = g0['traffic_speed']
Pbase = predict_all(g0)                       # identical inputs, re-simulated (checks MC noise = same seeds -> same)
for seed in [0, 1]:
    rng = np.random.default_rng(seed)
    fac = pd.DataFrame([(d, h, rng.uniform(0.9, 1.1)) for d in ts0.district.unique() for h in range(24)], columns=['district', 'hour', 'f'])
    ts1 = ts0.merge(fac, on=['district', 'hour']); ts1['speed_index'] = ts1.speed_index * ts1.f; ts1 = ts1.drop(columns='f')
    rc1 = rc.copy(); msk = rc1.date >= CUT
    rc1.loc[msk, 'disruption_index'] = (rc1.loc[msk, 'disruption_index'] + rng.uniform(-5, 5, msk.sum())).clip(lower=5)
    for name, tsx, rcx in [('speed x U(0.9,1.1) per district-hour', ts1, rc), ('disruption + U(-5,5) per district-day', ts0, rc1),
                           ('both', ts1, rc1)]:
        g = dict(g0); g['traffic_speed'] = tsx; g['road_conditions'] = rcx
        Q = predict_all(g, ts=tsx, sim_st=simulator.SpeedTable(tsx))
        for mm in ['M2', 'M3', 'M4', 'Alite']:
            d = (Q[mm + '_late'] - Pbase[mm + '_late']).abs()
            rows.append(dict(test='5_input_noise', scenario=f'{name} (seed {seed})', model=mm,
                             mean_abs_dP=d.mean(), p95_abs_dP=d.quantile(.95),
                             **metrics(Q.y_svc, Q[mm + '_svc'], Q.y_late, Q[mm + '_late'])))
        log('t5', name, seed)
R = pd.DataFrame(rows); R['crashed'] = 'no'
R.to_csv(OUT / 't35.csv', index=False)
print(R.round(4).to_string()); log('done')
