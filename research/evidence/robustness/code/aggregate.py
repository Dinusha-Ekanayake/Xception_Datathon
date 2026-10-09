"""Collects all test outputs into out/robustness_results.csv and out/fixes_results.csv."""
from common import *
pd.set_option('display.width', 250)
Pm = pd.read_pickle(CACHE / 'P_main.pkl')
ALL = ['M0b', 'M2', 'M3', 'M4', 'Alite', 'M2fix', 'M4fix']
rows = []
# ---- test 1
for rep in range(3):
    f = CACHE / f'P_t1_rep{rep}.pkl'
    if not f.exists():
        continue
    P = pd.read_pickle(f); ci = pd.read_csv(OUT / f't1_rep{rep}.csv').crash_info.iloc[0]
    for sub in ['unseen', 'seen_after_unseen', 'seen_pure']:
        Q = P[P[sub]]; M = Pm.loc[Q.index]
        for mm in ALL:
            if mm + '_late' not in Q:
                continue
            r = metrics(Q.y_svc, Q[mm + '_svc'], Q.y_late, Q[mm + '_late'])
            ref_m = mm if mm + '_late' in M else mm.replace('fix', '')
            ref = metrics(M.y_svc, M[ref_m + '_svc'], M.y_late, M[ref_m + '_late'])
            rows.append(dict(test='1_cold_start_outlet', scenario={'unseen': 'unseen-outlet stops', 'seen_after_unseen': 'seen stops downstream of an unseen stop (contamination)', 'seen_pure': 'seen stops on routes with no unseen outlet'}[sub],
                             rep=rep, model=mm, crashed='no', **r, ref_logloss=ref['logloss'], ref_svc_MAE=ref['svc_MAE'],
                             d_logloss=r['logloss'] - ref['logloss'], d_svc_MAE=r['svc_MAE'] - ref['svc_MAE'],
                             notes='ref = same rows, main-split model trained with all outlets seen'))
# ---- test 2
for f in OUT.glob('t2_*.csv'):
    R = pd.read_csv(f); dist = f.stem[3:]; P = pd.read_pickle(CACHE / f'P_t2_{dist}.pkl'); ci = eval(R.crash_info.iloc[0])
    for sub, msk in [('unseen district ' + dist, P.district == dist), ('other districts', P.district != dist)]:
        Q = P[msk]; M = Pm.loc[Q.index]
        for mm in ALL + ['M3fix']:
            if mm + '_late' not in Q:
                continue
            r = metrics(Q.y_svc, Q[mm + '_svc'], Q.y_late, Q[mm + '_late'])
            ref_m = mm.replace('fix', '') if mm.replace('fix', '') + '_late' in M else mm
            ref = metrics(M.y_svc, M[ref_m + '_svc'], M.y_late, M[ref_m + '_late'])
            key = 'Bfix' if 'fix' in mm else ('A' if mm == 'Alite' else ('B' if mm in ['M2', 'M4'] else None))
            mname = 'Alite (district registered as category; default build crashes)' if mm == 'Alite' else mm
            rows.append(dict(test='2_unseen_district', scenario=sub, model=mname, crashed='no', **r, ref_logloss=ref['logloss'],
                             ref_svc_MAE=ref['svc_MAE'], d_logloss=r['logloss'] - ref['logloss'], d_svc_MAE=r['svc_MAE'] - ref['svc_MAE']))
        for k, v in ci.items():
            if v != 'no':
                for mm in (['M2', 'M4'] if k == 'B' else ['Alite'] if k == 'A' else ['M2fix', 'M4fix']):
                    rows.append(dict(test='2_unseen_district', scenario=sub, model=mm, crashed='yes', notes=v[:200]))
# ---- tests 3/4/5 (main split)
T = pd.read_csv(OUT / 't35.csv')
ref = {r.model: r for r in T[T.test == '0_reference'].itertuples()}
T['ref_logloss'] = T.model.map({k: v.logloss for k, v in ref.items()}); T['ref_svc_MAE'] = T.model.map({k: v.svc_MAE for k, v in ref.items()})
T['d_logloss'] = T.logloss - T.ref_logloss; T['d_svc_MAE'] = T.svc_MAE - T.ref_svc_MAE
rows += T.to_dict('records')
# ---- test 4a Avurudu (separate split)
f = CACHE / 'P_split_avurudu2025.pkl'
if f.exists():
    P = pd.read_pickle(f)
    ramp = (P.festival_ramp > 0) & (P.date >= '2025-04-05') & (P.date <= '2025-04-14')
    for sub, msk in [('Avurudu ramp days 2025-04-05..14 (train < 2025-03-01)', ramp), ('non-ramp days Mar-Apr 2025 (same model)', ~ramp)]:
        for mm in ['M0b', 'M2', 'M3', 'M4', 'Alite', 'M2fix', 'M4fix']:
            rows.append(dict(test='4_shift', scenario=sub, model=mm, crashed='no', **metrics(P.y_svc[msk], P[mm + '_svc'][msk], P.y_late[msk], P[mm + '_late'][msk])))
# ---- test 6
E = pd.read_csv(OUT / 't6.csv'); rows += E.to_dict('records')
R = pd.DataFrame(rows)
R.loc[R.crashed.isna(), 'crashed'] = 'no'
cols = ['test', 'scenario', 'model', 'rep', 'crashed', 'n', 'logloss', 'AUC', 'svc_MAE', 'svc_bias', 'mean_p', 'late_rate', 'ref_logloss',
        'd_logloss', 'ref_svc_MAE', 'd_svc_MAE', 'mean_abs_dP', 'p95_abs_dP', 'n_nan', 'route_p_late', 'route_p_sim', 'route_svc', 'error', 'warnings', 'notes']
R = R[[c for c in cols if c in R]]
# mean over cold-start reps
c1 = R[R.test == '1_cold_start_outlet']
if len(c1):
    mean1 = c1.groupby(['test', 'scenario', 'model'], as_index=False)[['n', 'logloss', 'AUC', 'svc_MAE', 'svc_bias', 'mean_p', 'late_rate', 'ref_logloss', 'd_logloss', 'ref_svc_MAE', 'd_svc_MAE']].mean()
    mean1['rep'] = 'mean of 3'; mean1['crashed'] = 'no'
    R = pd.concat([R, mean1], ignore_index=True)
R.to_csv(OUT / 'robustness_results.csv', index=False)
num = ['logloss', 'AUC', 'svc_MAE', 'svc_bias', 'mean_p', 'ref_logloss', 'd_logloss', 'd_svc_MAE', 'mean_abs_dP', 'p95_abs_dP']
S = R[~R.test.isin(['6_edge_cases'])]
S = S[(S.test != '1_cold_start_outlet') | (S.rep.astype(str) == 'mean of 3')]
print(S[['test', 'scenario', 'model', 'crashed', 'n'] + [c for c in num if c in S]].round(4).to_string())

# ================================================================ fixes_results.csv
F = []
def add(test, scen, model, r, **kw):
    F.append(dict(test=test, scenario=scen, model=model, **{k: r.get(k) for k in ['n', 'logloss', 'AUC', 'svc_MAE', 'svc_bias', 'mean_p']}, **kw))
P = pd.read_pickle(CACHE / 'P_split_normal2026.pkl')
for mm in ['M2', 'M2fix', 'M4', 'M4fix', 'Alite']:
    add('7_normal_fold', 'train < 2026-01-01, test 2026-01-01..02-14', mm, metrics(P.y_svc, P[mm + '_svc'], P.y_late, P[mm + '_late']), crashed='no')
m1 = R[(R.test == '1_cold_start_outlet') & (R.rep.astype(str) == 'mean of 3')]
for r in m1.itertuples():
    if r.model in ['M2', 'M2fix', 'M4', 'M4fix', 'Alite', 'M0b', 'M3']:
        F.append(dict(test='1_cold_start_outlet (mean of 3 reps)', scenario=r.scenario, model=r.model, n=r.n, logloss=r.logloss, AUC=r.AUC,
                      svc_MAE=r.svc_MAE, svc_bias=r.svc_bias, mean_p=r.mean_p, d_logloss_vs_seen=r.d_logloss, crashed='no'))
t2 = R[(R.test == '2_unseen_district')]
for r in t2.itertuples():
    F.append(dict(test='2_unseen_district', scenario=r.scenario, model=r.model, n=r.n, logloss=r.logloss, AUC=r.AUC, svc_MAE=r.svc_MAE,
                  svc_bias=r.svc_bias, mean_p=r.mean_p, d_logloss_vs_seen=r.d_logloss, crashed=r.crashed, notes=r.notes))
t3 = R[(R.test == '3_missing_feed') & (R.model == 'M4')]
for r in t3.itertuples():
    F.append(dict(test='3_missing_feed (fix iii policy choice, M4)', scenario=r.scenario, model='M4', n=r.n, logloss=r.logloss, AUC=r.AUC,
                  svc_MAE=r.svc_MAE, crashed='no', notes='chosen: (a) when the whole feed is down; (c) district mean for isolated missing rows (features_b_fix)'))
e = R[(R.test == '6_edge_cases') & R.scenario.isin(['outlet_id missing from outlets.csv', 'district missing from all general tables',
                                                     'road_conditions row missing for route district-date', 'baseline (20 routes unmodified)'])]
for r in e.itertuples():
    F.append(dict(test='6_edge_cases (fix iii guards)', scenario=r.scenario, model=r.model, crashed=r.crashed,
                  notes=f'route P(late) by stop={r.route_p_late}; P_sim={r.route_p_sim}; err={r.error}'))
pd.DataFrame(F).to_csv(OUT / 'fixes_results.csv', index=False)
print(pd.DataFrame(F).drop(columns=['notes'], errors='ignore').round(4).to_string())
