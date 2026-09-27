"""My Task 1 pipeline with vs without road_conditions (disruption_index := 100 everywhere); plus trend-feature check."""
import sys, json, t1_models as M
from t1_models import *
fold = sys.argv[1]
d = pd.to_datetime(M.df.date); trn = M.df.split == 'train'
F = {'F1': ('2026-01-03', '2026-02-14'), 'F2': ('2025-02-17', '2025-03-29')}[fold]
out = {}
for variant in ['no_rc', 'trend']:
    df = M.df.copy()
    if variant == 'no_rc':
        df['disruption_index'] = 100.0
        df['tmult'] = 100.0 / df.speed_dep
        df['exp_extra_travel'] = df.planned_travel_duration_min * (df.tmult - 1)
        df['cum_exp_extra_travel'] = df.groupby('route_id').exp_extra_travel.cumsum()
    tr = df[trn & (d < F[0])].copy(); ev = df[trn & (d >= F[0]) & (d <= F[1])].copy()
    if variant == 'trend':
        for z in (tr, ev): z['trend'] = (pd.to_datetime(z.date) - pd.Timestamp('2024-01-01')).dt.days / 365
        f0 = FEAT; f1 = FEAT + ['trend']
        for nm, f in [('lgb_l2_notrend', f0), ('lgb_l2_trend', f1)]:
            p = lgb.LGBMRegressor(**PR).fit(tr[f], tr.service_min).predict(ev[f]); out[nm] = reg_metrics(ev.service_min, p)
        continue
    tr, ev = add_sim(tr, ev)
    R = reg_models(tr, ev, sim=False); Cc = clf_models(tr, ev, sim=True)
    out['no_rc_svc_ens'] = reg_metrics(ev.service_min.values, R['ens_l2'])
    out['no_rc_sim_raw'] = clf_metrics(ev.late.values, ev.sim_p_late.values)
    out['no_rc_ens+sim'] = clf_metrics(ev.late.values, Cc['ens'])
    out['no_rc_final'] = clf_metrics(ev.late.values, np.clip(0.5 * ev.sim_p_late.values + 0.5 * Cc['ens'], .002, .998))
    ev[['delivery_id']].assign(noRC_late=np.clip(0.5 * ev.sim_p_late.values + 0.5 * Cc['ens'], .002, .998), noRC_svc=R['ens_l2']).to_pickle(f'ablate_rc_{fold}.pkl')
print(json.dumps(out, indent=1)); json.dump(out, open(f'ablate_{fold}.json', 'w'), indent=1)
