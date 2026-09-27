"""Road-conditions ablation (light: sim + LightGBM only, same config with/without RC) + trend-feature check."""
import sys, json, t1_models as M
from t1_models import *
fold = sys.argv[1]
d = pd.to_datetime(M.df.date); trn = M.df.split == 'train'
F = {'F1': ('2026-01-03', '2026-02-14'), 'F2': ('2025-02-17', '2025-03-29')}[fold]
out = {}
for variant in ['with_rc', 'no_rc']:
    df = M.df.copy()
    if variant == 'no_rc':
        df['disruption_index'] = 100.0
        df['tmult'] = 100.0 / df.speed_dep
        df['exp_extra_travel'] = df.planned_travel_duration_min * (df.tmult - 1)
        df['cum_exp_extra_travel'] = df.groupby('route_id').exp_extra_travel.cumsum()
    tr = df[trn & (d < F[0])].copy(); ev = df[trn & (d >= F[0]) & (d <= F[1])].copy()
    if variant == 'with_rc':
        for z in (tr, ev): z['trend'] = (pd.to_datetime(z.date) - pd.Timestamp('2024-01-01')).dt.days / 365
        for nm, f in [('svc_lgb_l2_notrend', FEAT), ('svc_lgb_l2_trend', FEAT + ['trend'])]:
            p = lgb.LGBMRegressor(**PR).fit(tr[f], tr.service_min).predict(ev[f]); out[nm] = reg_metrics(ev.service_min.values, p)
    tr, ev = add_sim(tr, ev)
    f = FEAT + SIM
    p = lgb.LGBMRegressor(**PR).fit(tr[FEAT], tr.service_min).predict(ev[FEAT]); out[f'{variant}_svc_lgb'] = reg_metrics(ev.service_min.values, p)
    c = lgb.LGBMClassifier(**PC).fit(tr[f], tr.late).predict_proba(ev[f])[:, 1]
    out[f'{variant}_late_sim_raw'] = clf_metrics(ev.late.values, ev.sim_p_late.values)
    out[f'{variant}_late_lgb+sim'] = clf_metrics(ev.late.values, c)
    out[f'{variant}_late_.5sim+.5lgb'] = clf_metrics(ev.late.values, np.clip(0.5 * ev.sim_p_late.values + 0.5 * c, .002, .998))
    print(variant, {k: v for k, v in out.items() if k.startswith(variant) or 'trend' in k}, flush=True)
json.dump(out, open(f'ablate_{fold}.json', 'w'), indent=1)
