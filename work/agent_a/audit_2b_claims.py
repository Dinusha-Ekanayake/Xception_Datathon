import pandas as pd
import t2b_cpsat as C
from t2b import S, V
from ortools.sat.python import cp_model
sub = pd.read_csv('/home/user/Temp/datathon/submissions/submission_task2b.csv', dtype=str, keep_default_na=False).merge(S, on=['order_ref', 'outlet_id'])
vo = S[(S.temp_requirement == 'chilled') & (S.parking_constraint == 'van_only')]
print('van-only chilled kg', round(vo.order_weight_kg.sum(), 1), list(vo.order_ref))
d = sub[sub.decision == 'deferred']
for o in d[d.temp_requirement == 'chilled'].outlet_id:
    x = sub[(sub.outlet_id == o) & (sub.temp_requirement == 'ambient')]
    print(o, 'ambient orders', len(x), 'served', (x.decision == 'served').sum(), 'days_since', d[d.outlet_id == o].days_since_last_served.tolist())
OA = C.orders.copy(); chil = OA.temp_requirement == 'chilled'
base = C.veh[C.veh.temp == 'reefer']
for add in [[], ['VEH004'], ['VEH004', 'VEH005']]:
    extra = V[V.vehicle_id.isin(add)].assign(scenario='S1', status='available')
    vv = pd.concat([base, extra[base.columns]], ignore_index=True)
    res = []
    for obj in ['count', 'volume']:
        C.orders = OA[chil].reset_index(drop=True); C.veh = vv.reset_index(drop=True); C.groups = sorted(set(C.orders.grp))
        m, x, served, n, prio, vol, trips = C.build()
        m.Maximize(n if obj == 'count' else vol)
        s = cp_model.CpSolver(); s.parameters.max_time_in_seconds = 60; s.parameters.num_workers = 4
        st = s.Solve(m); ids = [i for i in served if s.Value(served[i])]
        res.append((obj, s.StatusName(st), len(ids), round(C.orders.loc[ids, 'order_volume_m3'].sum(), 2)))
    print('added', add, res)
