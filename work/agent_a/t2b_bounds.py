"""Reconcile binding constraint: max chilled (orders, m3) on reefers under relaxations."""
import t2b_cpsat as C, t2b
from ortools.sat.python import cp_model
import pandas as pd
OA, VA = C.orders.copy(), C.veh.copy()
chil = OA.temp_requirement == 'chilled'
def solve(obj, no_time=False, no_cap=False, force_in=()):
    o = OA[chil].reset_index(drop=True).copy(); v = VA[VA.temp == 'reefer'].reset_index(drop=True).copy()
    dt_backup = C.DT.copy()
    if no_time:
        o['allow'] = 0; C.DT = C.DT.copy(); C.DT[['depot_to_district_freeflow_min', 'inter_stop_freeflow_min']] = 0; t2b.DT = C.DT
    if no_cap: v['volume_cap_m3'] = 1e4; v['weight_cap_kg'] = 1e6
    C.orders, C.veh, C.groups = o, v, sorted(set(o.grp))
    fin = [i for i in range(len(o)) if o.loc[i, 'order_ref'] in force_in]
    m, x, served, n, prio, vol, trips = C.build(force_in=fin)
    m.Maximize(n if obj == 'count' else vol)
    s = cp_model.CpSolver(); s.parameters.max_time_in_seconds = 60; s.parameters.num_workers = 4
    st = s.Solve(m)
    C.DT = dt_backup; t2b.DT = dt_backup
    served_ids = [i for i in served if s.Value(served[i])]
    return s.StatusName(st), len(served_ids), round(o.loc[served_ids, 'order_volume_m3'].sum(), 2)
rows = []
for nt, nc, lab in [(False, False, 'all rules'), (True, False, 'no time budget (capacity only)'), (False, True, 'no capacity (time only)')]:
    for obj in ['count', 'volume']:
        rows.append(dict(relaxation=lab, objective='max ' + obj, result=solve(obj, nt, nc)))
defY = OA[OA.deferred_yesterday == 1].order_ref.tolist()
rows.append(dict(relaxation='all rules + S1-083 forced', objective='max count', result=solve('count', force_in=defY)))
rows.append(dict(relaxation='all rules + S1-083 forced', objective='max volume', result=solve('volume', force_in=defY)))
print(pd.DataFrame(rows).to_string())
