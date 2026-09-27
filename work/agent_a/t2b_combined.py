"""Combined A+B 2B policy: L0 serve all deferred_yesterday; L0b serve all van-only chilled (only 1 vehicle can reach them);
L1 max orders; L2 max chilled volume; L3 fewest trips. Ambient Fresh trips capped at 5 stops (B's window-realism fix)."""
import t2b_cpsat as C
from t2b import check, write_sub, S
from ortools.sat.python import cp_model
import pandas as pd, sys
OA, VA = C.orders, C.veh
def lex(order_mask, veh_mask, stages, force_in=(), max_fresh_stops=None, tl=90):
    C.orders = OA[order_mask].reset_index(drop=True); C.veh = VA[veh_mask].reset_index(drop=True); C.groups = sorted(set(C.orders.grp))
    fin = [i for i in range(len(C.orders)) if C.orders.loc[i, 'order_ref'] in set(force_in)]
    fixed = []; vals = {}
    for name in stages:
        m, x, served, n, prio, vol, trips = C.build(force_in=fin)
        if max_fresh_stops:
            for k in range(len(C.veh)):
                for t in (1, 2):
                    xs = [v for (i, kk, tt), v in x.items() if kk == k and tt == t and C.orders.loc[i, 'brand'] == 'Fresh']
                    if xs: m.Add(sum(xs) <= max_fresh_stops)
        E = dict(count=n, volume=vol, trips=trips, priority=prio)
        for nm, v in fixed: m.Add(E[nm] <= v) if nm == 'trips' else m.Add(E[nm] >= v)
        m.Minimize(E[name]) if name == 'trips' else m.Maximize(E[name])
        s = cp_model.CpSolver(); s.parameters.max_time_in_seconds = tl; s.parameters.num_workers = 4
        st = s.Solve(m); vals[name] = (int(round(s.ObjectiveValue())), s.StatusName(st)); fixed.append((name, vals[name][0]))
    sol = C.orders[['scenario', 'order_ref', 'outlet_id']].copy(); sol['decision'] = 'deferred'; sol['vehicle_id'] = ''; sol['trip_id'] = ''
    for (i, k, t), var in x.items():
        if s.Value(var): sol.loc[i, ['decision', 'vehicle_id', 'trip_id']] = ['served', C.veh.loc[k, 'vehicle_id'], str(t)]
    return sol, vals
chil = OA.temp_requirement == 'chilled'
must = OA[(OA.deferred_yesterday == 1) | (chil & (OA.parking_constraint == 'van_only'))].order_ref.tolist()
solc, vc = lex(chil, VA.temp == 'reefer', ['count', 'volume', 'trips'], force_in=must, max_fresh_stops=5)
sola, va = lex(~chil, VA.temp == 'ambient', ['count', 'priority', 'volume', 'trips'], force_in=must, max_fresh_stops=5)
print('chilled', vc, 'ambient', va)
sol = pd.concat([solc, sola]); errs, tr = check(sol); print('checker errors', errs)
out = write_sub(sol, 'submission_task2b_combined.csv')
m = out.merge(S, on=['scenario', 'order_ref', 'outlet_id']); sv = m[m.decision == 'served']
print('served', len(sv), 'chilled', (sv.temp_requirement == 'chilled').sum(), 'chl m3', round(sv[sv.temp_requirement == 'chilled'].order_volume_m3.sum(), 2),
      'tot m3', round(sv.order_volume_m3.sum(), 2), 'trips', len(tr), 'deferred', m[m.decision == 'deferred'].order_ref.tolist())
