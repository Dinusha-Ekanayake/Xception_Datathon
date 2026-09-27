"""Final 2B: decomposition (reefers <- chilled, ambient fleet <- ambient), lexicographic count > urgency > volume > fewer trips.
Joint optimality: chilled needs reefers (rule 2) so joint chilled <= max_chilled_on_reefers (21, proven OPTIMAL);
ambient <= 58 (S1-078 exceeds every vehicle's volume). Both bounds attained with disjoint fleets => 79 is the proven max."""
import t2b_cpsat as C
from t2b import check, write_sub, S
from ortools.sat.python import cp_model
import pandas as pd, json
OA, VA = C.orders, C.veh

def lex(order_mask, veh_mask, stages, force_in=(), force_out=(), tl=60):
    C.orders = OA[order_mask].reset_index(drop=True); C.veh = VA[veh_mask].reset_index(drop=True)
    C.groups = sorted(set(C.orders.grp))
    fin = [C.orders.index[C.orders.order_ref == r][0] for r in force_in if r in set(C.orders.order_ref)]
    fout = [C.orders.index[C.orders.order_ref == r][0] for r in force_out if r in set(C.orders.order_ref)]
    fixed = []; vals = {}
    for name in stages:
        m, x, served, n, prio, vol, trips = C.build(force_in=fin, force_out=fout)
        E = dict(count=n, priority=prio, volume=vol, trips=trips)
        for nm, v in fixed:
            m.Add(E[nm] <= v) if nm == 'trips' else m.Add(E[nm] >= v)
        m.Minimize(E[name]) if name == 'trips' else m.Maximize(E[name])
        s = cp_model.CpSolver(); s.parameters.max_time_in_seconds = tl; s.parameters.num_workers = 4
        st = s.Solve(m)
        if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE): return None, {'status': s.StatusName(st)}
        vals[name] = (int(round(s.ObjectiveValue())), s.StatusName(st))
        fixed.append((name, int(round(s.ObjectiveValue()))))
    sol = C.orders[['scenario', 'order_ref', 'outlet_id']].copy(); sol['decision'] = 'deferred'; sol['vehicle_id'] = ''; sol['trip_id'] = ''
    for (i, k, t), var in x.items():
        if s.Value(var): sol.loc[i, ['decision', 'vehicle_id', 'trip_id']] = ['served', C.veh.loc[k, 'vehicle_id'], str(t)]
    return sol, vals

if __name__ == '__main__':
    chil = OA.temp_requirement == 'chilled'
    solc, vc = lex(chil, VA.temp == 'reefer', ['count', 'priority', 'volume', 'trips'])
    sola, va = lex(~chil, VA.temp == 'ambient', ['count', 'priority', 'volume', 'trips'])
    print('chilled', vc, 'ambient', va)
    sol = pd.concat([solc, sola]); errs, tr = check(sol)
    print('checker errors:', errs)
    out = write_sub(sol); print(out.decision.value_counts())
    tr.sort_values(['vehicle_id', 'trip_id']).to_csv('t2b_trips.csv', index=False)
    print(tr.sort_values(['vehicle_id', 'trip_id']).to_string())
    m = out.merge(S, on=['scenario', 'order_ref', 'outlet_id'])
    d = m[m.decision == 'deferred']
    print(d[['order_ref', 'outlet_id', 'brand', 'district', 'temp_requirement', 'parking_constraint', 'order_volume_m3', 'order_weight_kg', 'deferred_yesterday', 'days_since_last_served']].to_string())
    # cost of each chosen chilled deferral: force it in, re-maximise chilled count
    rows = []
    for r in d[d.temp_requirement == 'chilled'].order_ref:
        s2, v2 = lex(chil, VA.temp == 'reefer', ['count', 'priority'], force_in=[r])
        rows.append(dict(order_ref=r, max_chilled_if_forced=v2.get('count', (None,))[0], prio_if_forced=v2.get('priority', (None,))[0]))
    print(pd.DataFrame(rows).to_string()); print('baseline chilled count/prio', vc['count'], vc['priority'])
    # alternative policies for comparison
    for nm, st in [('max_volume_first', ['volume', 'count']), ('priority_first', ['priority', 'count'])]:
        s3, v3 = lex(chil, VA.temp == 'reefer', st); print(nm, v3)
    json.dump(dict(chilled=vc, ambient=va, forced=rows), open('t2b_final_vals.json', 'w'), indent=1)
