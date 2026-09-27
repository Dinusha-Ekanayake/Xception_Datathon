"""Task 2B: peak-day fleet allocation as a MILP (PuLP/CBC) + independent feasibility checker."""
import sys, json
from common import *
import pulp

S = pd.read_csv(D + 'Test Data/task2b_peak_day_scenarios.csv')
F = pd.read_csv(D + 'Test Data/task2b_peak_day_fleet.csv')
V = pd.read_csv(D + 'General Data/vehicles.csv')
DT = pd.read_csv(D + 'General Data/district_travel.csv').set_index('district')
SA = pd.read_csv(D + 'General Data/service_allowance.csv').set_index(['brand', 'dock_type']).service_allowance_min
BUDGET = {'Fresh': 270, 'Style': 480, 'Tech': 480}
FAM = {'Fresh': 'fresh', 'Style': 'st', 'Tech': 'st'}   # budget family

S['allow'] = [SA[(b, d)] for b, d in zip(S.brand, S.dock_type)]
S['grp'] = list(zip(S.brand, S.district))
AV = F[F.status == 'available'].merge(V, on='vehicle_id')
SCEN_DEPOT = S.depot.unique().tolist()

def compatible(o, v):
    """rules 2,3,4 + physical capacity for a single order (rule 6 lower bound)."""
    if o.temp_requirement == 'chilled' and v.temp != 'reefer': return False
    if o.parking_constraint == 'van_only' and v.type != 'van': return False
    if o.depot != v.depot: return False
    if o.order_volume_m3 > v.volume_cap_m3 or o.order_weight_kg > v.weight_cap_kg: return False
    if DT.loc[o.district, 'depot_to_district_freeflow_min'] + o.allow > BUDGET[o.brand]: return False
    return True

def weight(o, scheme):
    if scheme == 'count': return 1.0
    if scheme == 'volume': return o.order_volume_m3
    # priority: every order is worth serving (base 100) -> maximise count first; urgency and perishability break ties
    w = 100.0
    w += 40.0 * o.deferred_yesterday                        # second consecutive miss is a service failure
    w += 10.0 * (o.days_since_last_served - 1)              # stock-out risk grows with days since last delivery
    if o.brand == 'Fresh' and o.temp_requirement == 'chilled': w += 15.0   # dairy/meat: perishable & festival-driven
    elif o.brand == 'Fresh': w += 8.0                       # produce: festival week, morning sales
    w += 1.0 * o.order_volume_m3                            # prefer moving more volume when otherwise equal
    return w

def solve(scheme='priority', force_in=(), force_out=(), time_limit=120, msg=False, min_trips_eps=0.01, min_served=None):
    orders = S.reset_index(drop=True)
    veh = AV.reset_index(drop=True)
    T = [1, 2]
    groups = sorted(set(orders.grp))
    prob = pulp.LpProblem('alloc', pulp.LpMaximize)
    x = {}
    for i, o in orders.iterrows():
        for k, v in veh.iterrows():
            if compatible(o, v):
                for t in T:
                    x[i, k, t] = pulp.LpVariable(f'x_{i}_{k}_{t}', cat='Binary')
    y = {(k, t, g): pulp.LpVariable(f'y_{k}_{t}_{groups.index(g)}', cat='Binary')
         for k in range(len(veh)) for t in T for g in groups}
    served = {i: pulp.lpSum(x[i, k, t] for (ii, k, t) in x if ii == i) for i in range(len(orders))}
    w = {i: weight(orders.loc[i], scheme) for i in range(len(orders))}
    prob += pulp.lpSum(w[i] * served[i] for i in served) - min_trips_eps * pulp.lpSum(y.values())
    for i in served:
        prob += served[i] <= 1                                                     # rule 5 (whole order, once)
    for i in force_in: prob += served[i] == 1
    if min_served is not None: prob += pulp.lpSum(served.values()) >= min_served
    for i in force_out: prob += served[i] == 0
    for k, v in veh.iterrows():
        for t in T:
            prob += pulp.lpSum(y[k, t, g] for g in groups) <= 1                      # one brand+district per trip (rule 1)
            xs = [(i, x[i, k, t]) for (i, kk, tt) in x if kk == k and tt == t]
            for i, var in xs:
                prob += var <= y[k, t, orders.loc[i, 'grp']]                        # rule 1
            prob += pulp.lpSum(orders.loc[i, 'order_volume_m3'] * var for i, var in xs) <= v.volume_cap_m3   # rule 6
            prob += pulp.lpSum(orders.loc[i, 'order_weight_kg'] * var for i, var in xs) <= v.weight_cap_kg
            # a used trip must carry >=1 order (keeps y honest for the time constraint)
            prob += pulp.lpSum(var for i, var in xs) >= pulp.lpSum(y[k, t, g] for g in groups)
        prob += pulp.lpSum(y[k, 1, g] for g in groups) >= pulp.lpSum(y[k, 2, g] for g in groups)  # symmetry
        # rule 7: time budgets per family. trip time = outbound - inter + sum_o (inter + allow)
        for fam in ['fresh', 'st']:
            terms = []
            for t in T:
                for g in groups:
                    if FAM[g[0]] == fam:
                        terms.append((DT.loc[g[1], 'depot_to_district_freeflow_min'] - DT.loc[g[1], 'inter_stop_freeflow_min']) * y[k, t, g])
                for (i, kk, tt), var in x.items():
                    if kk == k and tt == t and FAM[orders.loc[i, 'brand']] == fam:
                        terms.append((DT.loc[orders.loc[i, 'district'], 'inter_stop_freeflow_min'] + orders.loc[i, 'allow']) * var)
            prob += pulp.lpSum(terms) <= (270 if fam == 'fresh' else 480)
    status = prob.solve(pulp.PULP_CBC_CMD(msg=msg, timeLimit=time_limit, threads=4))
    sol = orders[['scenario', 'order_ref', 'outlet_id']].copy()
    sol['decision'] = 'deferred'; sol['vehicle_id'] = ''; sol['trip_id'] = ''
    for (i, k, t), var in x.items():
        if var.value() is not None and var.value() > 0.5:
            sol.loc[i, ['decision', 'vehicle_id', 'trip_id']] = ['served', veh.loc[k, 'vehicle_id'], str(t)]
    return sol, pulp.LpStatus[status], pulp.value(prob.objective)

# ---------------------------------------------------------------- independent checker
def check(sol):
    errs = []
    m = sol.merge(S, on=['scenario', 'order_ref', 'outlet_id'], how='left', validate='1:1')
    if len(sol) != len(S) or set(sol.order_ref) != set(S.order_ref): errs.append('row set mismatch')
    if not set(sol.decision) <= {'served', 'deferred'}: errs.append('bad decision values')
    d = m[m.decision == 'deferred']
    if ((d.vehicle_id.fillna('') != '') | (d.trip_id.fillna('').astype(str) != '')).any(): errs.append('deferred with vehicle/trip')
    s = m[m.decision == 'served'].copy()
    s['trip_id'] = s.trip_id.astype(str)
    if not s.trip_id.isin(['1', '2']).all(): errs.append('trip_id not 1/2')
    s = s.merge(V, on='vehicle_id', how='left', suffixes=('', '_v'))
    avail = set(F[F.status == 'available'].vehicle_id)
    if not s.vehicle_id.isin(avail).all(): errs.append(f'unavailable vehicle used: {set(s.vehicle_id) - avail}')
    for key, g in s.groupby(['vehicle_id', 'trip_id']):
        if g.brand.nunique() > 1 or g.district.nunique() > 1: errs.append(f'R1 mixed brand/district {key}')
        if ((g.temp_requirement == 'chilled') & (g.temp != 'reefer')).any(): errs.append(f'R2 chilled on non-reefer {key}')
        if ((g.parking_constraint == 'van_only') & (g.type != 'van')).any(): errs.append(f'R3 van_only on truck {key}')
        if (g.depot != g.depot_v).any(): errs.append(f'R4 depot mismatch {key}')
        if g.order_volume_m3.sum() > g.volume_cap_m3.iloc[0] + 1e-9: errs.append(f'R6 volume {key} {g.order_volume_m3.sum():.2f}>{g.volume_cap_m3.iloc[0]}')
        if g.order_weight_kg.sum() > g.weight_cap_kg.iloc[0] + 1e-9: errs.append(f'R6 weight {key}')
    if s.order_ref.duplicated().any(): errs.append('R5 order assigned twice')
    trips = []
    for (vid, tid), g in s.groupby(['vehicle_id', 'trip_id']):
        dist = g.district.iloc[0]; b = g.brand.iloc[0]
        tm = DT.loc[dist, 'depot_to_district_freeflow_min'] + DT.loc[dist, 'inter_stop_freeflow_min'] * (len(g) - 1) + g.allow.sum()
        trips.append(dict(vehicle_id=vid, trip_id=tid, brand=b, district=dist, n=len(g), minutes=tm,
                          vol=g.order_volume_m3.sum(), cap_vol=g.volume_cap_m3.iloc[0], wt=g.order_weight_kg.sum(),
                          cap_wt=g.weight_cap_kg.iloc[0], chilled=(g.temp_requirement == 'chilled').sum(), vtype=g.type.iloc[0], vtemp=g.temp.iloc[0]))
    tr = pd.DataFrame(trips)
    if len(tr):
        for vid, g in tr.groupby('vehicle_id'):
            if len(g) > 2: errs.append(f'R7 >2 trips {vid}')
            fm = g[g.brand == 'Fresh'].minutes.sum(); st = g[g.brand != 'Fresh'].minutes.sum()
            if fm > 270: errs.append(f'R7 fresh budget {vid} {fm}')
            if st > 480: errs.append(f'R7 style/tech budget {vid} {st}')
    return errs, tr

def write_sub(sol, path='submission_task2b.csv'):
    tmpl = pd.read_csv(D + 'Submission Templates/submission_task2b.csv')[['scenario', 'order_ref', 'outlet_id']]
    out = tmpl.merge(sol, on=['scenario', 'order_ref', 'outlet_id'], how='left', validate='1:1')
    out.to_csv(path, index=False)
    return out

if __name__ == '__main__':
    res = {}
    # 1) unavoidable deferrals: orders that no available vehicle can carry even alone
    single = {r.order_ref: any(compatible(r, v) for _, v in AV.iterrows()) for _, r in S.iterrows()}
    res['individually_unservable'] = [k for k, ok in single.items() if not ok]
    # 2) max count / max volume bounds
    for sch in ['count', 'volume', 'priority']:
        sol, st, obj = solve(sch)
        errs, tr = check(sol)
        m = sol.merge(S, on=['scenario', 'order_ref', 'outlet_id'])
        res[sch] = dict(status=st, obj=round(obj, 2), served=int((sol.decision == 'served').sum()),
                        vol_served=round(m[m.decision == 'served'].order_volume_m3.sum(), 2),
                        chilled_served=int(((m.decision == 'served') & (m.temp_requirement == 'chilled')).sum()),
                        deferred_yesterday_served=int(((m.decision == 'served') & (m.deferred_yesterday == 1)).sum()),
                        errors=errs)
        sol.to_csv(f't2b_sol_{sch}.csv', index=False)
        print(sch, res[sch])
    json.dump(res, open('t2b_results.json', 'w'), indent=1, default=str)
