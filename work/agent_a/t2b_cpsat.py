"""Task 2B with OR-Tools CP-SAT (proves optimality; CBC stalled on vehicle symmetry).
Lexicographic policy:
  L1  maximise number of orders served            (no order deferred that could be served without dropping another)
  L2  with L1 fixed, maximise urgency-weighted priority (deferred_yesterday, days_since_last_served, chilled/Fresh)
  L3  with L1,L2 fixed, maximise volume served, then minimise trips used
"""
import sys, json
from ortools.sat.python import cp_model
from t2b import S, AV, DT, compatible, check, write_sub, FAM
import pandas as pd, numpy as np

orders = S.reset_index(drop=True)
veh = AV.reset_index(drop=True)
groups = sorted(set(orders.grp))
T = [1, 2]

def urgency(o):
    w = 40 * o.deferred_yesterday + 10 * (o.days_since_last_served - 1)
    if o.brand == 'Fresh' and o.temp_requirement == 'chilled': w += 15
    elif o.brand == 'Fresh': w += 8
    return int(w)

def build(fix=None, force_out=(), force_in=()):
    m = cp_model.CpModel()
    x = {}
    for i, o in orders.iterrows():
        for k, v in veh.iterrows():
            if compatible(o, v):
                for t in T: x[i, k, t] = m.NewBoolVar(f'x{i}_{k}_{t}')
    y = {(k, t, g): m.NewBoolVar(f'y{k}_{t}_{gi}') for k in range(len(veh)) for t in T for gi, g in enumerate(groups)}
    served = {}
    for i in range(len(orders)):
        vs = [x[key] for key in x if key[0] == i]
        s = m.NewBoolVar(f's{i}'); m.Add(sum(vs) == s) if vs else m.Add(s == 0); served[i] = s
    for i in force_out: m.Add(served[i] == 0)
    for i in force_in: m.Add(served[i] == 1)
    used = {}
    for k, v in veh.iterrows():
        for t in T:
            m.Add(sum(y[k, t, g] for g in groups) <= 1)
            xs = [(i, x[i, k, t]) for (i, kk, tt) in x if kk == k and tt == t]
            for i, var in xs: m.AddImplication(var, y[k, t, orders.loc[i, 'grp']])
            m.Add(sum(int(round(orders.loc[i, 'order_volume_m3'] * 1000)) * var for i, var in xs) <= int(round(v.volume_cap_m3 * 1000)))
            m.Add(sum(int(round(orders.loc[i, 'order_weight_kg'] * 10)) * var for i, var in xs) <= int(round(v.weight_cap_kg * 10)))
            u = m.NewBoolVar(f'u{k}_{t}'); m.Add(sum(y[k, t, g] for g in groups) == u); used[k, t] = u
            if xs: m.Add(sum(var for _, var in xs) >= u)
            else: m.Add(u == 0)
        m.Add(used[k, 1] >= used[k, 2])
        for fam, bud in [('fresh', 270), ('st', 480)]:
            terms = []
            for t in T:
                for g in groups:
                    if FAM[g[0]] == fam:
                        terms.append(int(DT.loc[g[1], 'depot_to_district_freeflow_min'] - DT.loc[g[1], 'inter_stop_freeflow_min']) * y[k, t, g])
                for (i, kk, tt), var in x.items():
                    if kk == k and tt == t and FAM[orders.loc[i, 'brand']] == fam:
                        terms.append(int(DT.loc[orders.loc[i, 'district'], 'inter_stop_freeflow_min'] + orders.loc[i, 'allow']) * var)
            if terms: m.Add(sum(terms) <= bud)
    # symmetry breaking among identical vehicles (same type/temp/caps): earlier id used at least as much
    cls = veh.groupby(['type', 'temp', 'volume_cap_m3', 'weight_cap_kg']).groups
    for _, idx in cls.items():
        idx = sorted(idx)
        for a, b in zip(idx, idx[1:]):
            m.Add(used[a, 1] + used[a, 2] >= used[b, 1] + used[b, 2])
    n_served = sum(served.values())
    prio = sum(urgency(orders.loc[i]) * served[i] for i in served)
    vol = sum(int(round(orders.loc[i, 'order_volume_m3'] * 1000)) * served[i] for i in served)
    trips = sum(used.values())
    return m, x, served, n_served, prio, vol, trips

def run(level_fix=None, force_out=(), force_in=(), tl=120, stop_at='all'):
    """returns dict with optimum values; stages L1->L3."""
    vals = {}
    stages = [('count', lambda e: e[3], True), ('priority', lambda e: e[4], True), ('volume', lambda e: e[5], True),
              ('trips', lambda e: e[6], False)]
    fixed = []
    for name, f, maximize in stages:
        m, x, served, n_served, prio, vol, trips = build(force_out=force_out, force_in=force_in)
        e = (m, x, served, n_served, prio, vol, trips)
        for fn, val, mx in fixed:
            m.Add(fn(e) >= val) if mx else m.Add(fn(e) <= val)
        m.Maximize(f(e)) if maximize else m.Minimize(f(e))
        solver = cp_model.CpSolver(); solver.parameters.max_time_in_seconds = tl; solver.parameters.num_workers = 4
        st = solver.Solve(m)
        if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return dict(status=solver.StatusName(st)), None
        vals[name] = (solver.ObjectiveValue(), solver.StatusName(st), solver.BestObjectiveBound())
        fixed.append((f, int(round(solver.ObjectiveValue())), maximize))
        if stop_at == name: break
    sol = orders[['scenario', 'order_ref', 'outlet_id']].copy()
    sol['decision'] = 'deferred'; sol['vehicle_id'] = ''; sol['trip_id'] = ''
    for (i, k, t), var in x.items():
        if solver.Value(var):
            sol.loc[i, ['decision', 'vehicle_id', 'trip_id']] = ['served', veh.loc[k, 'vehicle_id'], str(t)]
    return vals, sol

if __name__ == '__main__':
    vals, sol = run(tl=float(sys.argv[1]) if len(sys.argv) > 1 else 180)
    print(vals)
    errs, tr = check(sol)
    print('checker errors:', errs)
    sol.to_csv('t2b_sol_cpsat.csv', index=False)
    tr.to_csv('t2b_trips.csv', index=False)
    print(tr.sort_values(['vehicle_id', 'trip_id']).to_string())
    json.dump({k: list(v) for k, v in vals.items()}, open('t2b_cpsat_vals.json', 'w'))
