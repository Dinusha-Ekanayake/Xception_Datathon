"""Task 2B peak-day allocation (scenario S1) as an exact lexicographic CP-SAT model (ported from agent_a t2b_cpsat.py +
t2b_combined.py; policy agreed by both agents).

Decomposition (exact): chilled orders can only ride reefers (rule 2); every ambient order fits the ambient fleet, so the
chilled/reefer and ambient/ambient-fleet subproblems are solved separately.
Policy (lexicographic):
  L0  hard: serve every order with deferred_yesterday = 1, and every van-only chilled order (only one vehicle can reach them)
  L1  maximise orders served
  L2  (ambient only) maximise urgency priority: 40*deferred_yesterday + 10*(days_since-1) + 15 chilled / 8 other Fresh
  L3  maximise volume served (chilled m3 in the reefer problem)
  L4  minimise trips, then L5 minimise vehicles used (deterministic solver settings -> reproducible plan)
  + realism cap: at most 5 Fresh stops per trip so an indicative 03:30 start meets every delivery window.
Trip time (rule 7) = depot_to_district + inter_stop*(n-1) + sum(service_allowance)  -> linear in the model.
"""
import numpy as np
import pandas as pd
from ortools.sat.python import cp_model

MINIMISE = {'trips', 'vehicles'}
BUDGET = {'Fresh': 270, 'Style': 480, 'Tech': 480}
FAM = {'Fresh': 'fresh', 'Style': 'st', 'Tech': 'st'}


def load_inputs(C):
    S = pd.read_csv(C.TEST / 'task2b_peak_day_scenarios.csv')
    F = pd.read_csv(C.TEST / 'task2b_peak_day_fleet.csv')
    V = pd.read_csv(C.GENERAL / 'vehicles.csv')
    DT = pd.read_csv(C.GENERAL / 'district_travel.csv').set_index('district')
    SA = pd.read_csv(C.GENERAL / 'service_allowance.csv').set_index(['brand', 'dock_type']).service_allowance_min
    S['allow'] = [SA[(b, d)] for b, d in zip(S.brand, S.dock_type)]
    S['grp'] = list(zip(S.brand, S.district))
    AV = F[F.status == 'available'].merge(V, on='vehicle_id')
    return dict(S=S, F=F, V=V, DT=DT, SA=SA, AV=AV)


def compatible(o, v, DT):
    if o.temp_requirement == 'chilled' and v.temp != 'reefer': return False          # rule 2
    if o.parking_constraint == 'van_only' and v.type != 'van': return False           # rule 3
    if o.depot != v.depot: return False                                               # rule 4
    if o.order_volume_m3 > v.volume_cap_m3 or o.order_weight_kg > v.weight_cap_kg: return False   # rule 6 (alone)
    if DT.loc[o.district, 'depot_to_district_freeflow_min'] + o.allow > BUDGET[o.brand]: return False
    return True


def urgency(o):
    w = 40 * o.deferred_yesterday + 10 * (o.days_since_last_served - 1)
    if o.brand == 'Fresh' and o.temp_requirement == 'chilled': w += 15
    elif o.brand == 'Fresh': w += 8
    return int(w)


def build(orders, veh, DT, force_in=(), max_fresh_stops=None, forbid=()):
    groups = sorted(set(orders.grp)); T = [1, 2]
    m = cp_model.CpModel(); x = {}
    for i, o in orders.iterrows():
        for k, v in veh.iterrows():
            if compatible(o, v, DT):
                for t in T:
                    if (o.order_ref, v.vehicle_id, str(t)) in forbid:      # timeline-repair cut
                        continue
                    x[i, k, t] = m.NewBoolVar(f'x{i}_{k}_{t}')
    y = {(k, t, g): m.NewBoolVar(f'y{k}_{t}_{gi}') for k in range(len(veh)) for t in T for gi, g in enumerate(groups)}
    served = {}
    for i in range(len(orders)):
        vs = [x[key] for key in x if key[0] == i]
        s = m.NewBoolVar(f's{i}')
        m.Add(sum(vs) == s) if vs else m.Add(s == 0)                                     # rule 5: once, whole
        served[i] = s
    for i in force_in:
        m.Add(served[i] == 1)
    used = {}
    for k, v in veh.iterrows():
        for t in T:
            m.Add(sum(y[k, t, g] for g in groups) <= 1)                                      # rule 1: one brand+district
            xs = [(i, x[i, k, t]) for (i, kk, tt) in x if kk == k and tt == t]
            for i, var in xs:
                m.AddImplication(var, y[k, t, orders.loc[i, 'grp']])
            m.Add(sum(int(round(orders.loc[i, 'order_volume_m3'] * 1000)) * var for i, var in xs) <= int(round(v.volume_cap_m3 * 1000)))
            m.Add(sum(int(round(orders.loc[i, 'order_weight_kg'] * 10)) * var for i, var in xs) <= int(round(v.weight_cap_kg * 10)))
            u = m.NewBoolVar(f'u{k}_{t}'); m.Add(sum(y[k, t, g] for g in groups) == u); used[k, t] = u
            if xs: m.Add(sum(var for _, var in xs) >= u)
            else: m.Add(u == 0)
            if max_fresh_stops:
                fx = [var for i, var in xs if orders.loc[i, 'brand'] == 'Fresh']
                if fx: m.Add(sum(fx) <= max_fresh_stops)
        m.Add(used[k, 1] >= used[k, 2])
        for fam, bud in [('fresh', 270), ('st', 480)]:                                     # rule 7 budgets
            terms = []
            for t in T:
                for g in groups:
                    if FAM[g[0]] == fam:
                        terms.append(int(DT.loc[g[1], 'depot_to_district_freeflow_min'] - DT.loc[g[1], 'inter_stop_freeflow_min']) * y[k, t, g])
                for (i, kk, tt), var in x.items():
                    if kk == k and tt == t and FAM[orders.loc[i, 'brand']] == fam:
                        terms.append(int(DT.loc[orders.loc[i, 'district'], 'inter_stop_freeflow_min'] + orders.loc[i, 'allow']) * var)
            if terms: m.Add(sum(terms) <= bud)
    cls = veh.groupby(['type', 'temp', 'volume_cap_m3', 'weight_cap_kg']).groups           # symmetry breaking
    for _, idx in cls.items():
        idx = sorted(idx)
        for a, b in zip(idx, idx[1:]):
            m.Add(used[a, 1] + used[a, 2] >= used[b, 1] + used[b, 2])
    E = dict(count=sum(served.values()), priority=sum(urgency(orders.loc[i]) * served[i] for i in served),
             volume=sum(int(round(orders.loc[i, 'order_volume_m3'] * 1000)) * served[i] for i in served),
             trips=sum(used.values()), vehicles=sum(used[k, 1] for k in range(len(veh))))   # used[k,1] >= used[k,2]
    return m, x, E


def lex(orders, veh, DT, stages, force_refs=(), max_fresh_stops=None, time_limit=60, workers=1, seed=0, forbid=()):
    orders = orders.reset_index(drop=True); veh = veh.reset_index(drop=True)
    fin = [i for i in range(len(orders)) if orders.loc[i, 'order_ref'] in set(force_refs)]
    fixed = []; vals = {}
    for name in stages:
        m, x, E = build(orders, veh, DT, force_in=fin, max_fresh_stops=max_fresh_stops, forbid=set(forbid))
        for nm, v in fixed:
            m.Add(E[nm] <= v) if nm in MINIMISE else m.Add(E[nm] >= v)
        m.Minimize(E[name]) if name in MINIMISE else m.Maximize(E[name])
        s = cp_model.CpSolver()
        # determinism: deterministic time budget (not wall clock), interleaved multi-worker search, fixed seed
        s.parameters.max_deterministic_time = time_limit; s.parameters.num_workers = workers
        s.parameters.interleave_search = True; s.parameters.random_seed = seed
        st = s.Solve(m)
        vals[name] = (int(round(s.ObjectiveValue())), s.StatusName(st)); fixed.append((name, vals[name][0]))
    sol = orders[['scenario', 'order_ref', 'outlet_id']].copy(); sol['decision'] = 'deferred'; sol['vehicle_id'] = ''; sol['trip_id'] = ''
    for (i, k, t), var in x.items():
        if s.Value(var):
            sol.loc[i, ['decision', 'vehicle_id', 'trip_id']] = ['served', veh.loc[k, 'vehicle_id'], str(t)]
    return sol, vals


def solve(inp, C, time_limit=60, workers=1, log=print, max_repairs=5):
    """Chilled/reefer and ambient subproblems, each lexicographic. Then an indicative-timeline repair loop: any stop that
    would arrive after its window close (03:30 Fresh start) gets its (order, vehicle, trip) slot forbidden and the
    affected subproblem is re-solved, until no stop is late."""
    S, AV, DT = inp['S'], inp['AV'], inp['DT']
    chil = S.temp_requirement == 'chilled'
    must = S[(S.deferred_yesterday == 1) | (chil & (S.parking_constraint == 'van_only'))].order_ref.tolist()
    probs = {'chilled': (S[chil], AV[AV.temp == 'reefer'], ['count', 'volume', 'trips', 'vehicles']),
             'ambient': (S[~chil], AV[AV.temp == 'ambient'], ['count', 'priority', 'volume', 'trips', 'vehicles'])}
    forbid = {k: set() for k in probs}; sols = {}; vals = {}
    todo = list(probs)
    for it in range(max_repairs + 1):
        for k in todo:
            o, v, st = probs[k]
            sols[k], vals[k] = lex(o, v, DT, st, must, 5, time_limit, workers, forbid=forbid[k])
            log(f'  2B {k} stages {vals[k]} (forbidden slots: {len(forbid[k])})')
        sub = to_template(pd.concat(sols.values()), C)
        late = indicative_timeline(sub.astype(str).replace('nan', ''), inp)
        if not late:
            break
        todo = []
        for ref, mins in late:
            r = sub[sub.order_ref == ref].iloc[0]
            k = 'chilled' if S.set_index('order_ref').loc[ref, 'temp_requirement'] == 'chilled' else 'ambient'
            forbid[k].add((ref, r.vehicle_id, str(r.trip_id))); todo.append(k)
            log(f'  timeline repair: {ref} {mins} min late on {r.vehicle_id} trip {r.trip_id} -> slot forbidden')
        todo = sorted(set(todo))
    return pd.concat(sols.values()), dict(vals=vals, forbidden={k: sorted(v) for k, v in forbid.items()}, timeline_misses=late)


def to_template(sol, C):
    tmpl = pd.read_csv(C.TEMPLATES / 'submission_task2b.csv')[['scenario', 'order_ref', 'outlet_id']]
    return tmpl.merge(sol, on=['scenario', 'order_ref', 'outlet_id'], how='left', validate='1:1')


def max_served_bound(inp, time_limit=90):
    """Exact upper bound by decomposition: max chilled on reefers + max ambient on ambient fleet (no policy constraints)."""
    S, AV, DT = inp['S'], inp['AV'], inp['DT']; chil = S.temp_requirement == 'chilled'
    _, a = lex(S[chil], AV[AV.temp == 'reefer'], DT, ['count'], time_limit=time_limit)
    _, b = lex(S[~chil], AV[AV.temp == 'ambient'], DT, ['count'], time_limit=time_limit)
    return a['count'][0], b['count'][0]


def indicative_timeline(sub, inp):
    """Not a feasibility rule: Fresh trips start 03:30 (2nd Fresh trip after the 1st trip's minutes), Style/Tech at 09:00;
    stops in window-close order. Returns list of (order_ref, minutes late)."""
    S, DT, SA = inp['S'], inp['DT'], inp['SA']
    hm = lambda s: int(s[:2]) * 60 + int(s[3:])
    a = sub[sub.decision == 'served'].merge(S.drop(columns=['outlet_id']), on='order_ref')
    viol = []
    for vid, g in a.groupby('vehicle_id'):
        clock = {'F': 210, 'O': 540}
        for t in ['1', '2']:
            gg = g[g.trip_id.astype(str) == t]
            if gg.empty: continue
            fam = 'F' if gg.brand.iloc[0] == 'Fresh' else 'O'; d = gg.district.iloc[0]
            start = clock[fam]; now = start + DT.loc[d, 'depot_to_district_freeflow_min']
            for i, r in enumerate(gg.sort_values('window_close_time').itertuples()):
                if i: now += DT.loc[d, 'inter_stop_freeflow_min']
                now = max(now, hm(r.window_open_time))
                if now > hm(r.window_close_time): viol.append((r.order_ref, now - hm(r.window_close_time)))
                now += SA[(r.brand, r.dock_type)]
            n = len(gg)
            mins = DT.loc[d, 'depot_to_district_freeflow_min'] + DT.loc[d, 'inter_stop_freeflow_min'] * (n - 1) + gg.allow.sum()
            clock[fam] = start + mins if fam == 'F' else now
    return viol
