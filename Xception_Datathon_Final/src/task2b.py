"""Task 2B peak-day allocation (scenario S1) as an exact lexicographic CP-SAT model.

Decomposition: chilled orders can only ride reefers (rule 2), so the problem is solved as two sub-problems, chilled
orders on reefers and ambient orders on ambient vehicles. For the number of orders served this split loses nothing: the
ambient fleet alone already serves every ambient order that fits any vehicle, so lending reefer space to ambient
orders cannot raise the count. For the later goals (volume, trips, vehicles) keeping ambient orders off the reefers is
a policy restriction, not a proven optimum of the joint problem.
Proof status: every stage must end OPTIMAL except the last two (fewest trips, fewest vehicles), which may stop at the
solver's work limit with the best plan found (FEASIBLE); lex() raises otherwise and records each status.
Policy (lexicographic):
  L0  hard: serve every order with deferred_yesterday = 1, and every van-only chilled order (only one vehicle can reach them)
  L1  maximise orders served
  L2  (ambient only) maximise urgency priority: 40*deferred_yesterday + 10*(days_since-1) + 15 chilled / 8 other Fresh
  L3  maximise volume served (chilled m3 in the reefer problem)
  L4  minimise trips, then L5 minimise vehicles used (deterministic solver settings -> reproducible plan)
  L6  (reefers only) among all plans tied on L1-L5, fewest stops after window close on the indicative timeline,
      then fewest late minutes (exhaustive enumeration, see timeline_best)
  + realism cap: at most 5 Fresh stops per trip.
  + an ambient vehicle runs at most one Fresh trip: a second Fresh trip can only start after the drive back to the depot
    and would reach its outlets after the delivery windows close, and idle ambient vehicles are available. Reefers are
    the binding resource and keep two Fresh trips.
Trip time (rule 7) = depot_to_district + inter_stop*(n-1) + sum(service_allowance)  -> linear in the model.
Trip numbering: a vehicle's Fresh trip (03:30-08:00) is trip 1 and its Style/Tech trip is trip 2; two trips of the same
family are numbered in the order that gives the fewest late stops on the indicative timeline.
"""
import numpy as np
import pandas as pd
from ortools.sat.python import cp_model

MINIMISE = {'trips', 'vehicles'}
BEST_FOUND_OK = {'trips', 'vehicles'}     # the last two goals may stop at the work limit without a proof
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


def build(orders, veh, DT, force_in=(), max_fresh_stops=None, forbid=(), single_fresh_trip=False):
    groups = sorted(set(orders.grp)); T = [1, 2]
    m = cp_model.CpModel(); x = {}
    for i, o in orders.iterrows():
        for k, v in veh.iterrows():
            if compatible(o, v, DT) and (o.order_ref, v.vehicle_id) not in forbid:      # forbid = timeline-repair cuts
                for t in T:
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
        if single_fresh_trip:                                                               # at most one Fresh trip per vehicle
            m.Add(sum(y[k, t, g] for t in T for g in groups if g[0] == 'Fresh') <= 1)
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
    # Symmetry breaking: vehicles of one class are interchangeable only while no (order, vehicle) pair is forbidden,
    # so it is switched off as soon as the timeline repair has forbidden anything.
    if not forbid:
        cls = veh.groupby(['type', 'temp', 'volume_cap_m3', 'weight_cap_kg']).groups
        for _, idx in cls.items():
            idx = sorted(idx)
            for a, b in zip(idx, idx[1:]):
                m.Add(used[a, 1] + used[a, 2] >= used[b, 1] + used[b, 2])
    E = dict(count=sum(served.values()), priority=sum(urgency(orders.loc[i]) * served[i] for i in served),
             volume=sum(int(round(orders.loc[i, 'order_volume_m3'] * 1000)) * served[i] for i in served),
             trips=sum(used.values()), vehicles=sum(used[k, 1] for k in range(len(veh))))   # used[k,1] >= used[k,2]
    return m, x, E


def lex(orders, veh, DT, stages, force_refs=(), max_fresh_stops=None, time_limit=60, workers=1, seed=0, forbid=(),
        single_fresh_trip=False):
    orders = orders.reset_index(drop=True); veh = veh.reset_index(drop=True)
    fin = [i for i in range(len(orders)) if orders.loc[i, 'order_ref'] in set(force_refs)]
    fixed = []; vals = {}
    for name in stages:
        m, x, E = build(orders, veh, DT, force_in=fin, max_fresh_stops=max_fresh_stops, forbid=set(forbid),
                        single_fresh_trip=single_fresh_trip)
        for nm, v in fixed:
            m.Add(E[nm] <= v) if nm in MINIMISE else m.Add(E[nm] >= v)
        m.Minimize(E[name]) if name in MINIMISE else m.Maximize(E[name])
        s = cp_model.CpSolver()
        # determinism: deterministic time budget (not wall clock), interleaved multi-worker search, fixed seed
        s.parameters.max_deterministic_time = time_limit; s.parameters.num_workers = workers
        s.parameters.interleave_search = True; s.parameters.random_seed = seed
        st = s.Solve(m)
        status = s.StatusName(st)
        if status not in ('OPTIMAL', 'FEASIBLE'):
            raise RuntimeError(f'2B stage "{name}" ended with solver status {status}: no plan to build on')
        if status != 'OPTIMAL' and name not in BEST_FOUND_OK:
            raise RuntimeError(f'2B stage "{name}" is not proven optimal (status {status}); raise time_limit')
        vals[name] = (int(round(s.ObjectiveValue())), status); fixed.append((name, vals[name][0]))
    sol = orders[['scenario', 'order_ref', 'outlet_id']].copy(); sol['decision'] = 'deferred'; sol['vehicle_id'] = ''; sol['trip_id'] = ''
    for (i, k, t), var in x.items():
        if s.Value(var):
            sol.loc[i, ['decision', 'vehicle_id', 'trip_id']] = ['served', veh.loc[k, 'vehicle_id'], str(t)]
    return sol, vals


def timeline_best(orders, veh, DT, vals, force_refs, others, inp, max_fresh_stops=None, time_limit=60):
    """Final reefer stage: among ALL plans that keep the proven-optimal count, volume, trips and vehicles, pick the one
    with the fewest stops after window close on the indicative timeline (then fewest late minutes, then a canonical key
    so the choice is deterministic). The plans are enumerated exhaustively; `others` (the ambient plan) is unchanged."""
    orders = orders.reset_index(drop=True); veh = veh.reset_index(drop=True)
    fin = [i for i in range(len(orders)) if orders.loc[i, 'order_ref'] in set(force_refs)]
    m, x, E = build(orders, veh, DT, force_in=fin, max_fresh_stops=max_fresh_stops)
    for name, (v, _) in vals.items():
        m.Add(E[name] <= v) if name in MINIMISE else m.Add(E[name] >= v)
    keys = sorted(x)

    class Collect(cp_model.CpSolverSolutionCallback):
        def __init__(self):
            super().__init__(); self.plans = {}

        def on_solution_callback(self):
            on = [(i, k, t) for (i, k, t) in keys if self.Value(x[i, k, t])]
            trips = {}
            for i, k, t in on:
                trips.setdefault((veh.loc[k, 'vehicle_id'], t), []).append(orders.loc[i, 'order_ref'])
            canon = tuple(sorted((vid, tuple(sorted(tuple(sorted(r)) for (v2, _), r in trips.items() if v2 == vid)))
                                 for vid in {vid for vid, _ in trips}))
            self.plans.setdefault(canon, on)                          # trip labels 1/2 are renumbered by order_trips

    s = cp_model.CpSolver()
    s.parameters.enumerate_all_solutions = True; s.parameters.num_workers = 1; s.parameters.max_deterministic_time = time_limit
    cb = Collect(); st = s.StatusName(s.Solve(m, cb))
    best = None
    for canon in sorted(cb.plans):
        sol = orders[['scenario', 'order_ref', 'outlet_id']].copy(); sol['decision'] = 'deferred'; sol['vehicle_id'] = ''; sol['trip_id'] = ''
        for i, k, t in cb.plans[canon]:
            sol.loc[i, ['decision', 'vehicle_id', 'trip_id']] = ['served', veh.loc[k, 'vehicle_id'], str(t)]
        tl = indicative_timeline(order_trips(pd.concat([sol, others]), inp), inp)
        tl = tl[tl.vehicle_id.isin(set(veh.vehicle_id))]; late = tl[tl.late_min > 0]
        score = (int((late.trip_id == '1').sum()), len(late), int(late.late_min.sum()))
        if best is None or score < best[0]:
            best = (score, sol)
    return best[1], dict(status=st, plans=len(cb.plans), late_stops=best[0][1], late_minutes=best[0][2])


FRESH_START, OTHER_START = 210, 540     # indicative depot departures: 03:30 (Fresh window) and 09:00 (trading day)
MAX_FRESH_STOPS = 5


def solve(inp, C, time_limit=60, workers=1, log=print, max_repairs=5):
    """Chilled/reefer and ambient subproblems, each lexicographic; ambient vehicles run at most one Fresh trip.
    Then trips are numbered (order_trips) and an indicative timeline is computed that counts the drive back to the
    depot before a vehicle's second trip. Repair loop: a stop that would arrive after its window closes on an ambient
    vehicle, or on any vehicle's first trip, gets its (order, vehicle) pair forbidden and the affected subproblem is
    solved again. Late stops on a reefer's second trip are reported, not repaired: moving them off the reefers would
    defer chilled orders."""
    S, AV, DT = inp['S'], inp['AV'], inp['DT']
    chil = S.temp_requirement == 'chilled'
    must = S[(S.deferred_yesterday == 1) | (chil & (S.parking_constraint == 'van_only'))].order_ref.tolist()
    probs = {'chilled': (S[chil], AV[AV.temp == 'reefer'], ['count', 'volume', 'trips', 'vehicles'], False),
             'ambient': (S[~chil], AV[AV.temp == 'ambient'], ['count', 'priority', 'volume', 'trips', 'vehicles'], True)}
    forbid = {k: set() for k in probs}; sols = {}; vals = {}
    todo = list(probs)
    for it in range(max_repairs + 1):
        for k in todo:
            o, v, st, one_fresh = probs[k]
            sols[k], vals[k] = lex(o, v, DT, st, must, MAX_FRESH_STOPS, time_limit, workers, forbid=forbid[k], single_fresh_trip=one_fresh)
            log(f'  2B {k} stages {vals[k]} (forbidden order-vehicle pairs: {len(forbid[k])})')
        sol = order_trips(pd.concat(sols.values()), inp)
        tl = indicative_timeline(sol, inp)
        late = tl[tl.late_min > 0]
        fix = late[(late.vehicle_temp == 'ambient') | (late.trip_id == '1')]
        if fix.empty:
            break
        todo = []
        for r in fix.itertuples():
            k = 'chilled' if r.temp_requirement == 'chilled' else 'ambient'
            forbid[k].add((r.order_ref, r.vehicle_id)); todo.append(k)
            log(f'  timeline repair: {r.order_ref} {r.late_min} min late on {r.vehicle_id} trip {r.trip_id} -> order forbidden on that vehicle')
        todo = sorted(set(todo))
    o, v, _, _ = probs['chilled']
    sols['chilled'], tsel = timeline_best(o, v, DT, vals['chilled'], must, sols['ambient'], inp, MAX_FRESH_STOPS, time_limit)
    log(f'  2B reefer timeline stage: {tsel["plans"]} plans with the same count/volume/trips/vehicles ({tsel["status"]}); '
        f'chosen plan has {tsel["late_stops"]} late stops, {tsel["late_minutes"]} late minutes')
    sol = order_trips(pd.concat(sols.values()), inp)
    tl = indicative_timeline(sol, inp)
    late = tl[tl.late_min > 0]
    fix = late[(late.vehicle_temp == 'ambient') | (late.trip_id == '1')]
    log(f'  timeline: {int((tl.late_min > 0).sum())} of {len(tl)} served stops after window close '
        f'(repairable ones left: {len(fix)}; reefer second-trip stops: {int(((tl.late_min > 0) & (tl.vehicle_temp == "reefer") & (tl.trip_id == "2")).sum())})')
    return sol, dict(vals=vals, forbidden={k: sorted(v) for k, v in forbid.items()}, timeline=tl, unrepaired=fix, timeline_stage=tsel)


def to_template(sol, C):
    tmpl = pd.read_csv(C.TEMPLATES / 'submission_task2b.csv')[['scenario', 'order_ref', 'outlet_id']]
    return tmpl.merge(sol, on=['scenario', 'order_ref', 'outlet_id'], how='left', validate='1:1')


def max_served_bound(inp, time_limit=90):
    """Exact upper bound by decomposition: max chilled on reefers + max ambient on ambient fleet (no policy constraints)."""
    S, AV, DT = inp['S'], inp['AV'], inp['DT']; chil = S.temp_requirement == 'chilled'
    _, a = lex(S[chil], AV[AV.temp == 'reefer'], DT, ['count'], time_limit=time_limit)
    _, b = lex(S[~chil], AV[AV.temp == 'ambient'], DT, ['count'], time_limit=time_limit)
    return a['count'][0], b['count'][0]


# ------------------------------------------------------------------ trip numbering and indicative timeline
def _hm(s):
    return int(s[:2]) * 60 + int(s[3:])


def _vehicle_timeline(trips, inp):
    """trips: a vehicle's trips in running order, each a frame of scenario rows. Not a feasibility rule, an indicative
    clock: the first trip leaves the depot at 03:30 (Fresh) or 09:00 (Style/Tech); stops are visited in window-close
    order; an early vehicle waits for the window to open (arrival_min is when it reaches the outlet, service_start_min
    when unloading begins); a second trip leaves after the drive back to the depot (free-flow, same minutes as the
    outbound drive) and not before its own family's start. No loading time at the depot is added, so the late minutes
    of second trips are lower bounds."""
    DT, SA = inp['DT'], inp['SA']
    rows = []; free_at = None
    for n, g in enumerate(trips, 1):
        d = g.district.iloc[0]; out = int(DT.loc[d, 'depot_to_district_freeflow_min']); inter = int(DT.loc[d, 'inter_stop_freeflow_min'])
        start = FRESH_START if g.brand.iloc[0] == 'Fresh' else OTHER_START
        if free_at is not None:
            start = max(start, free_at)
        now = start + out
        for i, r in enumerate(g.sort_values(['window_close_time', 'order_ref']).itertuples()):
            if i:
                now += inter
            arrival = now
            now = max(now, _hm(r.window_open_time))                 # an early vehicle waits for the window to open
            rows.append(dict(trip_no=n, order_ref=r.order_ref, brand=r.brand, district=d, temp_requirement=r.temp_requirement,
                             stop=i + 1, depart_depot_min=start, arrival_min=arrival, service_start_min=now,
                             window_open=r.window_open_time, window_close=r.window_close_time,
                             late_min=max(0, arrival - _hm(r.window_close_time))))
            now += int(SA[(r.brand, r.dock_type)])
        free_at = now + out                                   # back at the depot
    return rows


def order_trips(sol, inp):
    """Trip numbering in the output (the solver treats a vehicle's two trips as interchangeable): Fresh before
    Style/Tech; two trips of the same family in the order with the fewest late stops, then the fewest late minutes."""
    S = inp['S'].set_index(inp['S'].order_ref.rename('ref'))
    out = sol.reset_index(drop=True).copy(); out['trip_id'] = out.trip_id.astype(str)
    served = out[out.decision == 'served']
    for vid, g in served.groupby('vehicle_id'):
        labels = sorted(g.trip_id.unique())
        if len(labels) == 1:
            new = {labels[0]: '1'}
        else:
            a, b = labels
            trip = {t: S.loc[g[g.trip_id == t].order_ref] for t in labels}
            fam = {t: FAM[trip[t].brand.iloc[0]] for t in labels}
            if fam[a] != fam[b]:
                first = a if fam[a] == 'fresh' else b
            else:
                cost = {}
                for t, u in ((a, b), (b, a)):
                    rows = _vehicle_timeline([trip[t], trip[u]], inp)
                    cost[t] = (sum(r['late_min'] > 0 for r in rows), sum(r['late_min'] for r in rows), t)
                first = min(cost, key=cost.get)
            new = {first: '1', (b if first == a else a): '2'}
        out.loc[g.index, 'trip_id'] = g.trip_id.map(new)
    return out


def indicative_timeline(sub, inp):
    """Stop-by-stop indicative clock for an allocation (see _vehicle_timeline), one row per served order. The drive
    back to the depot before a second trip is counted here, although the Challenge Booklet states that its time
    budgets already allow for the return journey."""
    S = inp['S'].set_index(inp['S'].order_ref.rename('ref'))
    vt = inp['V'].set_index('vehicle_id')
    a = sub[sub.decision == 'served']
    rows = []
    for vid, g in a.groupby('vehicle_id'):
        labels = [t for t in ['1', '2'] if (g.trip_id.astype(str) == t).any()]
        for r in _vehicle_timeline([S.loc[g[g.trip_id.astype(str) == t].order_ref] for t in labels], inp):
            r.update(vehicle_id=vid, vehicle_temp=vt.loc[vid, 'temp'], vehicle_type=vt.loc[vid, 'type'], trip_id=labels[r.pop('trip_no') - 1])
            rows.append(r)
    cols = ['vehicle_id', 'vehicle_temp', 'vehicle_type', 'trip_id', 'brand', 'district', 'stop', 'order_ref', 'temp_requirement',
            'depart_depot_min', 'arrival_min', 'service_start_min', 'window_open', 'window_close', 'late_min']
    t = pd.DataFrame(rows, columns=cols).sort_values(['vehicle_id', 'trip_id', 'stop']).reset_index(drop=True)
    t['depart_depot'] = [f'{m // 60:02d}:{m % 60:02d}' for m in t.depart_depot_min]
    t['arrival'] = [f'{m // 60:02d}:{m % 60:02d}' for m in t.arrival_min]
    t['service_start'] = [f'{m // 60:02d}:{m % 60:02d}' for m in t.service_start_min]
    return t
