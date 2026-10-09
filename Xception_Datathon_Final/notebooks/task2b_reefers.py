"""Task 2B, reefer sub-problem: exact search over every feasible plan for the chilled orders.

Chilled orders can ride only the available reefers (rule 2), a trip serves one district (rule 1) and a reefer runs at
most two Fresh trips within 270 minutes (rule 7). With 26 chilled orders and 4 reefers the feasible trips can be listed
in full (464 with at most 5 stops), and so can every pair of trips per reefer and every stop order. The delivery windows
can therefore be a goal of the allocation itself and need not be checked afterwards.

Indicative timeline (the team's additional check; the seven feasibility rules contain no window rule):
  * Fresh trips leave the depot at 03:30, the start of the Fresh operating window of the Challenge Booklet, and travel
    takes the free-flow minutes of district_travel.csv, as in the booklet's trip-time formula;
  * a vehicle that arrives early waits for the window to open; a stop is late if the vehicle arrives after window close;
  * the stops of a trip are visited in the order with the fewest late stops, then the fewest late minutes, then the
    earliest return to the depot;
  * a second trip leaves after the drive back (the outbound minutes again) plus the reloading time at the depot, which
    is 0 in the baseline and 15 or 30 minutes in the robustness cases.

Goals, in order (plan): every required order served; most orders served; fewest late stops, then fewest late minutes;
most chilled volume; fewest late stops and minutes with 15, then with 30 minutes of reloading; fewest trips; fewest
vehicles. A last stage per reefer makes the choice unique, so the plan does not depend on the machine or the solver.
"""
import itertools

import numpy as np
import pandas as pd
from ortools.sat.python import cp_model

FRESH_START = 210                 # 03:30, start of the Fresh operating window
OTHER_START = 540                 # 09:00, start of the trading day for Style and Tech trips
FRESH_BUDGET = 270                # Fresh trip minutes per vehicle and day (rule 7)
GRID_END = 15 * 60                # latest second-trip start on the lookup grid (15:00)
RELOADS = (0, 15, 30)             # reloading minutes at the depot: baseline, then two robustness cases
MAX_PERMUTED_STOPS = 7            # longer trips are run in window-close order
POLICY_STAGES = [('count', 'max'), ('late', 'min'), ('late_min', 'min'), ('volume', 'max'),
                 ('late_r15', 'min'), ('late_min_r15', 'min'), ('late_r30', 'min'), ('late_min_r30', 'min'),
                 ('trips', 'min'), ('vehicles', 'min')]


def hm(clock):
    return int(clock[:2]) * 60 + int(clock[3:])


def run_trip(stops, start, out, inter):
    """Clock of one trip. stops: (window open, window close, handling minutes) in visiting order; start: departure from
    the depot in minutes after midnight (one number, or an array of start times). Returns late stops, late minutes, the
    time back at the depot and the arrival time at every stop."""
    now = start + out
    late_n, late_min, arrivals = 0, 0, []
    for k, (window_open, window_close, handling) in enumerate(stops):
        if k:
            now = now + inter
        arrivals.append(now)
        over = np.maximum(now - window_close, 0)
        late_n = late_n + (over > 0); late_min = late_min + over
        now = np.maximum(now, window_open) + handling
    return late_n, late_min, now + out, arrivals


def stop_orders(stops):
    n = len(stops)
    if n > MAX_PERMUTED_STOPS:
        return [tuple(sorted(range(n), key=lambda i: (stops[i][1], i)))]
    return list(itertools.permutations(range(n)))


def best_order(stops, start, out, inter):
    """Stop order with the fewest late stops, then the fewest late minutes, then the earliest return to the depot (ties:
    the first order in lexicographic order of the stop positions). Returns order, late stops, late minutes, time back at
    the depot and the arrival times in that order."""
    best = None
    for order in stop_orders(stops):
        n, m, back, arrivals = run_trip([stops[i] for i in order], start, out, inter)
        key = (int(n), int(m), int(back), order)
        if best is None or key < best[0]:
            best = (key, [int(a) for a in arrivals])
    (n, m, back, order), arrivals = best
    return order, n, m, back, arrivals


def _trip_table(stops, out, inter):
    """best_order for every start minute from FRESH_START to GRID_END: late stops, late minutes and return time."""
    grid = np.arange(FRESH_START, GRID_END + 1, dtype=np.int64)
    best_key = best = None
    for order in stop_orders(stops):
        n, m, back, _ = run_trip([stops[i] for i in order], grid, out, inter)
        key = (n * 1_000_000 + m) * 10_000 + back
        if best_key is None:
            best_key, best = key, (n, m, back)
        else:
            better = key < best_key
            best_key = np.where(better, key, best_key)
            best = tuple(np.where(better, new, old) for new, old in zip((n, m, back), best))
    return best


def enumerate_trips(orders, DT, max_stops=None):
    """Every set of chilled orders of one district and depot whose trip time fits the Fresh budget (rules 1, 4 and 7)."""
    trips = []
    for (district, depot), g in orders.groupby(['district', 'depot'], sort=True):
        idx = list(g.index)
        out, inter = int(DT.loc[district, 'depot_to_district_freeflow_min']), int(DT.loc[district, 'inter_stop_freeflow_min'])
        for n in range(1, (min(len(idx), max_stops) if max_stops else len(idx)) + 1):
            for comb in itertools.combinations(idx, n):
                minutes = out + inter * (n - 1) + sum(int(orders.allow[i]) for i in comb)
                if minutes > FRESH_BUDGET:
                    continue
                trips.append(dict(orders=comb, district=district, depot=depot, out=out, inter=inter, minutes=minutes,
                                  mask=sum(1 << i for i in comb),
                                  vol=sum(int(round(orders.order_volume_m3[i] * 1000)) for i in comb),
                                  wt=sum(int(round(orders.order_weight_kg[i] * 10)) for i in comb),
                                  van=any(orders.parking_constraint[i] == 'van_only' for i in comb),
                                  stops=[(hm(orders.window_open_time[i]), hm(orders.window_close_time[i]), int(orders.allow[i])) for i in comb]))
    return trips


def vehicle_units(v, trips, table, reloads=RELOADS):
    """Every plan of one reefer: no trip, one trip, or two disjoint trips within the Fresh budget (rules 2, 3, 4, 6, 7),
    the two trips in either order. Of the plans that serve the same orders, only those are kept that are not worse than
    another one on every count (late stops and late minutes in every reloading case, number of trips)."""
    cap_v, cap_w = int(round(v.volume_cap_m3 * 1000)), int(round(v.weight_cap_kg * 10))
    ok = [k for k, t in enumerate(trips) if t['vol'] <= cap_v and t['wt'] <= cap_w and t['depot'] == v.depot and (v.type == 'van' or not t['van'])]
    kept = {0: [((0,) * (2 * len(reloads) + 1), dict(mask=0, trips=(), late={r: (0, 0) for r in reloads}))]}

    def offer(mask, order, late):
        score = tuple(x for r in reloads for x in late[r]) + (len(order),)
        rivals = kept.setdefault(mask, [])
        if any(all(a <= b for a, b in zip(other, score)) for other, _ in rivals):
            return
        rivals[:] = [(other, u) for other, u in rivals if not all(a <= b for a, b in zip(score, other))]
        rivals.append((score, dict(mask=mask, trips=order, late=late)))

    first = {k: tuple(int(a[0]) for a in table(k)) for k in ok}                # the trip as a first trip, leaving at FRESH_START
    for k in ok:
        offer(trips[k]['mask'], (k,), {r: first[k][:2] for r in reloads})
    for a, b in itertools.combinations(ok, 2):
        if trips[a]['mask'] & trips[b]['mask'] or trips[a]['minutes'] + trips[b]['minutes'] > FRESH_BUDGET:
            continue
        for x, y in ((a, b), (b, a)):
            n1, m1, back1 = first[x]
            n2, m2, _ = table(y)
            late = {}
            for r in reloads:
                s2 = min(max(FRESH_START, back1 + r), GRID_END) - FRESH_START
                late[r] = (n1 + int(n2[s2]), m1 + int(m2[s2]))
            offer(trips[a]['mask'] | trips[b]['mask'], (x, y), late)
    return [u for rivals in kept.values() for _, u in rivals]


def _attributes(unit, orders, reloads):
    served = [i for i in range(len(orders)) if unit['mask'] >> i & 1]
    a = dict(count=len(served), volume=sum(int(round(orders.order_volume_m3[i] * 1000)) for i in served),
             trips=len(unit['trips']), vehicles=int(bool(unit['trips'])),
             late=unit['late'][reloads[0]][0], late_min=unit['late'][reloads[0]][1])
    for r in reloads[1:]:
        a[f'late_r{r}'], a[f'late_min_r{r}'] = unit['late'][r]
    if 'priority' in orders:                                           # optional score per order, for stages named 'priority'
        a['priority'] = sum(int(orders.priority[i]) for i in served)
    return a


def choose(units, orders, stages, required=(), reloads=RELOADS, time_limit=300):
    """Lexicographic choice of one unit per reefer, each order served at most once. Every stage must end OPTIMAL. After
    the named stages the units are ranked in a fixed order, vehicle by vehicle, so that exactly one plan remains."""
    attr = {(v, j): _attributes(u, orders, reloads) for v, us in units.items() for j, u in enumerate(us)}
    req = {i for i in range(len(orders)) if orders.order_ref[i] in set(required)}
    m = cp_model.CpModel()
    z = {k: m.NewBoolVar(f'z{k[0]}_{k[1]}') for k in attr}
    for v, us in units.items():
        m.AddExactlyOne(z[v, j] for j in range(len(us)))
    for i in range(len(orders)):
        ks = [z[k] for k in attr if units[k[0]][k[1]]['mask'] >> i & 1]
        if i in req:
            m.AddExactlyOne(ks)
        elif ks:
            m.AddAtMostOne(ks)

    def total(name):
        if name.startswith('_rank'):
            v = int(name[5:])
            return cp_model.LinearExpr.WeightedSum([z[v, j] for j in range(len(units[v]))], list(range(len(units[v]))))
        ks = [k for k, a in attr.items() if a[name]]
        return cp_model.LinearExpr.WeightedSum([z[k] for k in ks], [attr[k][name] for k in ks]) if ks else 0

    vals, chosen = {}, None
    solver = cp_model.CpSolver(); solver.parameters.max_time_in_seconds = time_limit; solver.parameters.random_seed = 0
    solver.parameters.cp_model_probing_level = 0; solver.parameters.max_presolve_iterations = 1      # presolve is most of the run time here
    for name, sense in list(stages) + [(f'_rank{v}', 'min') for v in sorted(units)]:
        expr = total(name)
        m.Maximize(expr) if sense == 'max' else m.Minimize(expr)
        status = solver.StatusName(solver.Solve(m))
        if status != 'OPTIMAL':
            raise RuntimeError(f'reefer stage "{name}" ended with solver status {status}')
        value = int(round(solver.ObjectiveValue()))
        m.Add(expr >= value) if sense == 'max' else m.Add(expr <= value)
        if not name.startswith('_rank'):
            vals[name] = (value, status)
        chosen = {v: next(j for j in range(len(us)) if solver.Value(z[v, j])) for v, us in units.items()}
        m.ClearHints()
        for k, var in z.items():
            m.AddHint(var, int(chosen[k[0]] == k[1]))
    return chosen, vals


def build(orders, veh, DT, max_stops=None, reloads=RELOADS):
    """Lists every feasible trip and every plan of every reefer. Returns the orders and vehicles in the order used by
    the search, the trips, and the plans per vehicle (in a fixed order)."""
    orders = orders.sort_values('order_ref').reset_index(drop=True); veh = veh.reset_index(drop=True)
    trips = enumerate_trips(orders, DT, max_stops)
    cache = {}

    def table(k):
        if k not in cache:
            cache[k] = _trip_table(trips[k]['stops'], trips[k]['out'], trips[k]['inter'])
        return cache[k]

    units = {v: vehicle_units(veh.loc[v], trips, table, reloads) for v in range(len(veh))}
    for v in units:
        units[v].sort(key=lambda u: tuple(tuple(orders.order_ref[i] for i in trips[k]['orders']) for k in u['trips']))
    return orders, veh, trips, units


def plan(orders, veh, DT, required=(), max_stops=None, stages=POLICY_STAGES, reloads=RELOADS, log=None):
    """Exact plan for the chilled orders on the given reefers. Returns the allocation (one row per order, in the format
    of task2b.lex), the value and status of every stage, and a record of the search."""
    orders, veh, trips, units = build(orders, veh, DT, max_stops, reloads)
    chosen, vals = choose(units, orders, stages, required, reloads)
    sol = orders[['scenario', 'order_ref', 'outlet_id']].copy(); sol['decision'] = 'deferred'; sol['vehicle_id'] = ''; sol['trip_id'] = ''
    for v, j in chosen.items():
        for trip_no, k in enumerate(units[v][j]['trips'], 1):
            sol.loc[list(trips[k]['orders']), ['decision', 'vehicle_id', 'trip_id']] = ['served', veh.loc[v, 'vehicle_id'], str(trip_no)]
    detail = dict(trips_enumerated=len(trips), vehicle_plans={veh.loc[v, 'vehicle_id']: len(us) for v, us in units.items()},
                  late_by_reloading={int(r): list(map(int, np.sum([units[v][j]['late'][r] for v, j in chosen.items()], axis=0))) for r in reloads})
    if log:
        log(f'  2B reefers: {len(trips)} feasible trips, vehicle plans ' + ', '.join(f'{k} {n:,}' for k, n in detail['vehicle_plans'].items())
            + '; stages ' + ', '.join(f'{k} {v[0]}' for k, v in vals.items()))
    return sol, vals, detail


def vehicle_timeline(trips, DT, SA, reload=0, delay=0):
    """Clock of one vehicle. trips: its trips in running order, each a frame of scenario rows. The first trip leaves
    `delay` minutes after the start of its operating window; a later trip leaves after the drive back plus `reload`
    minutes, and not before its own window starts. One row per stop, in visiting order."""
    rows, free_at = [], None
    for trip_no, g in enumerate(trips, 1):
        g = g.sort_values('order_ref')
        district = g.district.iloc[0]
        out, inter = int(DT.loc[district, 'depot_to_district_freeflow_min']), int(DT.loc[district, 'inter_stop_freeflow_min'])
        start = FRESH_START if g.brand.iloc[0] == 'Fresh' else OTHER_START
        start = start + delay if free_at is None else max(start, free_at + reload)
        stops = [(hm(r.window_open_time), hm(r.window_close_time), int(SA[(r.brand, r.dock_type)])) for r in g.itertuples()]
        order, _, _, back, arrivals = best_order(stops, start, out, inter)
        for position, (k, arrival) in enumerate(zip(order, arrivals), 1):
            r = g.iloc[k]
            rows.append(dict(trip_no=trip_no, stop=position, order_ref=r.order_ref, outlet_id=r.outlet_id, brand=r.brand, district=district,
                             temp_requirement=r.temp_requirement, depart_depot_min=start, arrival_min=arrival,
                             service_start_min=max(arrival, stops[k][0]), window_open=r.window_open_time, window_close=r.window_close_time,
                             late_min=max(0, arrival - stops[k][1]), spare_min=stops[k][1] - arrival))
        free_at = back
    return rows


def timeline(allocation, S, V, DT, SA, reload=0, delay=0):
    """Stop-by-stop clock of a whole allocation (columns order_ref, decision, vehicle_id, trip_id): one row per served
    order, with the vehicle's trips run in the order of trip_id."""
    orders = S.set_index(S.order_ref.rename('ref'))
    vehicles = V.set_index('vehicle_id')
    served = allocation[allocation.decision == 'served'].copy(); served['trip_id'] = served.trip_id.astype(str)
    rows = []
    for vehicle_id, g in served.groupby('vehicle_id'):
        labels = [t for t in ('1', '2') if (g.trip_id == t).any()]
        for r in vehicle_timeline([orders.loc[g[g.trip_id == t].order_ref] for t in labels], DT, SA, reload, delay):
            r.update(vehicle_id=vehicle_id, vehicle_temp=vehicles.loc[vehicle_id, 'temp'], vehicle_type=vehicles.loc[vehicle_id, 'type'],
                     trip_id=labels[r.pop('trip_no') - 1])
            rows.append(r)
    t = pd.DataFrame(rows).sort_values(['vehicle_id', 'trip_id', 'stop']).reset_index(drop=True)
    for col in ('depart_depot', 'arrival', 'service_start'):
        t[col] = [f'{m // 60:02d}:{m % 60:02d}' for m in t[col + '_min']]
    return t
