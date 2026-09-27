"""Task 2B v2: decomposed lexicographic MILP (reefer subproblem + ambient subproblem) with
proven-optimal-or-fallback stages and an independent feasibility check."""
import pandas as pd, numpy as np, pulp, sys
from task2b import O, V, dt, TR, D, write
from check_2b import check


MAXF = None
FRESH_BUD = 270
VOLX = 1.0

def build(orders, vehs):
    P = pulp.LpProblem('a', pulp.LpMaximize)

    def ok(o, vid):
        r = O.loc[o]; q = V.loc[vid]
        return ((not r.chilled or q.temp == 'reefer') and (r.parking_constraint != 'van_only' or q.type == 'van')
                and r.order_volume_m3 <= q.volume_cap_m3 and r.order_weight_kg <= q.weight_cap_kg)

    x = {(o, v, t): pulp.LpVariable(f'x_{o}_{v}_{t}', cat='Binary') for o in orders for v in vehs for t in TR if ok(o, v)}
    cb = sorted(set((O.loc[o].brand, O.loc[o].district) for o in orders))
    y = {(v, t, c): pulp.LpVariable(f'y_{v}_{t}_{c[0]}_{c[1]}'.replace(' ', '_'), cat='Binary') for v in vehs for t in TR for c in cb}
    serve = {o: pulp.lpSum(x[k] for k in x if k[0] == o) for o in orders}
    for o in orders:
        P += serve[o] <= 1
    for v in vehs:
        for t in TR:
            P += pulp.lpSum(y[v, t, c] for c in cb) <= 1
            ks = [k for k in x if k[1] == v and k[2] == t]
            for k in ks:
                P += x[k] <= y[v, t, (O.loc[k[0]].brand, O.loc[k[0]].district)]
            for c in cb:  # no empty trips
                P += y[v, t, c] <= pulp.lpSum(x[k] for k in ks if (O.loc[k[0]].brand, O.loc[k[0]].district) == c)
            if MAXF:
                P += pulp.lpSum(x[k] for k in ks if O.loc[k[0]].brand == 'Fresh') <= MAXF
            P += pulp.lpSum(x[k] * O.loc[k[0]].order_volume_m3 for k in ks) <= V.loc[v].volume_cap_m3*VOLX
            P += pulp.lpSum(x[k] * O.loc[k[0]].order_weight_kg for k in ks) <= V.loc[v].weight_cap_kg*VOLX
        P += pulp.lpSum(y[v, 2, c] for c in cb) <= pulp.lpSum(y[v, 1, c] for c in cb)
        for fam, bud in [(['Fresh'], FRESH_BUD), (['Style', 'Tech'], 480)]:
            P += (pulp.lpSum((dt.loc[c[1], 'depot_to_district_freeflow_min'] - dt.loc[c[1], 'inter_stop_freeflow_min']) * y[v, t, c]
                             for t in TR for c in cb if c[0] in fam)
                  + pulp.lpSum((dt.loc[O.loc[k[0]].district, 'inter_stop_freeflow_min'] + O.loc[k[0]].allow) * x[k]
                               for k in x if k[1] == v and O.loc[k[0]].brand in fam)) <= bud
    tm = (pulp.lpSum((dt.loc[k[2][1], 'depot_to_district_freeflow_min'] - dt.loc[k[2][1], 'inter_stop_freeflow_min']) * y[k] for k in y)
          + pulp.lpSum((dt.loc[O.loc[k[0]].district, 'inter_stop_freeflow_min'] + O.loc[k[0]].allow) * x[k] for k in x))
    return P, x, serve, tm


def lex(orders, vehs, stages, time=120):
    P, x, serve, tm = build(orders, vehs); E = dict(serve=serve, tm=tm)
    best = None; vals = []
    for name, fn, sense in stages:
        e = fn(E); P.sense = pulp.LpMaximize if sense == 'max' else pulp.LpMinimize; P.setObjective(e)
        st = P.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=time, threads=2))
        status = pulp.LpStatus[st]
        vv = [x[k].value() for k in x]
        integral = all(a is not None and abs(a - round(a)) < 1e-6 for a in vv)
        if status != 'Optimal' or not integral:
            vals.append((name, 'not proven optimal -> keep previous stage solution')); break
        val = pulp.value(e); vals.append((name, round(val, 3)))
        best = [k for k in x if x[k].value() > 0.5]
        P += (e >= val - 1e-6) if sense == 'max' else (e <= val + 1e-6)
    return vals, best


AR = lambda E: pulp.lpSum(E['serve'][o] for o in E['serve'] if O.loc[o].at_risk)
VOL = lambda E: pulp.lpSum(E['serve'][o] * O.loc[o].order_volume_m3 for o in E['serve'])
CNT = lambda E: pulp.lpSum(E['serve'].values())
TM = lambda E: E['tm']
chil = [o for o in O.index if O.loc[o].chilled]; amb = [o for o in O.index if not O.loc[o].chilled]
reef = [v for v in V.index if V.loc[v].temp == 'reefer']; ambv = [v for v in V.index if V.loc[v].temp != 'reefer']

if __name__ == '__main__':
    print('reefers', reef, 'chilled orders', len(chil), 'vol %.2f' % O.loc[chil].order_volume_m3.sum())
    scen = {
        'POLICY': [('at_risk', AR, 'max'), ('chilled_vol', VOL, 'max'), ('count', CNT, 'max'), ('minutes', TM, 'min')],
        'ALT1_volume_first': [('chilled_vol', VOL, 'max'), ('at_risk', AR, 'max'), ('count', CNT, 'max'), ('minutes', TM, 'min')],
        'ALT2_count_first': [('at_risk', AR, 'max'), ('count', CNT, 'max'), ('chilled_vol', VOL, 'max'), ('minutes', TM, 'min')],
    }
    res = {}
    for nm, st in scen.items():
        vals, sol = lex(chil, reef, st, time=180); res[nm] = sol
        served = set(k[0] for k in sol); d = [o for o in chil if o not in served]
        print(nm, vals)
        print('   deferred chilled:', d, 'vol %.2f' % O.loc[d].order_volume_m3.sum(), 'at-risk deferred', int(O.loc[d].at_risk.sum()),
              'units', int(O.loc[d].order_units.sum()), 'outlets', sorted(O.loc[d].outlet_id))
    va, sa_ = lex(amb, ambv, [('count', CNT, 'max'), ('minutes', TM, 'min')], time=180); print('AMBIENT', va)
    write(res['POLICY'] + sa_, 'submission_task2b.csv')
    write(res['ALT1_volume_first'] + sa_, 'alt_2b_volume_first.csv')
    write(res['ALT2_count_first'] + sa_, 'alt_2b_count_first.csv')
    e, T = check('submission_task2b.csv'); print(T.sort_values(['vehicle_id', 'trip_id']).round(2).to_string())
    for fn in ['alt_2b_volume_first.csv', 'alt_2b_count_first.csv']:
        print(fn, 'feasible' if not check(fn, False)[0] else check(fn, False)[0])
