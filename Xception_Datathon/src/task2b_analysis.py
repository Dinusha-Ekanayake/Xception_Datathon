"""Task 2B supporting calculations for the written policy: bounds, the cost of the service-recovery rule, and what
releasing workshop reefers would change. Uses the same CP-SAT model as the allocation (src/task2b.py).

    python -m src.task2b_analysis          # writes models/task2b_bounds.json

Every figure is the objective value of a lexicographic solve on the chilled/reefer sub-problem (chilled orders can only
ride reefers, so that sub-problem is independent of the ambient one). A figure is exact only when its status is OPTIMAL.
"""
import json
import time

import pandas as pd

from . import config as C, task2b

PUTTALAM_REF = 'S1-083'      # the chilled order that was deferred yesterday and lies in the farthest district
MAX_FRESH_STOPS = 5          # the policy's realism cap, as in task2b.solve


def _solve(orders, veh, DT, stages, force=(), max_stops=None):
    sol, vals = task2b.lex(orders, veh, DT, stages, force_refs=force, max_fresh_stops=max_stops)
    out = {}
    for name, (value, status) in vals.items():
        out[name] = {'value': value / 1000 if name == 'volume' else value, 'status': status}
    out['deferred'] = sorted(sol[sol.decision == 'deferred'].order_ref)
    return out


def run(log=print):
    inp = task2b.load_inputs(C)
    S, AV, DT, V, F = inp['S'], inp['AV'], inp['DT'], inp['V'], inp['F']
    chil = S.temp_requirement == 'chilled'
    CH, RE = S[chil], AV[AV.temp == 'reefer']
    must = S[(S.deferred_yesterday == 1) | (chil & (S.parking_constraint == 'van_only'))].order_ref.tolist()
    must_ch = [r for r in must if r in set(CH.order_ref)]
    workshop = F[F.status != 'available'].merge(V, on='vehicle_id')
    ws_reefer_trucks = workshop[(workshop.temp == 'reefer') & (workshop.type == 'truck') & (workshop.depot == 'Peliyagoda')]
    ws_reefer_trucks = ws_reefer_trucks.sort_values(['volume_cap_m3', 'vehicle_id'], ascending=[False, True])
    big = ws_reefer_trucks.vehicle_id.tolist()[:2]                      # the two largest workshop reefer trucks
    res = {'chilled_orders': int(len(CH)), 'chilled_m3': round(float(CH.order_volume_m3.sum()), 3),
           'reefers_available': RE.vehicle_id.tolist(), 'must_serve_chilled': must_ch,
           'workshop_reefer_trucks': ws_reefer_trucks.vehicle_id.tolist(), 'cases': {}}
    plus2 = pd.concat([RE, ws_reefer_trucks[ws_reefer_trucks.vehicle_id.isin(big)][RE.columns]], ignore_index=True)
    cases = [
        ('no policy: most chilled orders, then most m3', CH, RE, ['count', 'volume'], (), None),
        (f'only {PUTTALAM_REF} forced: most chilled orders', CH, RE, ['count'], [PUTTALAM_REF], None),
        (f'policy must-serve set without {PUTTALAM_REF}: most chilled orders, then most m3', CH, RE, ['count', 'volume'],
         [r for r in must_ch if r != PUTTALAM_REF], MAX_FRESH_STOPS),
        ('policy (all must-serve orders forced): most chilled orders, then most m3', CH, RE, ['count', 'volume'], must_ch, MAX_FRESH_STOPS),
        (f'policy, plus workshop reefers {" and ".join(big)}: most chilled orders, then most m3', CH, plus2, ['count', 'volume'], must_ch, MAX_FRESH_STOPS),
        ('no policy, ambient orders on the ambient fleet: most orders', S[~chil], AV[AV.temp == 'ambient'], ['count'], (), None),
    ]
    for name, orders, veh, stages, force, cap in cases:
        t0 = time.time()
        res['cases'][name] = _solve(orders, veh, DT, stages, force, cap)
        assert all(v['status'] == 'OPTIMAL' for k, v in res['cases'][name].items() if k != 'deferred'), f'not proven optimal: {name}'
        log(f'{name}: ' + ', '.join(f'{k} {v["value"]} ({v["status"]})' for k, v in res['cases'][name].items() if k != 'deferred')
            + f' [{time.time() - t0:.0f}s]')
    return res


if __name__ == '__main__':
    r = run(log=lambda *a: print(*a, flush=True))
    with open(C.MODELS_DIR / 'task2b_bounds.json', 'w', encoding='utf-8') as fh:
        json.dump(r, fh, indent=1)
    print('written', C.display_path(C.MODELS_DIR / 'task2b_bounds.json'))
