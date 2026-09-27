"""Decomposition bound: reefers are the only chilled carriers; ambient orders fit on ambient fleet.
Solve (a) max chilled orders on reefers alone, (b) all ambient orders on ambient-only vehicles. Sum = upper bound on joint max count
(any joint solution serves <= max_chilled chilled orders and <= n_ambient_servable ambient)."""
import t2b_cpsat as C
from ortools.sat.python import cp_model
import pandas as pd, sys
orders_all, veh_all = C.orders, C.veh
def sub(order_mask, veh_mask, obj='count', tl=120):
    C.orders = orders_all[order_mask].reset_index(drop=True); C.veh = veh_all[veh_mask].reset_index(drop=True)
    C.groups = sorted(set(C.orders.grp))
    m, x, served, n, prio, vol, trips = C.build()
    m.Maximize(n if obj=='count' else prio)
    s = cp_model.CpSolver(); s.parameters.max_time_in_seconds = tl; s.parameters.num_workers = 4
    st = s.Solve(m)
    res = [(C.orders.loc[i,'order_ref']) for i in served if s.Value(served[i])]
    return s.StatusName(st), s.ObjectiveValue(), s.BestObjectiveBound(), res
chil = orders_all.temp_requirement=='chilled'
print('chilled on reefers:', sub(chil, veh_all.temp=='reefer')[:3])
print('ambient on ambient fleet:', sub(~chil, veh_all.temp=='ambient')[:3], 'n ambient', (~chil).sum())
