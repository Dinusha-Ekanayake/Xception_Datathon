"""Task 2B feasibility checker written by the team: re-derives all 7 booklet rules from the raw files.
It is our own implementation, not the organisers' check_allocation.py script.
Usage:  python -m src.task2b_checker submissions/submission_task2b.csv
"""
import sys
import pandas as pd

RULES = {1: 'brand & district per trip', 2: 'refrigeration', 3: 'vehicle access (van_only)', 4: 'home depot',
         5: 'whole orders, once', 6: 'capacity (volume & weight)', 7: 'max 2 trips + time budgets (Fresh 270, Style/Tech 480)'}


def check(path_or_df, C=None):
    if C is None:
        from . import config as C
    s = pd.read_csv(C.TEST / 'task2b_peak_day_scenarios.csv'); f = pd.read_csv(C.TEST / 'task2b_peak_day_fleet.csv')
    v = pd.read_csv(C.GENERAL / 'vehicles.csv').set_index('vehicle_id').rename(columns={'depot': 'vdepot'})
    dt = pd.read_csv(C.GENERAL / 'district_travel.csv').set_index('district')
    sa = pd.read_csv(C.GENERAL / 'service_allowance.csv').set_index(['brand', 'dock_type']).service_allowance_min
    tmpl = pd.read_csv(C.TEMPLATES / 'submission_task2b.csv')
    a = (path_or_df.astype(str).replace('nan', '') if isinstance(path_or_df, pd.DataFrame)
         else pd.read_csv(path_or_df, dtype=str, keep_default_na=False))
    err = []
    if list(a.columns) != list(tmpl.columns): err.append('format: columns differ from template')
    if len(a) != len(tmpl) or (a.order_ref.values != tmpl.order_ref.values).any() or (a.outlet_id.values != tmpl.outlet_id.values).any():
        err.append('format: ids / row order differ from template')
    if not a.decision.isin(['served', 'deferred']).all(): err.append('format: decision must be served/deferred')
    d = a[a.decision == 'deferred']
    if ((d.vehicle_id != '') | (d.trip_id != '')).any(): err.append('format: deferred rows must have blank vehicle/trip')
    x = a[a.decision == 'served'].merge(s, on=['order_ref', 'outlet_id'])
    if not x.trip_id.isin(['1', '2']).all(): err.append('format: trip_id must be 1 or 2')
    avail = set(f[f.status == 'available'].vehicle_id)
    bad = set(x.vehicle_id) - avail
    if bad: err.append(f'fleet: unavailable/in_workshop vehicles used {sorted(bad)}')
    x = x[x.vehicle_id.isin(avail)].join(v, on='vehicle_id')
    if a.order_ref.duplicated().any(): err.append('R5 duplicate order rows')
    trips = []
    for (vid, t), g in x.groupby(['vehicle_id', 'trip_id']):
        if g.brand.nunique() > 1 or g.district.nunique() > 1: err.append(f'R1 brand/district mix {vid} trip {t}')
        if ((g.temp_requirement == 'chilled') & (g.temp != 'reefer')).any(): err.append(f'R2 chilled on non-reefer {vid} trip {t}')
        if ((g.parking_constraint == 'van_only') & (g.type != 'van')).any(): err.append(f'R3 van_only outlet on truck {vid} trip {t}')
        if (g.depot != g.vdepot).any(): err.append(f'R4 outlet not in home depot {vid}')
        if g.order_volume_m3.sum() > v.loc[vid, 'volume_cap_m3'] + 1e-9: err.append(f'R6 volume {vid} trip {t}')
        if g.order_weight_kg.sum() > v.loc[vid, 'weight_cap_kg'] + 1e-9: err.append(f'R6 weight {vid} trip {t}')
        dd = g.district.iloc[0]; b = g.brand.iloc[0]; n = len(g)
        mins = dt.loc[dd, 'depot_to_district_freeflow_min'] + dt.loc[dd, 'inter_stop_freeflow_min'] * (n - 1) + sum(sa[(b, k)] for k in g.dock_type)
        trips.append(dict(vehicle_id=vid, trip_id=t, brand=b, district=dd, n_orders=n, minutes=mins, vol=round(g.order_volume_m3.sum(), 3),
                          vol_cap=v.loc[vid, 'volume_cap_m3'], wt=round(g.order_weight_kg.sum(), 1), wt_cap=v.loc[vid, 'weight_cap_kg'],
                          temp=v.loc[vid, 'temp'], type=v.loc[vid, 'type']))
    T = pd.DataFrame(trips)
    for vid, g in T.groupby('vehicle_id'):
        if len(g) > 2: err.append(f'R7 more than 2 trips {vid}')
        if g[g.brand == 'Fresh'].minutes.sum() > 270: err.append(f'R7 Fresh budget {vid}')
        if g[g.brand != 'Fresh'].minutes.sum() > 480: err.append(f'R7 Style/Tech budget {vid}')
    return err, T


if __name__ == '__main__':
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src import config
    e, T = check(sys.argv[1] if len(sys.argv) > 1 else str(config.SUB_DIR / 'submission_task2b.csv'), config)
    print('FEASIBLE: all 7 rules pass' if not e else 'INFEASIBLE'); [print(' -', x) for x in e]
    print(T.sort_values(['vehicle_id', 'trip_id']).to_string(index=False))
