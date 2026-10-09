"""Final Task 1 model: leg-level feature frame (derived from datathon_final_v3/src/features_b.py), with input guards:
  * disruption_index missing (feed down, or a district-date row absent) -> fill value (default: district mean of the
    training period, `disr_fill`; unknown district -> mean of all districts); a flag column disr_imputed is added.
  * outlet absent from outlets.csv -> window times taken from the order rows (deliveries carry them).
  * district absent from traffic_speed -> all-district mean speed for that hour/monsoon.
"""
"""Task 1 leg-level feature frame for pipeline B (mechanism-first).

Every feature is known at planning time: planned times, order size, outlet/vehicle attributes, calendar, the published
traffic_speed table and the date-specific road_conditions table. Labels are attached for rows with actual times.
"""
import numpy as np
import pandas as pd
from .data_io import hhmm_to_min


def build(parts, g, no_road_conditions=False, disr_fill=None, feed_missing=False):
    """parts: list of (part_name, deliveries_df, legs_df). g: dict of general tables (data.load_general()).
    no_road_conditions=True replaces disruption_index by 100 (clear roads) -> fallback model features."""
    o, sa, cal, ts, rc, dt = g['outlets'], g['service_allowance'], g['calendar'], g['traffic_speed'], g['road_conditions'], g['district_travel']
    out = []
    for part, d, l in parts:
        d = d[d.route_id.notna()]
        x = l.merge(d[['route_id', 'seq_in_route', 'delivery_id', 'order_date', 'dispatch_status', 'temp_requirement',
                       'order_units', 'order_weight_kg', 'order_volume_m3', 'window_open_time', 'window_close_time']].rename(
                    columns={'window_open_time': 'ord_wo', 'window_close_time': 'ord_wc'}),
                    left_on=['route_id', 'seq'], right_on=['route_id', 'seq_in_route'], how='left')
        assert x.delivery_id.notna().all(), 'every leg must match exactly one order'
        x['part'] = part
        out.append(x)
    x = pd.concat(out, ignore_index=True)
    x = x.merge(o[['outlet_id', 'dock_type', 'parking_constraint', 'mall_window', 'window_open_time', 'window_close_time']],
                left_on='to_outlet', right_on='outlet_id', how='left')
    x = x.merge(sa, on=['brand', 'dock_type'], how='left')
    x = x.merge(cal[['date', 'is_payday', 'pay12', 'festival_ramp', 'is_holiday', 'is_weekend', 'iso_week']], on='date', how='left')
    x = x.merge(rc, on=['district', 'date'], how='left')
    x = x.merge(dt[['district', 'free_flow_kmh', 'road_class', 'inter_stop_freeflow_min', 'depot_to_district_freeflow_min']],
                on='district', how='left')
    x['window_open_time'] = x.window_open_time.fillna(x.ord_wo); x['window_close_time'] = x.window_close_time.fillna(x.ord_wc)
    if no_road_conditions:
        x['disruption_index'] = 100.0
    else:
        if feed_missing:
            x['disruption_index'] = np.nan
        x['disr_imputed'] = x.disruption_index.isna().astype(int)
        fill = disr_fill or {}
        dflt = np.mean(list(fill.values())) if fill else 100.0
        x['disruption_index'] = x.disruption_index.astype(float).fillna(x.district.map(fill)).fillna(dflt)
    for c in ['planned_depart_time', 'planned_arrival_time', 'window_open_time', 'window_close_time']:
        x[c[:-5] + '_m'] = hhmm_to_min(x[c])
    for c in ['actual_depart_time', 'arrival_time', 'leave_outlet_time']:
        if c in x:
            x[c + '_m'] = hhmm_to_min(x[c])
    x = x.sort_values(['route_id', 'seq']).reset_index(drop=True)
    x['wo'] = x.window_open_m; x['wc'] = x.window_close_m; x['parr'] = x.planned_arrival_m; x['pdep'] = x.planned_depart_m
    x['pdep_hr'] = (x.pdep // 60).astype(int)
    T = ts.set_index(['district', 'hour', 'monsoon']).speed_index
    x['spd_pl'] = T.reindex(pd.MultiIndex.from_arrays([x.district, x.pdep_hr, x.monsoon])).values
    Tm = ts.groupby(['hour', 'monsoon']).speed_index.mean()
    x['spd_pl'] = x.spd_pl.fillna(pd.Series(Tm.reindex(pd.MultiIndex.from_arrays([x.pdep_hr, x.monsoon])).values, index=x.index))
    # mechanism: expected travel = planned x 100/speed x 100/disruption (log-coefficients measured -0.995 / -1.003)
    x['exp_travel'] = x.planned_travel_duration_min * 100 / x.spd_pl * 100 / x.disruption_index
    x['n_stops'] = x.groupby('route_id').seq.transform('size')
    x['slack_close'] = x.wc - x.parr
    x['slack_open'] = x.wo - x.parr
    x['cum_allow'] = x.groupby('route_id').service_allowance_min.cumsum() - x.service_allowance_min
    x['cum_travel_excess'] = x.groupby('route_id').exp_travel.cumsum() - x.groupby('route_id').planned_travel_duration_min.cumsum()
    x['pwait'] = np.maximum(0, x.wo - x.parr)                 # the planner ignores early-arrival waits
    x['cum_pwait'] = x.groupby('route_id').pwait.cumsum() - x.pwait
    x['start_pdep'] = x.groupby('route_id').pdep.transform('first')
    x['days_deferred'] = (pd.to_datetime(x.date) - pd.to_datetime(x.order_date)).dt.days
    x['lu'] = np.log(x.order_units); x['lv'] = np.log(x.order_volume_m3); x['lw'] = np.log(x.order_weight_kg)
    x['chilled'] = (x.temp_requirement == 'chilled').astype(int)
    x['van'] = (x.vehicle_type == 'van').astype(int)
    if 'leave_outlet_time_m' in x:
        x['svc'] = x.leave_outlet_time_m - np.maximum(x.arrival_time_m, x.wo)   # label (see data.py)
        x['late'] = (x.arrival_time_m > x.wc).astype(float)
        x.loc[x.leave_outlet_time_m.isna(), ['svc', 'late']] = np.nan
    x['cum_units'] = x.groupby('route_id').order_units.cumsum() - x.order_units
    x['trend'] = (pd.to_datetime(x.date) - pd.Timestamp('2024-01-01')).dt.days / 365.0   # parametric model only, never trees
    c2 = cal.copy(); c2['fest_next'] = c2.festival.bfill()
    x = x.merge(c2[['date', 'fest_next']], on='date', how='left')
    for f in festivals(cal):
        x['fr_' + f] = x.festival_ramp * (x.fest_next == f)          # festival-specific ramps
    return x


def festivals(cal):
    return sorted(cal.festival.dropna().unique())
