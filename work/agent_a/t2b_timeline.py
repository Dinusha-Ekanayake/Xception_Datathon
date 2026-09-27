"""Indicative window check (not a booklet rule), B's convention: Fresh trip1 departs 03:30, trip2 departs 03:30+trip1 minutes;
Style/Tech depart 09:00; stops in window-close order; wait for open."""
import pandas as pd, sys
from t2b import S, DT
hm = lambda s: int(s[:2]) * 60 + int(s[3:])
def late_stops(path):
    a = pd.read_csv(path, dtype=str, keep_default_na=False); a = a[a.decision == 'served'].merge(S, on=['order_ref', 'outlet_id'])
    v = []
    for vid, g in a.groupby('vehicle_id'):
        clock = {'F': 210, 'O': 540}
        for t in ['1', '2']:
            gg = g[g.trip_id == t]
            if gg.empty: continue
            fam = 'F' if gg.brand.iloc[0] == 'Fresh' else 'O'; d = gg.district.iloc[0]
            start = clock[fam]; now = start + DT.loc[d, 'depot_to_district_freeflow_min']
            for i, r in enumerate(gg.sort_values('window_close_time').itertuples()):
                if i: now += DT.loc[d, 'inter_stop_freeflow_min']
                now = max(now, hm(r.window_open_time))
                if now > hm(r.window_close_time): v.append((vid, t, r.order_ref, now - hm(r.window_close_time)))
                now += r.allow
            tm = DT.loc[d, 'depot_to_district_freeflow_min'] + DT.loc[d, 'inter_stop_freeflow_min'] * (len(gg) - 1) + gg.allow.sum()
            clock[fam] = start + tm
    return v
for p in sys.argv[1:]:
    v = late_stops(p); print(p, 'late stops', len(v), 'max min late', max([x[3] for x in v], default=0))
