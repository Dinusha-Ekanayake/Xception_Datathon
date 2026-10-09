"""Test 6: operational edge cases (crash tests) with the main-split models, on planned-only inputs."""
from common import *
import features_b_fix as FBF
import warnings, traceback
D = load(); g0 = D['g']; t = D['t']
mB, mBf, mA = loadc('main_B.pkl'), loadc('main_Bfix.pkl'), loadc('main_A.pkl')
ACT = ['actual_depart_time', 'actual_travel_duration_min', 'arrival_time', 'leave_outlet_time']
L = t['ltr'][t['ltr'].date >= '2026-02-01'].drop(columns=ACT); Dd = t['dtr'][t['dtr'].route_id.isin(L.route_id)]
rc0 = g0['road_conditions']; DFILL = rc0[rc0.date < '2025-10-01'].groupby('district').disruption_index.mean().to_dict()
rng = np.random.default_rng(0)
ns = L.groupby('route_id').size()
routes = sorted(rng.choice(ns[ns >= 3].index, 20, replace=False))
L = L[L.route_id.isin(routes)].copy(); Dd = Dd[Dd.route_id.isin(routes)].copy()
R0 = routes[0]


def shift(s, d):
    m = (data.hhmm_to_min(s) + d) % 1440
    return m.map(lambda v: f'{int(v // 60):02d}:{int(v % 60):02d}' if pd.notna(v) else np.nan)


def sc_single(l, o, g):
    keep = ~((l.route_id == R0) & (l.seq > 0)); keepo = ~((o.route_id == R0) & (o.seq_in_route > 0))
    return l[keep], o[keepo], g
def sc_vehicle(l, o, g):
    l = l.copy(); o = o.copy(); l.loc[l.route_id == R0, 'vehicle_id'] = 'V999'; o.loc[o.route_id == R0, 'vehicle_id'] = 'V999'; return l, o, g
def mk_hour(delta):
    def f(l, o, g):
        l = l.copy(); o = o.copy(); m = l.route_id == R0; mo = o.route_id == R0
        for c in ['planned_depart_time', 'planned_arrival_time']:
            l.loc[m, c] = shift(l.loc[m, c], delta)
        o.loc[mo, 'planned_arrival_time'] = shift(o.loc[mo, 'planned_arrival_time'], delta)
        return l, o, g
    return f
def sc_brand_dock(l, o, g):
    oid = l[l.route_id == R0].to_outlet.iloc[0]; b = l[l.route_id == R0].brand.iloc[0]
    have = set(g['outlets'][g['outlets'].brand == b].dock_type)
    new = [d for d in ['mall_bay', 'street', 'rear_dock'] if d not in have]
    if not new:   # all combos exist for this brand -> invent a dock type
        new = ['loading_bay']
    g = dict(g); oo = g['outlets'].copy(); oo.loc[oo.outlet_id == oid, 'dock_type'] = new[0]; g['outlets'] = oo
    return l, o, g
def sc_new_outlet(l, o, g):
    l = l.copy(); o = o.copy(); m = (l.route_id == R0) & (l.seq == 1); mo = (o.route_id == R0) & (o.seq_in_route == 1)
    l.loc[m, 'to_outlet'] = 'OUT999'; o.loc[mo, 'outlet_id'] = 'OUT999'; return l, o, g
def sc_new_district(l, o, g):
    l = l.copy(); o = o.copy(); l.loc[l.route_id == R0, 'district'] = 'Ampara'; o.loc[o.route_id == R0, 'district'] = 'Ampara'; return l, o, g
def sc_rc_gap(l, o, g):
    d = l[l.route_id == R0].date.iloc[0]; dist = l[l.route_id == R0].district.iloc[0]
    g = dict(g); rc = g['road_conditions']; g['road_conditions'] = rc[~((rc.date == d) & (rc.district == dist))]; return l, o, g


SC = {'baseline (20 routes unmodified)': lambda l, o, g: (l, o, g), 'single-stop route': sc_single,
      'unseen vehicle_id (not in vehicles.csv)': sc_vehicle, 'route start shifted +8h (~noon-13h, beyond training max 11h)': mk_hour(8 * 60),
      'route start shifted to ~22h-23h (later stops wrap past midnight)': mk_hour(19 * 60),
      'route start shifted -2h (~00-02h)': mk_hour(-150),
      'unseen brand x dock_type combination': sc_brand_dock, 'outlet_id missing from outlets.csv': sc_new_outlet,
      'district missing from all general tables': sc_new_district, 'road_conditions row missing for route district-date': sc_rc_gap}
base = {}
rows = []
for sname, f in SC.items():
    l, o, g = f(L, Dd, g0)
    rid = l.route_id == R0
    for mname in ['M4 (B)', 'M4fix (B fixed)', 'M4fix+feat (B fixed sim + fixed features)', 'Alite']:
        rec = dict(test='6_edge_cases', scenario=sname, model=mname)
        with warnings.catch_warnings(record=True) as W:
            warnings.simplefilter('always')
            try:
                if mname.startswith('M4'):
                    x = (FBF.build([('test', o, l)], g, disr_fill=DFILL) if 'feat' in mname else features_b.build([('test', o, l)], g))
                    p = pred_B(mBf if 'fix' in mname else mB, x); p.index = x.route_id.values
                    late, svc, psim = p.M4_late, p.M4_svc, p.M2_late
                    xr = x[x.route_id == R0]
                else:
                    x = features_a.build([('test', l)], [o], g)
                    p = pred_A(mA, x, g['traffic_speed'])
                    xs = features_a.set_categories(x.copy(), mA['cats']).sort_values(['route_id', 'seq']).reset_index(drop=True)
                    p.index = xs.route_id.values
                    late, svc, psim = p.Alite_late, p.Alite_svc, p.Alite_psim
                lr, sr, pr = late[late.index == R0].values, svc[svc.index == R0].values, psim[psim.index == R0].values
                rec.update(crashed='no', n_rows_out=len(late), n_rows_in=len(o), n_nan=int(np.isnan(late).sum() + np.isnan(svc).sum()),
                           route_p_late=np.round(lr, 3).tolist(), route_p_sim=np.round(pr, 3).tolist(), route_svc=np.round(sr, 1).tolist(),
                           out_of_range=int(((late < 0) | (late > 1)).sum() + (svc <= 0).sum()))
            except Exception as e:
                rec.update(crashed='yes', error=f'{type(e).__name__}: {str(e)[:200]}')
            msgs = sorted({f'{w.category.__name__}: {str(w.message)[:90]}' for w in W})
            rec['warnings'] = ' | '.join(msgs)[:400]
        rows.append(rec); log(sname, mname, rec.get('crashed'), rec.get('error', ''), rec.get('route_p_late', ''))
R = pd.DataFrame(rows); R.to_csv(OUT / 't6.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 120)
print(R[['scenario', 'model', 'crashed', 'n_rows_in', 'n_rows_out', 'n_nan', 'route_p_late', 'route_p_sim', 'route_svc', 'error', 'warnings']].to_string())
