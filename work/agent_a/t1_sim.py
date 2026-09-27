"""Monte-Carlo route simulator using only planned information + learned noise distributions.
Mechanics verified on training data:
  * next leg actual_depart == previous leave_outlet_time (100%)
  * actual_travel ~= planned_travel * 100/speed_index(district, hour_of_actual_depart, monsoon) * 100/disruption_index * eps
  * route start delay (actual_depart - planned_depart at seq 0) is i.i.d. (mean 7.7, same across depot/dow/brand)
  * service starts at max(arrival, window_open)
"""
import numpy as np, pandas as pd
from common import D

def fit_noise(df_tr):
    """df_tr: training rows with actual columns. Returns noise pools."""
    ts = pd.read_csv(D + 'General Data/traffic_speed.csv')
    x = df_tr.copy()
    x['ahr'] = (x.actual_depart_time_m // 60).astype(int) % 24
    x = x.merge(ts.rename(columns={'hour': 'ahr', 'speed_index': 'aspeed'}), on=['district', 'ahr', 'monsoon'], how='left')
    res = x.actual_travel_duration_min / (x.planned_travel_duration_min * 100 / x.aspeed * 100 / x.disruption_index)
    pools = {d: res[x.district.values == d].values for d in x.district.unique()}
    s0 = x[x.seq == 0]
    start = (s0.actual_depart_time_m - s0.planned_depart_time_m).values
    return dict(travel=pools, start=start)

def simulate(df, logsvc0, logsvc1, svc_resid, noise, S=200, seed=0):
    """df sorted by route_id, seq. logsvc0/1: predicted log service if on-time / late.
    Returns DataFrame of sim features aligned to df index."""
    rng = np.random.default_rng(seed)
    ts = pd.read_csv(D + 'General Data/traffic_speed.csv')
    dists = sorted(ts.district.unique()); di = {d: i for i, d in enumerate(dists)}
    spd = np.zeros((len(dists), 24, 2))
    for r in ts.itertuples():
        spd[di[r.district], r.hour, r.monsoon] = r.speed_index
    df = df.reset_index(drop=True)
    routes = df.route_id.values
    ridx = pd.factorize(routes)[0]
    R = ridx.max() + 1; K = df.seq.max() + 1
    pos = df.seq.values
    def arr(v, fill=np.nan):
        a = np.full((R, K), fill, dtype=float); a[ridx, pos] = v; return a
    ptrav = arr(df.planned_travel_duration_min.values)
    openm = arr(df.window_open_time_m.values); close = arr(df.window_close_time_m.values)
    s0 = arr(logsvc0); s1 = arr(logsvc1)
    dstart = np.zeros(R); dstart[ridx[pos == 0]] = df.planned_depart_time_m.values[pos == 0]
    dist_r = np.zeros(R, int); dist_r[ridx] = df.district.map(di).values
    mons_r = np.zeros(R, int); mons_r[ridx] = df.monsoon.values
    disr_r = np.zeros(R); disr_r[ridx] = df.disruption_index.values
    nst = np.zeros(R, int); np.maximum.at(nst, ridx, pos + 1)
    # per-route travel noise pool sampling
    arr_s = np.full((R, K, S), np.nan); svc_s = np.full((R, K, S), np.nan); late_s = np.zeros((R, K, S))
    t = dstart[:, None] + rng.choice(noise['start'], size=(R, S))
    dist_names = dists
    for k in range(K):
        act = nst > k
        if not act.any(): break
        hr = (np.floor(t / 60).astype(int)) % 24
        sp = spd[dist_r[:, None], hr, mons_r[:, None]]
        eps = np.ones((R, S))
        for d, pool in noise['travel'].items():
            m = dist_r == di[d]
            if m.any(): eps[m] = rng.choice(pool, size=(m.sum(), S))
        trav = ptrav[:, k][:, None] * 100 / sp * 100 / disr_r[:, None] * eps
        a = t + np.round(trav)
        late = a > close[:, k][:, None]
        start = np.maximum(a, openm[:, k][:, None])
        ls = np.where(late, s1[:, k][:, None], s0[:, k][:, None]) + rng.choice(svc_resid, size=(R, S))
        sv = np.maximum(np.round(np.exp(ls)), 1)
        arr_s[:, k] = np.where(act[:, None], a, np.nan)
        svc_s[:, k] = np.where(act[:, None], sv, np.nan)
        late_s[:, k] = late
        t = np.where(act[:, None], start + sv, t)
    A = arr_s[ridx, pos]; Sv = svc_s[ridx, pos]; Lt = late_s[ridx, pos]
    cl = df.window_close_time_m.values[:, None]; op = df.window_open_time_m.values[:, None]
    out = pd.DataFrame({
        'sim_p_late': Lt.mean(1),
        'sim_arr_mean': A.mean(1),
        'sim_arr_sd': A.std(1),
        'sim_slack_mean': (cl - A).mean(1),
        'sim_slack_q10': np.quantile(cl - A, 0.1, axis=1),
        'sim_p_early': (A < op).mean(1),
        'sim_wait_mean': np.maximum(op - A, 0).mean(1),
        'sim_svc_mean': Sv.mean(1),
        'sim_svc_median': np.median(Sv, 1),
    })
    return out
