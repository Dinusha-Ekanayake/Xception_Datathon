"""Final Task 1 model: Monte-Carlo route simulator (derived from datathon_final_v3/src/simulator.py).

Changes against the package simulator (robustness fixes, research/task1_recommended_architecture.md section 6.3):
  (i) service model: intercept + brand x dock_type fixed effects + outlet effects shrunk by empirical Bayes
      (iterative ridge); an unseen outlet gets effect 0, i.e. its brand x dock_type mean.
  (ii) unseen district: speed lookup falls back to the all-district mean for that hour/monsoon; travel noise falls
      back to the pooled residuals of all districts.

Structure found in the training routes:
  * route start delay  = actual_depart - planned_depart at seq 0, drawn from one pooled empirical distribution (mean 7.7
                         min). In the data it is about twice as long when festival_ramp >= 0.6; the test window has no
                         festival ramp, so the pooled draw is used (docs/data_preprocessing.md)
  * travel             = planned x 100/speed_index[district, hour(actual depart), monsoon] x 100/disruption[district, date]
                         x dow factor x exp(eps),  eps ~ district-specific empirical residuals (hill districts ~0.35 sd)
  * arrival            = depart + travel;  service starts at max(arrival, window_open)
  * log service        = parametric outlet model (outlet FE, log units/volume/weight, dow, monsoon, payday, the two days
                         after payday, holiday,
                         chilled, van, trend, festival-specific ramps) + beta_L * late + route effect + empirical residual
  * next depart        = service start + service (delay propagates along the route)
P(late) = share of simulated paths whose arrival exceeds window_close.
"""
import numpy as np
import pandas as pd

DOW = [0, 1, 2, 3, 4, 5]
SVC_COLS = ['lu', 'lv', 'lw', 'monsoon', 'is_payday', 'pay12', 'is_holiday', 'chilled', 'van', 'trend']


class SpeedTable:
    def __init__(self, ts):
        self.DI = {d: i for i, d in enumerate(sorted(ts.district.unique()))}
        self.SPD = np.zeros((len(self.DI) + 1, 24, 2))          # last row = all-district mean (fix ii)
        for r in ts.itertuples():
            self.SPD[self.DI[r.district], r.hour, r.monsoon] = r.speed_index
        self.SPD[-1] = self.SPD[:-1].mean(0)
        self.UNK = len(self.DI)

    def idx(self, districts):
        return np.array([self.DI.get(d, self.UNK) for d in np.asarray(districts)], dtype=int)

    def lookup(self, didx, t, mon):
        h = (np.floor(np.asarray(t) / 60).astype(int)) % 24
        return self.SPD[didx, h, np.asarray(mon)]


class RouteSimulator:
    def __init__(self, outlets, festivals, speed_table):
        self.outlets = list(outlets); self.fests = list(festivals); self.st = speed_table

    def design(self, df, late=None):
        """Fixed effects only: intercept, brand x dock_type, dow, covariates, festival ramps, late (outlet effects separate)."""
        bd = (df.brand.astype(str) + '|' + df.dock_type.astype(str)).values
        M = [np.ones(len(df))] + [(bd == b).astype(float) for b in self.bd_levels[1:]]
        M += [(df.dow == dw).values.astype(float) for dw in DOW[1:]]
        M += [df[c].values.astype(float) for c in SVC_COLS + ['fr_' + f for f in self.fests]]
        M.append(np.zeros(len(df)) if late is None else np.asarray(late, float))
        return np.column_stack(M)

    def outlet_eff(self, df):
        return df.outlet_id.map(self.u).fillna(0.0).values

    def fit(self, tr, n_iter=8):
        self.bd_levels = sorted((tr.brand.astype(str) + '|' + tr.dock_type.astype(str)).unique())
        A = self.design(tr, tr.late.values); y = np.log(tr.svc.values)
        oid = tr.outlet_id.values; u = pd.Series(0.0, index=pd.unique(oid))
        k = 1.0
        for _ in range(n_iter):                                   # EB / ridge on outlet effects, alternating
            uo = pd.Series(oid).map(u).values
            beta = np.linalg.lstsq(A, y - uo, rcond=None)[0]
            r = y - A @ beta
            g = pd.Series(r).groupby(oid).agg(['sum', 'count', 'mean'])
            s2 = (r - pd.Series(oid).map(g['mean']).values).var()
            tau2 = max(1e-6, g['mean'].var() - (s2 / g['count']).mean())
            k = s2 / tau2
            u = g['sum'] / (g['count'] + k)
        self.u = u.to_dict(); self.k_shrink = k
        self.beta = beta; self.bL = self.beta[-1]
        res = y - A @ self.beta - self.outlet_eff(tr)
        rm = pd.Series(res).groupby(tr.route_id.values).agg(['mean', 'count'])
        self.var_r = max(0, rm['mean'].var() - (res.var() / rm['count']).mean())     # route-level random effect
        self.svc_res = res; self.sd_res = res.std()
        base = tr.planned_travel_duration_min * 100 / tr.disruption_index
        spd = self.st.lookup(self.st.idx(tr.district.values), tr.actual_depart_time_m.values, tr.monsoon.values)
        lr = np.log(tr.actual_travel_duration_min.clip(lower=0.5) / (base * 100 / spd))
        self.dow_tr = pd.Series(lr).groupby(tr.dow.values).mean().to_dict()
        self.tr_res = (lr - tr.dow.map(self.dow_tr)).values
        self.tr_res_d = {self.st.idx([d])[0]: self.tr_res[(tr.district == d).values] for d in tr.district.unique()}
        f = tr[tr.seq == 0]; self.dd = (f.actual_depart_time_m - f.pdep).values
        return self

    def mu0(self, df):
        return self.design(df, None) @ self.beta + self.outlet_eff(df)

    def run(self, df, N=300, seed=0):
        rng = np.random.default_rng(seed)
        df = df.sort_values(['route_id', 'seq']); idx = df.index.values
        mu0 = self.mu0(df); n = len(df)
        rid = df.route_id.values; seq = df.seq.values
        routes, rinv = np.unique(rid, return_inverse=True); R = len(routes)
        dep = np.zeros((R, N))
        reff = rng.normal(0, np.sqrt(self.var_r), (R, N))
        scale = np.sqrt(max(1e-6, 1 - self.var_r / self.sd_res ** 2))
        arr_out = np.zeros((n, N)); svc_out = np.zeros((n, N))
        dist = self.st.idx(df.district.values); mon = df.monsoon.values
        base = (df.planned_travel_duration_min * 100 / df.disruption_index * np.exp(df.dow.map(self.dow_tr).fillna(0.0))).values
        pdep = df.pdep.values; wo = df.wo.values; wc = df.wc.values
        for k in range(seq.max() + 1):
            ii = np.where(seq == k)[0]; rr = rinv[ii]
            if k == 0:
                dep[rr] = pdep[ii][:, None] + rng.choice(self.dd, (len(ii), N))
            d = dep[rr]
            h = (np.floor(d / 60).astype(int)) % 24
            sp = self.st.SPD[dist[ii][:, None], h, mon[ii][:, None]]
            eps = np.zeros((len(ii), N))
            for dd_ in np.unique(dist[ii]):
                jj = np.where(dist[ii] == dd_)[0]; eps[jj] = rng.choice(self.tr_res_d.get(dd_, self.tr_res), (len(jj), N))   # fix ii: pooled
            tt = base[ii][:, None] * 100 / sp * np.exp(eps)
            a = np.round(d + tt)
            late = a > wc[ii][:, None]
            ls = mu0[ii][:, None] + self.bL * late + reff[rr] + scale * rng.choice(self.svc_res, (len(ii), N))
            sv = np.maximum(1, np.round(np.exp(ls)))
            dep[rr] = np.maximum(a, wo[ii][:, None]) + sv
            arr_out[ii] = a; svc_out[ii] = sv
        out = pd.DataFrame({'p_sim': (arr_out > wc[:, None]).mean(1), 'svc_sim_med': np.median(svc_out, 1),
                            'svc_sim_mean': svc_out.mean(1), 'arr_sim_mean': arr_out.mean(1),
                            'arr_sim_q90': np.quantile(arr_out, .9, axis=1), 'mu0': mu0}, index=idx)
        out['sim_margin'] = df.wc.values - out.arr_sim_mean.values
        return out.loc[df.index]
