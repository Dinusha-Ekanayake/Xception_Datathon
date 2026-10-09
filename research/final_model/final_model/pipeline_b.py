"""Final Task 1 model: pipeline B with robustness fixes (M4fix) and an automatic no-road-conditions fallback.

    layer 1  route simulator (simulator.py, fixed): 1,000 Monte-Carlo runs per route
             -> p_sim, simulated service (mean/median), arrival mean/q90, margin to close, mu0
    layer 2  LightGBM correction (4 models), same settings as datathon_final_v3/src/task1_b.py:
               service = mean( LightGBM-L1 , LightGBM-L2 )            on planned features + simulator outputs
               P(late) = mean( p_sim , LightGBM direct , LightGBM hybrid )
                         direct: planned features only; hybrid: planned features + simulator outputs
    fallback the same two layers trained with disruption_index = 100, used for dates whose road feed is missing

    model = Task1PipelineB().fit(train_frame, train_frame_no_road, general)
    pred  = model.predict(orders, legs, general)      # one row per order, in the order of `orders`
"""
import time
import numpy as np
import pandas as pd
import lightgbm as lgb

from . import features
from .simulator import RouteSimulator, SpeedTable

VERSION = '2.0.0'
CAT = ['brand', 'dock_type', 'parking_constraint', 'district', 'outlet_id', 'vehicle_id', 'vehicle_type', 'temp_requirement']
NUM = ['seq', 'n_stops', 'lu', 'lv', 'lw', 'order_units', 'order_volume_m3', 'order_weight_kg', 'service_allowance_min', 'dow',
       'monsoon', 'is_payday', 'pay12', 'festival_ramp', 'is_holiday', 'disruption_index', 'spd_pl', 'exp_travel',
       'planned_travel_duration_min', 'distance_km', 'parr', 'pdep', 'wo', 'wc', 'slack_close', 'slack_open', 'cum_allow',
       'cum_travel_excess', 'cum_pwait', 'start_pdep', 'days_deferred', 'cum_units', 'chilled', 'van']   # no trend in trees
SIMF = ['p_sim', 'svc_sim_med', 'arr_sim_mean', 'arr_sim_q90', 'sim_margin', 'mu0']
LGB_PARAMS = dict(learning_rate=0.03, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8,
                  bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=1, cat_smooth=20)
ROUNDS = dict(svc_l1=600, svc_l2=600, late_direct=500, late_hybrid=500)


def _prep(df, cats, sim_out=None):
    """Tree input: categoricals with the TRAINING categories (unseen values -> missing, handled by LightGBM)."""
    Z = df[CAT + NUM].copy()
    for c in CAT:
        Z[c] = pd.Categorical(Z[c], categories=cats[c])
    if sim_out is not None:
        for f in SIMF:
            Z[f] = sim_out[f].values
    return Z


class _Stack:
    """One complete pipeline (simulator + 4 LightGBM models) for one road-feed setting."""

    def fit(self, tr, g, fests, n_sim_train, threads):
        self.cats = {c: sorted(tr[c].dropna().unique()) for c in CAT}
        self.sim = RouteSimulator(sorted(tr.outlet_id.unique()), fests, SpeedTable(g['traffic_speed'])).fit(tr)
        s_tr = self.sim.run(tr, n_sim_train, seed=1)                       # simulator outputs as training features
        Zs, Z = _prep(tr, self.cats, s_tr), _prep(tr, self.cats)
        p = dict(LGB_PARAMS, num_threads=threads)
        self.svc_l1 = lgb.train(dict(p, objective='regression_l1'), lgb.Dataset(Zs, tr.svc.values), ROUNDS['svc_l1'])
        self.svc_l2 = lgb.train(dict(p, objective='regression'), lgb.Dataset(Zs, tr.svc.values), ROUNDS['svc_l2'])
        self.late_direct = lgb.train(dict(p, objective='binary'), lgb.Dataset(Z, tr.late.values), ROUNDS['late_direct'])
        self.late_hybrid = lgb.train(dict(p, objective='binary'), lgb.Dataset(Zs, tr.late.values), ROUNDS['late_hybrid'])
        return self

    def predict(self, x, n_sim, seed):
        s = self.sim.run(x, n_sim, seed=seed)
        Zs, Z = _prep(x, self.cats, s), _prep(x, self.cats)
        svc_l1, svc_l2 = self.svc_l1.predict(Zs), self.svc_l2.predict(Zs)
        late_direct, late_hybrid = self.late_direct.predict(Z), self.late_hybrid.predict(Zs)
        return pd.DataFrame({
            'pred_service_min': np.maximum(1.0, 0.5 * (svc_l1 + svc_l2)),
            'pred_late_prob': np.clip((s.p_sim.values + late_direct + late_hybrid) / 3, 0.0005, 0.9995),
            # components, kept for explanation and monitoring
            'p_sim': s.p_sim.values, 'p_lgb_direct': late_direct, 'p_lgb_hybrid': late_hybrid,
            'svc_sim_mean': s.svc_sim_mean.values, 'svc_sim_median': s.svc_sim_med.values,
            'svc_lgb_l1': svc_l1, 'svc_lgb_l2': svc_l2,
            'arr_mean_min': s.arr_sim_mean.values, 'arr_q90_min': s.arr_sim_q90.values}, index=x.index)


class Task1PipelineB:
    def __init__(self, n_sim=1000, seed=7, n_sim_train=150, threads=4):
        self.n_sim, self.seed, self.n_sim_train, self.threads = n_sim, seed, n_sim_train, threads
        self.version = VERSION

    @staticmethod
    def _labelled(x):
        return x[x.svc.notna() & (x.svc > 0) & x.late.notna() & x.actual_travel_duration_min.notna()]

    def fit(self, x, x_noroad, g, with_fallback=True):
        t0 = time.time()
        fests = features.festivals(g['calendar'])
        tr = self._labelled(x)
        self.main = _Stack().fit(tr, g, fests, self.n_sim_train, self.threads)
        self.fallback = _Stack().fit(self._labelled(x_noroad), g, fests, self.n_sim_train, self.threads) if with_fallback else None
        self.disr_fill = tr.groupby('district').disruption_index.mean().round(3).to_dict()
        self.known_outlets = set(self.main.sim.u)
        self.known_districts = set(tr.district.unique())
        self.train_info = dict(rows=len(tr), first_date=str(tr.date.min()), last_date=str(tr.date.max()),
                               outlets=len(self.known_outlets), districts=len(self.known_districts),
                               shrinkage_k=round(float(self.main.sim.k_shrink), 3),
                               late_penalty=round(float(self.main.sim.bL), 4), fallback=with_fallback,
                               fit_seconds=round(time.time() - t0, 1))
        return self

    def predict_frame(self, x, x_noroad=None):
        """x: feature frame built with disr_fill=self.disr_fill. Dates whose whole road feed is missing are scored by the
        fallback pipeline on x_noroad (same inputs, built with no_road_conditions=True)."""
        imputed = x.get('disr_imputed', pd.Series(0, index=x.index)).astype(int)
        feed_down = imputed.groupby(x.date).transform('min').astype(bool)
        parts = []
        if (~feed_down).any():
            parts.append(self.main.predict(x[~feed_down.values], self.n_sim, self.seed))
        if feed_down.any():
            assert self.fallback is not None and x_noroad is not None, 'road feed missing for a whole date: fallback needed'
            assert (x_noroad.delivery_id.values == x.delivery_id.values).all(), 'x and x_noroad rows must align'
            parts.append(self.fallback.predict(x_noroad[feed_down.values], self.n_sim, self.seed))
        out = pd.concat(parts).loc[x.index]
        out.insert(0, 'delivery_id', x.delivery_id.values)
        out['model_used'] = np.where(feed_down, 'fallback_no_road', 'main')
        out['flag_new_outlet'] = (~x.outlet_id.isin(self.known_outlets)).astype(int).values
        out['flag_new_district'] = (~x.district.isin(self.known_districts)).astype(int).values
        out['flag_disruption_imputed'] = (imputed.values & ~feed_down.values).astype(int)
        return out

    def predict(self, orders, legs, g):
        x = features.build([('test', orders, legs)], g, disr_fill=self.disr_fill)
        xn = None
        if x.get('disr_imputed', pd.Series(0)).groupby(x.date).transform('min').astype(bool).any():
            xn = features.build([('test', orders, legs)], g, no_road_conditions=True)
        p = self.predict_frame(x, xn)
        p['pred_service_min'] = p.pred_service_min.round(2)
        p['pred_late_prob'] = p.pred_late_prob.round(4)
        return orders[['delivery_id']].merge(p, on='delivery_id', how='left', validate='1:1')
