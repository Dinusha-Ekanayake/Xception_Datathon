"""Final Task 1 model: the fixed route simulator (M2fix) with an automatic no-road-conditions fallback.

    model = Task1SimulatorModel().fit(train_frame, train_frame_no_road, general)
    pred  = model.predict(orders, legs, general)      # one row per order, in the order of `orders`

Outputs per stop: pred_service_min (simulated mean service), pred_late_prob (smoothed share of simulated arrivals after
window close), plus the simulated median service, arrival mean / 90th percentile and data-quality flags.
"""
import time
import numpy as np
import pandas as pd

from . import features
from .simulator import RouteSimulator, SpeedTable

VERSION = '1.0.0'


class Task1SimulatorModel:
    def __init__(self, n_sim=1000, seed=7):
        self.n_sim = n_sim          # Monte-Carlo runs per route at prediction
        self.seed = seed            # fixed seed -> identical inputs give identical outputs
        self.version = VERSION

    # ------------------------------------------------------------------ training
    @staticmethod
    def _labelled(x):
        return x[x.svc.notna() & (x.svc > 0) & x.late.notna() & x.actual_travel_duration_min.notna()]

    def fit(self, x, x_noroad, g):
        """x / x_noroad: training feature frames from features.build (with and without road conditions)."""
        t0 = time.time()
        fests = features.festivals(g['calendar'])
        tr, trn = self._labelled(x), self._labelled(x_noroad)
        self.sim = RouteSimulator(sorted(tr.outlet_id.unique()), fests, SpeedTable(g['traffic_speed'])).fit(tr)
        self.sim_fallback = RouteSimulator(sorted(trn.outlet_id.unique()), fests, SpeedTable(g['traffic_speed'])).fit(trn)
        # district means of the disruption index, used when single district-dates are missing in the feed
        self.disr_fill = tr.groupby('district').disruption_index.mean().round(3).to_dict()
        self.known_outlets = set(self.sim.u)
        self.known_districts = set(tr.district.unique())
        self.train_info = dict(rows=len(tr), first_date=str(tr.date.min()), last_date=str(tr.date.max()),
                               outlets=len(self.known_outlets), districts=len(self.known_districts),
                               shrinkage_k=round(float(self.sim.k_shrink), 3), late_penalty=round(float(self.sim.bL), 4),
                               fit_seconds=round(time.time() - t0, 2))
        return self

    # ------------------------------------------------------------------ prediction
    def _simulate(self, sim, x):
        s = sim.run(x, self.n_sim, seed=self.seed)
        k = np.rint(s.p_sim.values * self.n_sim)
        return pd.DataFrame({
            'pred_service_min': s.svc_sim_mean.values,
            # smoothed probability: never exactly 0 or 1; with 1,000 runs the range is [0.0005, 0.9995]
            'pred_late_prob': (k + 0.5) / (self.n_sim + 1),
            'svc_median_min': s.svc_sim_med.values,
            'arr_mean_min': s.arr_sim_mean.values, 'arr_q90_min': s.arr_sim_q90.values}, index=x.index)

    def predict_frame(self, x, x_noroad=None):
        """x: feature frame built with disr_fill=self.disr_fill. Dates whose whole road feed is missing are scored by the
        fallback simulator on x_noroad (required only when such dates exist)."""
        imputed = x.get('disr_imputed', pd.Series(0, index=x.index)).astype(int)
        feed_down = imputed.groupby(x.date).transform('min').astype(bool)          # every row of the date missing
        out = self._simulate(self.sim, x[~feed_down]) if (~feed_down).any() else None
        if feed_down.any():
            assert x_noroad is not None, 'road feed missing for a whole date: pass x_noroad for the fallback model'
            # both frames come from the same inputs and are sorted by (route_id, seq): rows align one to one
            assert (x_noroad.delivery_id.values == x.delivery_id.values).all(), 'x and x_noroad rows must align'
            fb = self._simulate(self.sim_fallback, x_noroad[feed_down.values])
            out = fb if out is None else pd.concat([out, fb])
        out = out.loc[x.index]
        out.insert(0, 'delivery_id', x.delivery_id.values)
        out['model_used'] = np.where(feed_down, 'fallback_no_road', 'main')
        out['flag_new_outlet'] = (~x.outlet_id.isin(self.known_outlets)).astype(int).values
        out['flag_new_district'] = (~x.district.isin(self.known_districts)).astype(int).values
        out['flag_disruption_imputed'] = (imputed.values & ~feed_down.values).astype(int)
        return out

    def predict(self, orders, legs, g):
        """orders: rows like task1_test_inputs.csv; legs: their planned route legs. Returns one row per order in the order
        of `orders`; pred_service_min rounded to 2 decimals, pred_late_prob to 4 (as the submission template)."""
        x = features.build([('test', orders, legs)], g, disr_fill=self.disr_fill)
        xn = None
        if x.get('disr_imputed', pd.Series(0)).groupby(x.date).transform('min').astype(bool).any():
            xn = features.build([('test', orders, legs)], g, no_road_conditions=True)
        p = self.predict_frame(x, xn)
        p['pred_service_min'] = p.pred_service_min.round(2)
        p['pred_late_prob'] = p.pred_late_prob.round(4)
        return orders[['delivery_id']].merge(p, on='delivery_id', how='left', validate='1:1')
