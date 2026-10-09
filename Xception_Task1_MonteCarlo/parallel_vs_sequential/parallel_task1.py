"""Task 1 PARALLEL variant: Monte Carlo simulator and LightGBM run side by side,
and their final answers are combined with a weighted average.

    branch A  Monte Carlo simulator  -> sim P(late), sim service time
    branch B  LightGBM (static feats) -> P(late), service time (L1/L2 average)
    combine   P(late)  = w_late * A + (1 - w_late) * B      (in log-odds space)
              service  = w_svc  * A + (1 - w_svc)  * B

Compare with the SEQUENTIAL model (mc_task1.Task1Model), where the simulator's
output is an input feature of the LightGBM corrector.
"""
import numpy as np
import pandas as pd
from mc_task1 import Context, build_frame, MonteCarloSimulator, fit_es, lgbm, STATIC

SIM_SVC = "sim_svc_mean"


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def combine_late(p_sim, p_lgb, w):
    return 1 / (1 + np.exp(-(w * logit(p_sim) + (1 - w) * logit(p_lgb))))


def choose_weights(sim_p, sim_s, lgb_p, lgb_s, y_late, y_svc, grid=np.linspace(0, 1, 21)):
    """Weights picked on development out-of-fold predictions only:
    late by log-loss, service by mean absolute error."""
    from sklearn.metrics import log_loss
    ll = [log_loss(y_late, np.clip(combine_late(sim_p, lgb_p, w), 1e-3, 1 - 1e-3)) for w in grid]
    mae = [np.abs(w * sim_s + (1 - w) * lgb_s - y_svc).mean() for w in grid]
    return float(grid[int(np.argmin(ll))]), float(grid[int(np.argmin(mae))]), \
        pd.DataFrame({"w_sim": grid, "late_logloss": ll, "svc_MAE": mae})


class LGBBranch:
    """Branch B: plain LightGBM on static (pre-departure) features."""

    def fit(self, x):
        t = x.date.values
        self.late = fit_es(lgbm("binary", learning_rate=0.03, num_leaves=31, min_child_samples=100),
                           x[STATIC], x.late.values, t)
        self.s2 = fit_es(lgbm("regression", learning_rate=0.03), x[STATIC], x.svc.values, t)
        self.s1 = fit_es(lgbm("regression_l1", learning_rate=0.03), x[STATIC], x.svc.values, t)
        return self

    def predict(self, x):
        return (self.late.predict_proba(x[STATIC])[:, 1],
                0.5 * self.s2.predict(x[STATIC]) + 0.5 * self.s1.predict(x[STATIC]))


class ParallelTask1Model:
    def __init__(self, w_late, w_svc, n_draws=100):
        self.w_late, self.w_svc, self.n_draws = w_late, w_svc, n_draws

    def fit(self, x, ctx):
        self.ctx = ctx
        self.simulator = MonteCarloSimulator(ctx, self.n_draws, seed=123).fit(x)
        self.lgb = LGBBranch().fit(x)
        return self

    def predict_parts(self, x):
        sim = self.simulator.simulate(x)
        p_lgb, s_lgb = self.lgb.predict(x)
        out = pd.DataFrame({"delivery_id": x.delivery_id.values,
                            "sim_late": sim.sim_p_late.values, "sim_svc": sim[SIM_SVC].values,
                            "lgb_late": p_lgb, "lgb_svc": s_lgb})
        out["pred_late_prob"] = np.clip(combine_late(out.sim_late, out.lgb_late, self.w_late), 0.001, 0.999)
        out["pred_service_min"] = np.clip(self.w_svc * out.sim_svc + (1 - self.w_svc) * out.lgb_svc, 1, None)
        return out

    def predict(self, orders, legs):
        x = build_frame(orders, legs, self.ctx)
        p = self.predict_parts(x)[["delivery_id", "pred_service_min", "pred_late_prob"]]
        return orders[["delivery_id"]].merge(p, on="delivery_id", how="left")
