"""Exploratory experiments kept apart from the submission package (datathon_final_v3).

    python post_v3_exploration/explore.py        # run from the repository root; writes post_v3_exploration/results.csv

Nothing here reads or writes the package's models or submissions except to load data, code and saved validation
predictions. Three windows are scored: the two validation folds and the extra window 2025-08-18 to 2025-09-27.

  E1  service time: L1 model alone, L2 model alone and their average (pipeline B), alone and inside the final blend
  E2  lateness as a correction to the simulator: sigmoid(logit(p_sim) + g(X)), simulator outputs cross-fitted for training
  E7  probability clipping bounds applied to the final blend
  E8  models compared on the ambiguous stops (expected margin between 0 and 60 minutes)
  E9  log loss expected if the final probabilities were exactly right (mean binary entropy), against the observed log loss
"""
import os
import sys
import warnings

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(os.path.dirname(HERE), 'datathon_final_v3')
sys.path.insert(0, PKG); os.chdir(PKG)

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from src import config as CFG, data, features_b, task1_b
from src.robustness_checks import EXTRA_WINDOW, _fit_crossfit
from src.simulator import RouteSimulator, SpeedTable
import validate

WINDOWS = {**validate.FOLDS, **EXTRA_WINDOW}
clip = lambda p, lo=5e-4: np.clip(p, lo, 1 - lo)
logit = lambda p: np.log(clip(p) / (1 - clip(p)))
rows = []


def add(exp, case, window, **measures):
    rows.extend(dict(experiment=exp, case=case, window=window, measure=k, value=float(v)) for k, v in measures.items())


def svc_scores(y, p):
    return dict(mae=np.abs(p - y).mean(), rmse=np.sqrt(((p - y) ** 2).mean()), bias=(p - y).mean())


def late_scores(y, p):
    return dict(logloss=log_loss(y, np.clip(p, 1e-4, 1 - 1e-4)), auc=roc_auc_score(y, p))


g = data.load_general(); t = data.load_task1(); fests = features_b.festivals(g['calendar'])
XB = features_b.build([('train', t['dtr'], t['ltr']), ('test', t['dte'], t['lte'])], g)
cats = task1_b.categories(XB); outlets = sorted(XB.outlet_id.unique())
saved = pd.concat([pd.read_csv(CFG.MODELS_DIR / 'validation_task1_rows.csv'), pd.read_csv(CFG.MODELS_DIR / 'validation_task1_extra_window_rows.csv')])

for window, (a, b) in WINDOWS.items():
    tr = XB[(XB.part == 'train') & (XB.date < a)]
    va = XB[(XB.part == 'train') & (XB.date >= a) & (XB.date <= b)]
    sv = va[['delivery_id']].merge(saved[saved.fold == window], on='delivery_id', how='left')
    assert sv.A_svc.notna().all() and (sv.y_late.values == va.late.values).all()
    y_s, y_l = va.svc.values, va.late.values
    m = task1_b.fit(tr, cats, outlets, g, fests)
    s = m['sim'].run(va, 300, seed=7)
    Zs = task1_b.prep(va, m['cats'], s); Z = task1_b.prep(va, m['cats'])
    l1, l2 = m['svc_l1'].predict(Zs), m['svc_l2'].predict(Zs)
    b_late = clip((s.p_sim.values + m['late_direct'].predict(Z) + m['late_hybrid'].predict(Zs)) / 3)
    assert np.abs(0.5 * (l1 + l2) - sv.B_svc.values).max() < 1e-6, 'refit does not reproduce the saved pipeline B predictions'

    # E1 service objective
    for case, p in [('L1 model alone (B)', l1), ('L2 model alone (B)', l2), ('Average of L1 and L2 (B, submitted design)', 0.5 * (l1 + l2))]:
        add('E1 service objective', case, window, **svc_scores(y_s, p))
        add('E1 service objective', 'Final blend with: ' + case, window, **svc_scores(y_s, CFG.W_A_SVC * sv.A_svc.values + (1 - CFG.W_A_SVC) * p))
    add('E1 service objective', 'Median of the simulated service time (simulator alone)', window, **svc_scores(y_s, s.svc_sim_med.values))

    # E2 correction model: trees fitted on top of the simulator's log-odds, simulator outputs cross-fitted for the training legs
    sim = RouteSimulator(outlets, fests, SpeedTable(g['traffic_speed'])).fit(tr)
    parts = []
    for days in np.array_split(np.sort(tr.date.unique()), 4):
        held = tr.date.isin(days)
        parts.append(RouteSimulator(outlets, fests, SpeedTable(g['traffic_speed'])).fit(tr[~held]).run(tr[held], 150, seed=1))
    s_tr = pd.concat(parts).loc[tr.index]
    Ztr = task1_b.prep(tr, cats)
    for rounds in (100, 300):
        corr = lgb.train(dict(objective='binary', learning_rate=0.03, num_leaves=15, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8,
                              bagging_freq=1, lambda_l2=5.0, verbose=-1, num_threads=2, seed=1, cat_smooth=20),
                         lgb.Dataset(Ztr, tr.late.values, init_score=logit(s_tr.p_sim.values)), rounds)
        p_corr = 1 / (1 + np.exp(-(logit(s.p_sim.values) + corr.predict(Z, raw_score=True))))
        add('E2 correction model', f'sigmoid(logit(p_sim) + trees), {rounds} rounds', window, **late_scores(y_l, p_corr))
    add('E2 correction model', 'Simulator alone', window, **late_scores(y_l, s.p_sim.values))
    add('E2 correction model', 'Pipeline B (submitted design)', window, **late_scores(y_l, b_late))
    add('E2 correction model', 'Final blend (submitted design)', window, **late_scores(y_l, sv.final_late.values))

    # E7 clipping bounds on the final blend (unclipped blend rebuilt from the two pipelines)
    raw_blend = CFG.W_A_LATE * sv.A_late.values + (1 - CFG.W_A_LATE) * sv.B_late.values
    for lo in (1e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2):
        p = np.clip(raw_blend, lo, 1 - lo)
        add('E7 clipping', f'[{lo:g}, {1 - lo:g}]', window, logloss=log_loss(y_l, p), confident_errors=int(((p <= lo) & (y_l == 1)).sum() + ((p >= 1 - lo) & (y_l == 0)).sum()))

    # E8 ambiguous stops
    margin = (va.slack_close - va.cum_travel_excess).values
    amb = (margin > 0) & (margin <= 60)
    add('E8 ambiguous stops', 'share of legs with an expected margin between 0 and 60 minutes', window, share=amb.mean(), legs=amb.sum(), late_rate=y_l[amb].mean())
    workload = int(round(0.5 * amb.sum()))                              # alert half of the ambiguous stops
    for case, p in [('Simulator alone', s.p_sim.values), ('Pipeline A', sv.A_late.values), ('Pipeline B', sv.B_late.values), ('Final blend', sv.final_late.values)]:
        top = np.argsort(-p[amb])[:workload]
        add('E8 ambiguous stops', case, window, **late_scores(y_l[amb], p[amb]), mean_predicted=p[amb].mean(),
            recall_at_half_workload=y_l[amb][top].sum() / max(1, y_l[amb].sum()))

    # E9 log loss expected under exact calibration
    p = np.clip(sv.final_late.values, 1e-4, 1 - 1e-4)
    add('E9 reducible error', 'Final blend', window, observed_logloss=log_loss(y_l, p), expected_if_exact=float(-(p * np.log(p) + (1 - p) * np.log(1 - p)).mean()))
    print(window, 'done', flush=True)

out = pd.DataFrame(rows)
out.to_csv(os.path.join(HERE, 'results.csv'), index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 80); pd.set_option('display.max_rows', 400)
for exp, q in out.groupby('experiment', sort=False):
    print('==', exp); print(q.pivot_table(index=['case', 'window'], columns='measure', values='value', sort=False).round(4).to_string())
