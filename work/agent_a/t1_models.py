"""Task 1: stage-1 service model -> Monte-Carlo route sim -> stage-2 GBMs. Time-based validation."""
import sys, json, warnings
warnings.filterwarnings('ignore')
from common import *
from t1_features import CAT, NUM
from t1_sim import fit_noise, simulate
import lightgbm as lgb, xgboost as xgb
from catboost import CatBoostRegressor, CatBoostClassifier
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score, brier_score_loss, mean_absolute_error, mean_squared_error

df = pd.read_pickle('t1_df.pkl')
for c in CAT:
    df[c] = df[c].astype('category')
SIM = ['sim_p_late', 'sim_arr_mean', 'sim_arr_sd', 'sim_slack_mean', 'sim_slack_q10', 'sim_p_early',
       'sim_wait_mean', 'sim_svc_mean', 'sim_svc_median']
FEAT = NUM + CAT
P1 = dict(n_estimators=600, learning_rate=0.03, num_leaves=63, min_child_samples=40, subsample=0.8, subsample_freq=1,
          colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, n_jobs=4)

def stage1(tr, ev):
    """log-service model with actual `late` flag as a feature (used by simulator to plug in simulated lateness)."""
    f = FEAT + ['late']
    y = np.log(tr.service_min.values)
    oof0 = np.zeros(len(tr)); oof1 = np.zeros(len(tr)); oof = np.zeros(len(tr))
    for a, b in GroupKFold(4).split(tr, groups=tr.route_id):
        m = lgb.LGBMRegressor(**P1).fit(tr.iloc[a][f], y[a])
        X = tr.iloc[b][f].copy(); oof[b] = m.predict(X)
        X['late'] = 0.0; oof0[b] = m.predict(X); X['late'] = 1.0; oof1[b] = m.predict(X)
    m = lgb.LGBMRegressor(**P1).fit(tr[f], y)
    X = ev[f].copy(); X['late'] = 0.0; e0 = m.predict(X); X['late'] = 1.0; e1 = m.predict(X)
    resid = y - oof
    return oof0, oof1, e0, e1, resid

def add_sim(tr, ev, S=200):
    o0, o1, e0, e1, resid = stage1(tr, ev)
    noise = fit_noise(tr)
    st = simulate(tr, o0, o1, resid, noise, S=S, seed=1)
    se = simulate(ev, e0, e1, resid, noise, S=S, seed=2)
    tr = pd.concat([tr.reset_index(drop=True), st], axis=1)
    ev = pd.concat([ev.reset_index(drop=True), se], axis=1)
    return tr, ev

PR = dict(n_estimators=800, learning_rate=0.03, num_leaves=31, min_child_samples=50, subsample=0.8, subsample_freq=1,
          colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, n_jobs=4)
PC = dict(PR)

def reg_models(tr, ev, sim=True):
    f = FEAT + (SIM if sim else [])
    y = tr.service_min.values
    out = {}
    out['lgb_l2'] = lgb.LGBMRegressor(**PR).fit(tr[f], y).predict(ev[f])
    out['lgb_l1'] = lgb.LGBMRegressor(objective='l1', **PR).fit(tr[f], y).predict(ev[f])
    out['lgb_huber'] = lgb.LGBMRegressor(objective='huber', alpha=15, **PR).fit(tr[f], y).predict(ev[f])
    out['lgb_log'] = np.exp(lgb.LGBMRegressor(**PR).fit(tr[f], np.log(y)).predict(ev[f]))
    xm = xgb.XGBRegressor(n_estimators=800, learning_rate=0.03, max_depth=7, subsample=0.8, colsample_bytree=0.8,
                          enable_categorical=True, tree_method='hist', n_jobs=4, min_child_weight=20)
    out['xgb_l2'] = xm.fit(tr[f], y).predict(ev[f])
    cb = CatBoostRegressor(iterations=1500, learning_rate=0.06, depth=6, loss_function='RMSE', verbose=0, thread_count=4,
                           cat_features=[c for c in f if c in CAT])
    out['cat_l2'] = cb.fit(tr[f].astype({c: str for c in CAT}), y).predict(ev[f].astype({c: str for c in CAT}))
    out['ens_l2'] = (out['lgb_l2'] + out['xgb_l2'] + out['cat_l2']) / 3
    return out

def clf_models(tr, ev, sim=True):
    f = FEAT + (SIM if sim else [])
    y = tr.late.values
    out = {}
    out['lgb'] = lgb.LGBMClassifier(**PC).fit(tr[f], y).predict_proba(ev[f])[:, 1]
    xm = xgb.XGBClassifier(n_estimators=800, learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.8,
                           enable_categorical=True, tree_method='hist', n_jobs=4, min_child_weight=20)
    out['xgb'] = xm.fit(tr[f], y).predict_proba(ev[f])[:, 1]
    cb = CatBoostClassifier(iterations=1500, learning_rate=0.06, depth=6, verbose=0, thread_count=4,
                            cat_features=[c for c in f if c in CAT])
    out['cat'] = cb.fit(tr[f].astype({c: str for c in CAT}), y).predict_proba(ev[f].astype({c: str for c in CAT}))[:, 1]
    out['ens'] = (out['lgb'] + out['xgb'] + out['cat']) / 3
    return out

def reg_metrics(y, p):
    return dict(MAE=round(mean_absolute_error(y, p), 3), RMSE=round(mean_squared_error(y, p) ** 0.5, 3))

def clf_metrics(y, p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return dict(logloss=round(log_loss(y, p), 4), brier=round(brier_score_loss(y, p), 4),
                AUC=round(roc_auc_score(y, p), 4) if len(set(y)) > 1 else None)

def run_fold(name, trm, evm):
    tr = df[trm].copy(); ev = df[evm].copy()
    tr, ev = add_sim(tr, ev)
    res = {'fold': name, 'n_train': len(tr), 'n_eval': len(ev)}
    ys = ev.service_min.values; yl = ev.late.values
    # service baselines
    R = {}
    R['base_allowance'] = reg_metrics(ys, ev.service_allowance_min)
    om = tr.groupby('outlet_id', observed=True).service_min.median(); R['base_outlet_median'] = reg_metrics(ys, ev.outlet_id.map(om).astype(float))
    omean = tr.groupby('outlet_id', observed=True).service_min.mean(); R['base_outlet_mean'] = reg_metrics(ys, ev.outlet_id.map(omean).astype(float))
    R['sim_svc_mean_only'] = reg_metrics(ys, ev.sim_svc_mean)
    for s in [False, True]:
        for k, p in reg_models(tr, ev, sim=s).items():
            R[f'{k}{"+sim" if s else ""}'] = reg_metrics(ys, p)
            if s: ev[f'svc_{k}'] = p
    res['service'] = R
    C = {}
    C['base_rate'] = clf_metrics(yl, np.full(len(yl), tr.late.mean()))
    br = tr.groupby('outlet_id', observed=True).late.mean(); C['base_outlet_rate'] = clf_metrics(yl, ev.outlet_id.map(br).astype(float))
    lr = LogisticRegression(max_iter=1000).fit(tr[['slack_close', 'planned_arrival_time_m', 'seq']], tr.late)
    C['logreg_slack'] = clf_metrics(yl, lr.predict_proba(ev[['slack_close', 'planned_arrival_time_m', 'seq']])[:, 1])
    C['sim_p_late_raw'] = clf_metrics(yl, ev.sim_p_late)
    for s in [False, True]:
        for k, p in clf_models(tr, ev, sim=s).items():
            C[f'{k}{"+sim" if s else ""}'] = clf_metrics(yl, p)
            if s: ev[f'late_{k}'] = p
    res['late'] = C
    # calibration table for ens+sim
    b = pd.cut(ev.late_ens, [0, .05, .1, .2, .3, .5, .7, .9, 1.0])
    res['calib'] = ev.groupby(b, observed=True).agg(n=('late', 'size'), pred=('late_ens', 'mean'), obs=('late', 'mean')).round(3).reset_index().astype(str).values.tolist()
    ev.to_pickle(f'ev_{name}.pkl')
    return res

if __name__ == '__main__':
    d = pd.to_datetime(df.date)
    trn = df.split == 'train'
    folds = {
        'A_seasonal_2025': (trn & (d < '2025-02-17'), trn & (d >= '2025-02-17') & (d <= '2025-03-29')),
        'B_recent_2026': (trn & (d < '2026-01-01'), trn & (d >= '2026-01-01')),
    }
    which = sys.argv[1:] or list(folds)
    allres = []
    for k in which:
        r = run_fold(k, *folds[k]); allres.append(r)
        print(json.dumps(r, indent=1))
        json.dump(r, open(f'val_t1_{k}.json', 'w'), indent=1)
