"""Candidate models M0a..M4 for the Task 1 accuracy/efficiency evaluation.
Imports the read-only package (run with cwd = package folder and this folder on sys.path)."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from src import task1_b
from src.simulator import RouteSimulator, SpeedTable

LR_FEATS = ['slack_close', 'slack_open', 'exp_travel', 'cum_travel_excess', 'cum_allow', 'cum_pwait', 'seq', 'n_stops', 'pdep',
            'disruption_index', 'spd_pl', 'chilled', 'van', 'monsoon', 'is_payday', 'pay12', 'festival_ramp', 'days_deferred',
            'lu', 'lv', 'lw']
BRANDS = ['Fresh', 'Style', 'Tech']


# ---------------------------------------------------------------- M0a / M0b
def fit_m0a(tr):
    return dict(base=float(tr.late.mean()))


def pred_m0a(m, df):
    return df.service_allowance_min.values.astype(float), np.full(len(df), m['base'])


def fit_m0b(tr):
    base = tr.late.mean(); g = tr.groupby('outlet_id')
    return dict(base=base, med=g.svc.median(), gmed=tr.svc.median(), rate=(g.late.sum() + base * 20) / (g.size() + 20))


def pred_m0b(m, df):
    return (df.outlet_id.map(m['med']).fillna(m['gmed']).values.astype(float),
            df.outlet_id.map(m['rate']).fillna(m['base']).values.astype(float))


# ---------------------------------------------------------------- M1 statistical
def _lr_X(df):
    X = df[LR_FEATS].astype(float).copy()
    for b in BRANDS[1:]:
        X['brand_' + b] = (df.brand == b).astype(float).values
    return X


def fit_m1(tr, outlets, general, fests):
    sim = RouteSimulator(outlets, fests, SpeedTable(general['traffic_speed'])).fit(tr)   # only the OLS part is used
    smear = float(np.mean(np.exp(sim.svc_res)))
    X = _lr_X(tr); med = X.median()
    sc = StandardScaler().fit(X.fillna(med))
    lr = LogisticRegression(C=1.0, max_iter=5000).fit(sc.transform(X.fillna(med)), tr.late.values)
    return dict(beta=sim.beta, outlets=list(outlets), fests=list(fests), smear=smear, med=med, sc=sc, lr=lr, sim=sim)


def pred_m1(m, df):
    mu0 = m['sim'].mu0(df)
    X = m['sc'].transform(_lr_X(df).fillna(m['med']))
    return np.exp(mu0) * m['smear'], np.exp(mu0), m['lr'].predict_proba(X)[:, 1]


# ---------------------------------------------------------------- M2 / M4 (pipeline B, reproduced from task1_b.predict)
def fit_b(tr, cats, outlets, general, fests):
    return task1_b.fit(tr, cats, outlets, general, fests)


def run_sim(m, df, n_sim, seed=7):
    return m['sim'].run(df, n_sim, seed=seed)


def pred_m2(s):
    return s.svc_sim_mean.values, s.svc_sim_med.values, s.p_sim.values


def pred_m4(m, df, s):
    """Identical arithmetic to task1_b.predict given the same simulator output s."""
    Zs = task1_b.prep(df, m['cats'], s); Z = task1_b.prep(df, m['cats'])
    svc = 0.5 * (m['svc_l1'].predict(Zs) + m['svc_l2'].predict(Zs))
    late = (s.p_sim.values + m['late_direct'].predict(Z) + m['late_hybrid'].predict(Zs)) / 3
    return svc, np.clip(late, 0.0005, 0.9995)


# ---------------------------------------------------------------- M3 LightGBM without simulator outputs
def fit_m3(tr, cats, late_direct=None):
    Z = task1_b.prep(tr, cats)
    m = dict(cats=cats, svc_l1=task1_b._train(Z, tr.svc.values, 'regression_l1', 600),
             svc_l2=task1_b._train(Z, tr.svc.values, 'regression', 600))
    m['late_direct'] = late_direct if late_direct is not None else task1_b._train(Z, tr.late.values, 'binary', 500)
    return m


def pred_m3(m, df):
    Z = task1_b.prep(df, m['cats'])
    return 0.5 * (m['svc_l1'].predict(Z) + m['svc_l2'].predict(Z)), m['late_direct'].predict(Z)
