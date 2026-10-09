"""Shared helpers for the robustness study. Imports the package read-only."""
import sys, os, time, pickle
from pathlib import Path
PKG = Path('D:/datathon_xpection/Xception_Datathon/datathon_final_v3')
CODE = Path(__file__).resolve().parent
OUT = CODE.parent / 'out'
CACHE = OUT / 'cache'
CACHE.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PKG)); sys.path.insert(0, str(CODE))
os.chdir(PKG)

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from src import data, features_a, features_b, task1_b, simulator
import task1_alite as A
import simulator_fix as SF

T0 = time.time()


def log(*a):
    print(f'[{time.time() - T0:7.0f}s]', *a, flush=True)


def load(cache=True):
    f = CACHE / 'frames.pkl'
    if cache and f.exists():
        with open(f, 'rb') as fh:
            return pickle.load(fh)
    g = data.load_general(); t = data.load_task1()
    XB = features_b.build([('train', t['dtr'], t['ltr'])], g)
    XBn = features_b.build([('train', t['dtr'], t['ltr'])], g, no_road_conditions=True)
    DA = features_a.build([('train', t['ltr'])], [t['dtr']], g)
    DAn = features_a.build([('train', t['ltr'])], [t['dtr']], g, no_road_conditions=True)
    D = dict(g=g, t=t, XB=XB, XBn=XBn, DA=DA, DAn=DAn, fests=features_b.festivals(g['calendar']))
    with open(f, 'wb') as fh:
        pickle.dump(D, fh)
    return D


# ------------------------------------------------------------------ metrics
def metrics(y_svc, p_svc, y_late, p_late):
    p = np.clip(np.asarray(p_late, float), 1e-4, 1 - 1e-4)
    y_late = np.asarray(y_late, float); y_svc = np.asarray(y_svc, float); p_svc = np.asarray(p_svc, float)
    ok = np.isfinite(p) & np.isfinite(p_svc)
    out = dict(n=len(p), n_nan_pred=int((~ok).sum()))
    if ok.sum() == 0:
        return out
    p, y_late, y_svc, p_svc = p[ok], y_late[ok], y_svc[ok], p_svc[ok]
    out.update(logloss=log_loss(y_late, p, labels=[0, 1]),
               AUC=roc_auc_score(y_late, p) if 0 < y_late.mean() < 1 else np.nan,
               late_rate=y_late.mean(), mean_p=p.mean(),
               svc_MAE=np.abs(p_svc - y_svc).mean(), svc_bias=(p_svc - y_svc).mean())
    return out


# ------------------------------------------------------------------ M0b
def fit_M0b(tr):
    k = 20; base = tr.late.mean()
    om = tr.groupby('outlet_id').svc.median(); bm = tr.groupby('brand').svc.median()
    cnt = tr.groupby('outlet_id').size()
    br = tr.groupby('brand').late.mean()
    ob = tr.groupby('outlet_id').brand.first()
    orate = (tr.groupby('outlet_id').late.sum() + ob.map(br) * k) / (cnt + k)
    return dict(om=om, bm=bm, orate=orate, br=br, base=base)


def pred_M0b(m, df):
    svc = df.outlet_id.map(m['om']).fillna(df.brand.map(m['bm'])).values
    late = df.outlet_id.map(m['orate']).fillna(df.brand.map(m['br'])).fillna(m['base']).values
    return pd.DataFrame({'svc': svc, 'late': late}, index=df.index)


# ------------------------------------------------------------------ pipeline B (M2, M3, M4) with switchable simulator
def fit_B(tr, g, fests, fixed=False, cats=None, n_sim_train=150):
    cats = cats or task1_b.categories(tr)                  # realistic: categories known at training time only
    outlets = sorted(tr.outlet_id.unique())
    st_cls, rs_cls = (SF.SpeedTable, SF.RouteSimulator) if fixed else (simulator.SpeedTable, simulator.RouteSimulator)
    sim = rs_cls(outlets, fests, st_cls(g['traffic_speed'])).fit(tr)
    s_tr = sim.run(tr, n_sim_train, seed=1)
    Zs = task1_b.prep(tr, cats, s_tr); Z = task1_b.prep(tr, cats)
    T = task1_b._train
    m = dict(sim=sim, cats=cats,
             svc_l1=T(Zs, tr.svc.values, 'regression_l1', 600, 4),
             svc_l2=T(Zs, tr.svc.values, 'regression', 600, 4),
             late_direct=T(Z, tr.late.values, 'binary', 500, 4),
             late_hybrid=T(Zs, tr.late.values, 'binary', 500, 4),
             # M3 service: the same two LightGBMs without simulator features
             m3_l1=T(Z, tr.svc.values, 'regression_l1', 600, 4),
             m3_l2=T(Z, tr.svc.values, 'regression', 600, 4))
    return m


def pred_B(m, df, n_sim=1000, seed=7):
    s = m['sim'].run(df, n_sim, seed=seed)
    Zs = task1_b.prep(df, m['cats'], s); Z = task1_b.prep(df, m['cats'])
    svc = 0.5 * (m['svc_l1'].predict(Zs) + m['svc_l2'].predict(Zs))
    ld = m['late_direct'].predict(Z)
    late = (s.p_sim.values + ld + m['late_hybrid'].predict(Zs)) / 3
    return pd.DataFrame({'M4_svc': svc, 'M4_late': np.clip(late, 0.0005, 0.9995),
                         'M2_late': s.p_sim.values, 'M2_svc': s.svc_sim_mean.values,
                         'M3_late': ld, 'M3_svc': 0.5 * (m['m3_l1'].predict(Z) + m['m3_l2'].predict(Z))}, index=df.index)


# ------------------------------------------------------------------ A-lite
def fit_A(dtr, ts, cats=None):
    cats = cats or features_a.categories(dtr)
    dtr = features_a.set_categories(dtr.copy(), cats).sort_values(['route_id', 'seq']).reset_index(drop=True)
    m = A.fit(dtr, ts, log=lambda *a: None)
    m['cats'] = cats
    return m


def pred_A(m, dte, ts):
    dte = features_a.set_categories(dte.copy(), m['cats']).sort_values(['route_id', 'seq']).reset_index(drop=True)
    p = A.predict(m, dte, ts)
    return p.rename(columns={'svc': 'Alite_svc', 'late': 'Alite_late', 'p_sim': 'Alite_psim'})


def save(obj, name):
    with open(CACHE / name, 'wb') as fh:
        pickle.dump(obj, fh)


def loadc(name):
    p = CACHE / name
    if p.exists():
        with open(p, 'rb') as fh:
            return pickle.load(fh)
    return None


MODELS = ['M0b', 'M2', 'M3', 'M4', 'Alite']


def score_all(P, rows, extra=None):
    """P: frame indexed by delivery_id with y_svc, y_late and <model>_svc/<model>_late columns."""
    out = []
    for mdl in [c[:-5] for c in P.columns if c.endswith('_late') and c[:-5] in MODELS + ['M4fix', 'M2fix', 'M3fix']]:
        r = dict(model=mdl, **(extra or {}), **metrics(P.y_svc, P[mdl + '_svc'], P.y_late, P[mdl + '_late']))
        out.append(r)
    return out
