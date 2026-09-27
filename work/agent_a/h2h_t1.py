import pandas as pd, numpy as np, os
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score
def L(y, p): p = np.clip(p, 1e-4, 1 - 1e-4); return f'{log_loss(y, p):.4f} / {brier_score_loss(y, p):.4f} / {roc_auc_score(y, p):.4f}'
def S(y, p): return f'{np.abs(p - y).mean():.3f} / {np.sqrt(((p - y) ** 2).mean()):.3f}'
for fold, evf in [('F1 (2026-01-03..02-14)', 'ev_F1_B_2026.pkl'), ('F2 (2025-02-17..03-29)', 'ev_A_seasonal_2025.pkl')]:
    k = fold[:2]
    a = pd.read_pickle(evf); b = pd.read_pickle(f'h2h_B_{k}.pkl')
    m = a.merge(b, on='delivery_id'); assert len(m) == len(a) == len(b), (len(m), len(a), len(b))
    assert np.allclose(m.service_min, m.y_svc) and (m.late == m.y_late).all()
    y, l = m.service_min.values, m.late.values
    A_late = np.clip(0.5 * m.sim_p_late + 0.5 * m.late_ens, .002, .998); B_late = m.B_late.values
    A_svc = m.svc_ens_l2_nosim if 'svc_ens_l2_nosim' in m else None
    print(f'== {fold}  n={len(m)}  late rate={l.mean():.3f}')
    rows = {'A sim raw': m.sim_p_late, 'B sim raw': m.B_psim, 'A ens+sim GBM': m.late_ens, 'B direct GBM': m.B_pdir, 'B hybrid GBM': m.B_phy,
            'A final (.5 sim + .5 ens)': A_late, 'B final (avg sim,dir,hyb)': B_late, 'A+B 50/50': (A_late + B_late) / 2,
            'avg(A sim, B sim)': (m.sim_p_late + m.B_psim) / 2,
            'avg(A sim,B sim,A ens,B hyb)': (m.sim_p_late + m.B_psim + m.late_ens + m.B_phy) / 4}
    for n, p in rows.items(): print(f'  late  {n:32s} {L(l, p)}')
    sv = {'A sim E[svc]': m.sim_svc_mean, 'B sim E[svc]': m.B_svc_sim, 'A ens+sim (svc_ens_l2)': m.svc_ens_l2, 'B final (hyb L1+L2)': m.B_svc,
          'A+B 50/50': (m.svc_ens_l2 + m.B_svc) / 2}
    for n, p in sv.items(): print(f'  svc   {n:32s} {S(y, p)}')
