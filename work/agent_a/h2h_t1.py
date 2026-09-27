import pandas as pd, numpy as np
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score
def LL(y, p): return log_loss(y, np.clip(p, 1e-4, 1 - 1e-4))
def L(y, p): p = np.clip(p, 1e-4, 1 - 1e-4); return (round(LL(y, p), 4), round(brier_score_loss(y, p), 4), round(roc_auc_score(y, p), 4))
def S(y, p): return (round(np.abs(p - y).mean(), 3), round(np.sqrt(((p - y) ** 2).mean()), 3))
M = {}
# F2 = identical fold for both. F1: A's fold-B model (train < 2026-01-01) scored on B's F1 rows (2026-01-03..02-14).
for k, evf in [('F2', 'ev_A_seasonal_2025.pkl'), ('F1', 'ev_B_recent_2026.pkl')]:
    a = pd.read_pickle(evf); b = pd.read_pickle(f'h2h_B_{k}.pkl')
    m = a.merge(b, on='delivery_id'); assert len(m) == len(b)
    assert np.allclose(m.service_min, m.y_svc) and (m.late == m.y_late).all()
    m['A_late'] = np.clip(0.5 * m.sim_p_late + 0.5 * m.late_ens, .002, .998); m['A_svc'] = m.svc_ens_l2
    M[k] = m
rows = []
for k, m in M.items():
    y, l = m.service_min.values, m.late.values
    for n, p in {'A sim raw': m.sim_p_late, 'B sim raw': m.B_psim, 'A GBM+sim ens': m.late_ens, 'B direct GBM': m.B_pdir, 'B hybrid GBM': m.B_phy,
                 'A final': m.A_late, 'B final': m.B_late, 'A+B 50/50': (m.A_late + m.B_late) / 2}.items():
        rows.append(dict(fold=k, target='late', model=n, **dict(zip(['LL', 'Brier', 'AUC'], L(l, p)))))
    for n, p in {'A sim E[svc]': m.sim_svc_mean, 'B sim E[svc]': m.B_svc_sim, 'A final (3-GBM L2 ens)': m.A_svc, 'B final (hyb L1+L2)': m.B_svc,
                 'A+B 50/50': (m.A_svc + m.B_svc) / 2}.items():
        rows.append(dict(fold=k, target='svc', model=n, **dict(zip(['MAE', 'RMSE'], S(y, p)))))
R = pd.DataFrame(rows); pd.set_option('display.width', 200); print(R.to_string())
# cross-fold weight selection: w on A_late, choose on one fold, apply on the other
ws = np.round(np.arange(0, 1.01, 0.1), 1)
for fit, chk in [('F2', 'F1'), ('F1', 'F2')]:
    wl = min(ws, key=lambda w: LL(M[fit].late, w * M[fit].A_late + (1 - w) * M[fit].B_late))
    ws_ = min(ws, key=lambda w: np.abs(w * M[fit].A_svc + (1 - w) * M[fit].B_svc - M[fit].service_min).mean())
    m = M[chk]
    print(f'weights chosen on {fit}: late w_A={wl}, svc w_A={ws_} -> on {chk}: LL {LL(m.late, wl*m.A_late+(1-wl)*m.B_late):.4f} (A {LL(m.late, m.A_late):.4f}, B {LL(m.late, m.B_late):.4f}); '
          f'svc MAE {np.abs(ws_*m.A_svc+(1-ws_)*m.B_svc-m.service_min).mean():.3f} (A {np.abs(m.A_svc-m.service_min).mean():.3f}, B {np.abs(m.B_svc-m.service_min).mean():.3f})')
R.to_csv('h2h_t1_table.csv', index=False)
