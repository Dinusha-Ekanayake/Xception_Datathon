"""Re-run Agent B's Task 1 pipeline (their code, imported read-only) on both folds and save per-row predictions."""
import os, sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
HERE = os.getcwd(); B = '/home/user/Temp/work/agent_b'
os.chdir(B); sys.path.insert(0, B); sys.modules.pop('common', None)
import task1 as TB
os.chdir(HERE)
T = TB.X[TB.X.part == 'train']
for name, (a, b) in {'F1': ('2026-01-03', '2026-02-14'), 'F2': ('2025-02-17', '2025-03-29')}.items():
    tr = T[T.date < a]; va = T[(T.date >= a) & (T.date <= b)]
    sim = TB.Sim().fit(tr); sva = sim.run(va, 300); str_ = sim.run(tr, 100, seed=1)
    h1, _ = TB.gbm(tr, va, tr.svc.values, 'regression_l1', TB.SIMF, str_, sva)
    h2, _ = TB.gbm(tr, va, tr.svc.values, 'regression', TB.SIMF, str_, sva)
    pdir, _ = TB.gbm(tr, va, tr.late.values, 'binary', rounds=500)
    phy, _ = TB.gbm(tr, va, tr.late.values, 'binary', TB.SIMF, str_, sva, rounds=500)
    out = pd.DataFrame({'delivery_id': va.delivery_id.values, 'B_svc': 0.5 * (h1 + h2), 'B_psim': sva.p_sim.values, 'B_pdir': pdir, 'B_phy': phy,
                        'B_late': (sva.p_sim.values + pdir + phy) / 3, 'B_svc_sim': sva.svc_sim_mean.values, 'y_svc': va.svc.values, 'y_late': va.late.values})
    out.to_pickle(f'h2h_B_{name}.pkl'); print(name, 'done', len(out), flush=True)
