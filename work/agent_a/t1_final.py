"""Final Task 1 fit on all training data -> submission_task1.csv
service  = mean(LGBM, XGB, CatBoost) L2 regressors on planned-only features       (best on both folds)
late     = 0.5 * Monte-Carlo sim P(late) (S=1000) + 0.5 * mean(LGBM,XGB,Cat) classifiers with sim features, clipped [0.002,0.998]"""
from t1_models import *
import joblib
trn = df[df.split == 'train'].copy(); tst = df[df.split == 'test'].copy()
o0, o1, e0, e1, resid = stage1(trn, tst)
noise = fit_noise(trn)
st = simulate(trn, o0, o1, resid, noise, S=200, seed=1)
se = simulate(tst, e0, e1, resid, noise, S=200, seed=2)
se_big = simulate(tst, e0, e1, resid, noise, S=1000, seed=3)
tr = pd.concat([trn.reset_index(drop=True), st], axis=1); te_ = pd.concat([tst.reset_index(drop=True), se], axis=1)
R = reg_models(tr, te_, sim=False)
Cc = clf_models(tr, te_, sim=True)
te_['pred_service_min'] = np.round(np.clip(R['ens_l2'], 1, None), 2)
te_['pred_late_prob'] = np.round(np.clip(0.5 * se_big.sim_p_late.values + 0.5 * Cc['ens'], 0.002, 0.998), 4)
tmpl = pd.read_csv(D + 'Submission Templates/submission_task1.csv')[['delivery_id']]
sub = tmpl.merge(te_[['delivery_id', 'pred_service_min', 'pred_late_prob']], on='delivery_id', how='left')
assert len(sub) == len(tmpl) and sub.notna().all().all() and (sub.delivery_id == tmpl.delivery_id).all()
sub.to_csv('submission_task1.csv', index=False)
print(sub.describe()); print('mean pred late', sub.pred_late_prob.mean(), 'train late rate', trn.late.mean())
te_[['delivery_id'] + SIM].to_csv('t1_test_simfeatures.csv', index=False)
