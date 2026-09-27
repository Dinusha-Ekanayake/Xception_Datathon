import pickle,os,pandas as pd,numpy as np
from sklearn.metrics import log_loss,brier_score_loss,roc_auc_score
L=lambda f:pickle.load(open(f,'rb')) if os.path.exists(f) else None
B,Bn,A,An=L('h2h_B.pkl'),L('h2h_B_nord.pkl'),L('h2h_A.pkl'),L('h2h_A_nord.pkl')
rows=[]
def met(name,fold,ys,ps,yl,pl):
    pl=np.clip(pl,1e-4,1-1e-4)
    rows.append(dict(fold=fold,model=name,n=len(ys),svc_MAE=np.abs(ps-ys).mean(),svc_RMSE=np.sqrt(((ps-ys)**2).mean()),
                     LL=log_loss(yl,pl),Brier=brier_score_loss(yl,pl),AUC=roc_auc_score(yl,pl)))
for fold in ['FA_seasonal','FB_recent']:
    b=B[fold]
    if A:
        a=A[fold]; m=b.merge(a,on='delivery_id',suffixes=('_b','_a')); assert len(m)==len(b)==len(a),(len(m),len(a),len(b))
        assert np.allclose(m.y_svc_b,m.y_svc_a) and (m.y_late_b==m.y_late_a).all()
        ys,yl=m.y_svc_b.values,m.y_late_b.values
        met('A final',fold,ys,m.svc_a,yl,m.late_a); met('B final',fold,ys,m.svc_b,yl,m.late_b)
        met('A sim only',fold,ys,m.svc_a,yl,m.sim_a); met('B sim only',fold,ys,m.svc_b,yl,m.sim_b)
        met('A GBM(+sim feats) only',fold,ys,m.svc_a,yl,m.gbm)
        met('blend A+B 50/50',fold,ys,(m.svc_a+m.svc_b)/2,yl,(m.late_a+m.late_b)/2)
        met('blend sims only (A sim+B sim)',fold,ys,(m.svc_a+m.svc_b)/2,yl,(m.sim_a+m.sim_b)/2)
    else:
        met('B final',fold,b.y_svc.values,b.svc.values,b.y_late.values,b.late.values)
    if Bn: bn=Bn[fold]; met('B final, NO road_conditions',fold,bn.y_svc.values,bn.svc.values,bn.y_late.values,bn.late.values); met('B sim only, NO road_conditions',fold,bn.y_svc.values,bn.svc.values,bn.y_late.values,bn.sim.values)
    if An: an=An[fold]; met('A final, NO road_conditions',fold,an.y_svc.values,an.svc.values,an.y_late.values,an.late.values)
r=pd.DataFrame(rows); pd.set_option('display.width',200); print(r.round(4).to_string(index=False)); r.round(4).to_csv('h2h_t1_metrics.csv',index=False)
