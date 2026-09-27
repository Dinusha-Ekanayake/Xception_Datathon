import pandas as pd,numpy as np
from task1 import *
from sklearn.metrics import log_loss
T=X[X.part=='train']; TE=X[X.part=='test']
def predict(tr,va,N=1000):
    sim=Sim().fit(tr); sva=sim.run(va,N,seed=7); str_=sim.run(tr,150,seed=1)
    h1,_=gbm(tr,va,tr.svc.values,'regression_l1',SIMF,str_,sva)
    h2,_=gbm(tr,va,tr.svc.values,'regression',SIMF,str_,sva)
    pdir,_=gbm(tr,va,tr.late.values,'binary',rounds=500)
    phy,_=gbm(tr,va,tr.late.values,'binary',SIMF,str_,sva,rounds=500)
    svc=0.5*(h1+h2); late=(sva.p_sim.values+pdir+phy)/3
    return pd.DataFrame({'svc':svc,'late':np.clip(late,0.0005,0.9995),'p_sim':sva.p_sim.values,'svc_sim':sva.svc_sim_mean.values},index=va.index)
if __name__=='__main__':
    # fold check of the final blend
    for a,b in [('2026-01-03','2026-02-14'),('2025-02-17','2025-03-29')]:
        tr=T[T.date<a]; va=T[(T.date>=a)&(T.date<=b)]; p=predict(tr,va,300)
        print(a,'final blend svc MAE %.4f RMSE %.4f | late LL %.4f'%(np.abs(p.svc-va.svc).mean(),np.sqrt(((p.svc-va.svc)**2).mean()),log_loss(va.late,p.late)))
    p=predict(T,TE)
    out=TE[['delivery_id']].join(p)
    tmpl=pd.read_csv('/home/user/Temp/data/Submission Templates/submission_task1.csv')
    sub=tmpl[['delivery_id']].merge(out,on='delivery_id',how='left')
    assert sub.svc.notna().all() and len(sub)==len(tmpl) and (sub.delivery_id.values==tmpl.delivery_id.values).all()
    sub=sub.rename(columns={'svc':'pred_service_min','late':'pred_late_prob'})
    sub['pred_service_min']=sub.pred_service_min.round(2); sub['pred_late_prob']=sub.pred_late_prob.round(4)
    sub[['delivery_id','pred_service_min','pred_late_prob']].to_csv('submission_task1.csv',index=False)
    print(sub.describe()); print('mean late pred test',sub.pred_late_prob.mean(),'train late rate recent',T[T.date>='2025-02-16'].late.mean())
    print('corr sim vs final late',np.corrcoef(sub.p_sim,sub.pred_late_prob)[0,1])
