import pandas as pd,numpy as np,pickle
from sklearn.metrics import log_loss,brier_score_loss,roc_auc_score
LL=lambda y,p:log_loss(y,np.clip(p,1e-4,1-1e-4))
B=pickle.load(open('h2h_B.pkl','rb')); M={}
for k,f,bk in [('FA','ev_A_seasonal_2025.pkl','FA_seasonal'),('FB','ev_B_recent_2026.pkl','FB_recent')]:
    a=pd.read_pickle('/home/user/Temp/work/agent_a/'+f)[['delivery_id','sim_p_late','late_ens','svc_ens_l2','service_min','late']]
    b=B[bk].rename(columns={'svc':'B_svc','late':'B_late','sim':'B_sim'})
    m=a.merge(b,on='delivery_id'); assert len(m)==len(a)==len(b)
    assert np.allclose(m.service_min,m.y_svc) and (m.late==m.y_late).all()
    m['A_late']=np.clip(0.5*m.sim_p_late+0.5*m.late_ens,.002,.998); m['A_svc']=m.svc_ens_l2; M[k]=m
    print(k,'rows',len(m),'labels identical')
rows=[]
def add(k,n,ps,pl):
    m=M[k]; y,l=m.service_min.values,m.late.values; pl=np.clip(pl,1e-4,1-1e-4)
    rows.append(dict(fold=k,model=n,MAE=np.abs(ps-y).mean(),RMSE=np.sqrt(((ps-y)**2).mean()),LL=LL(l,pl),Brier=brier_score_loss(l,pl),AUC=roc_auc_score(l,pl)))
ws=np.round(np.arange(0,1.01,0.1),1)
sel={}
for fit in ['FA','FB']:
    f=M[fit]
    sel[fit]=(min(ws,key=lambda w:LL(f.late,w*f.A_late+(1-w)*f.B_late)),min(ws,key=lambda w:np.abs(w*f.A_svc+(1-w)*f.B_svc-f.service_min).mean()))
    print('weights (w_A late, w_A svc) chosen on',fit,sel[fit])
for k in ['FA','FB']:
    m=M[k]; other='FB' if k=='FA' else 'FA'; wl,wsv=sel[other]
    add(k,'A final',m.A_svc,m.A_late); add(k,'B final',m.B_svc,m.B_late); add(k,'A+B 50/50',(m.A_svc+m.B_svc)/2,(m.A_late+m.B_late)/2)
    add(k,f'A+B cross-fold weights (late wA={wl}, svc wA={wsv})',wsv*m.A_svc+(1-wsv)*m.B_svc,wl*m.A_late+(1-wl)*m.B_late)
    add(k,'fixed 0.4A/0.6B late, 0.3A/0.7B svc',0.3*m.A_svc+0.7*m.B_svc,0.4*m.A_late+0.6*m.B_late)
r=pd.DataFrame(rows); pd.set_option('display.width',200); print(r.round(4).to_string(index=False)); r.round(4).to_csv('blend_verify.csv',index=False)
