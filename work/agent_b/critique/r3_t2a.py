import sys,warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'/home/user/Temp/work/agent_b'); import task2a as B
del sys.modules['common']; sys.path.insert(0,'/home/user/Temp/work/agent_a'); import t2a as A
import pandas as pd,numpy as np
wk=A.wk.copy(); wk['start']=wk.start.dt.strftime('%Y-%m-%d')
last=A.W.widx.max(); mirror=wk[(wk.iso_year==2025)&(wk.iso_week==14)].widx.item()
a_orig=sorted(set([mirror]+list(range(last-9,last-60,-5))))
b_orig=[wk[wk.start==o].widx.item() for o in ['2024-09-30','2024-12-02','2025-02-03','2025-03-31','2025-06-02','2025-08-04','2025-10-06','2025-12-01','2026-01-19']]
origins=sorted(set(a_orig+b_orig)); cw=A.cw.set_index('widx')
R=[]
for org in origins:
    act=A.W[(A.W.widx>=org)&(A.W.widx<org+10)][['widx','depot','brand','v','ch']]
    af=A.forecast(org,'daily_ols_fest').rename(columns={'pred':'af_v'})
    sh=A.chilled_share(org)
    cd=A.chilled_dow(org)
    start=wk.loc[wk.widx==org,'start'].item()
    p=B.m_glm(B.dd[B.dd.date<start],B.future_frame(start),True)
    pb=p.groupby(['depot','brand','iso_year','iso_week'])[['p_v','p_c']].sum().reset_index().merge(wk[['iso_year','iso_week','widx']])
    m=act.merge(af[['widx','depot','brand','af_v']],how='left').merge(pb[['widx','depot','brand','p_v','p_c']],how='left').merge(cd,how='left').fillna(0)
    fr=m.brand=='Fresh'
    m['c_const']=np.where(fr,m.af_v*m.depot.map(sh),0)
    m['c_Bglm']=np.where(fr,np.minimum(m.p_c,m.af_v),0)
    m['c_Bshare']=np.where(fr,m.af_v*(m.p_c/m.p_v.replace(0,np.nan)).fillna(0),0)   # B's weekday-aware chilled share applied to A-fest total
    m['c_Adow']=np.where(fr,m.pch_dow,0)
    m['c_mix']=np.where(fr,np.minimum((m.c_Adow+m.c_Bshare)/2,m.af_v),0)
    m['origin']=start; m['mirror']=org==mirror; m['holwk']=m.widx.map((cw.op<6)|(cw.ramp>0)).astype(bool)
    R.append(m); print(start,flush=True)
r=pd.concat(R); r.to_csv('r3_t2a.csv',index=False)
W=lambda g,p,a:(g[p]-g[a]).abs().sum()/g[a].sum()
def tab(g):
    f=g[g.brand=='Fresh']
    return pd.Series({'tot_Afest':W(g,'af_v','v'),'tot_B':W(g,'p_v','v'),'tot_blend':W(g.assign(q=(g.af_v+g.p_v)/2),'q','v'),
        'chl_const':W(f,'c_const','ch'),'chl_Bglm':W(f,'c_Bglm','ch'),'chl_Bshare':W(f,'c_Bshare','ch'),'chl_Adow':W(f,'c_Adow','ch'),'chl_mix':W(f,'c_mix','ch')})
pd.set_option('display.width',250)
out=pd.DataFrame({'all 17':tab(r),'festival/holiday wks':tab(r[r.holwk]),'normal wks':tab(r[~r.holwk]),'mirror 2025-03-31':tab(r[r.mirror]),
                  'A origins':tab(r[r.origin.isin(wk[wk.widx.isin(a_orig)].start)]),'B origins':tab(r[r.origin.isin(wk[wk.widx.isin(b_orig)].start)])}).T
print(out.round(4).to_string()); out.round(4).to_csv('r3_t2a_summary.csv')
print(r.groupby('origin').apply(tab)[['tot_Afest','tot_B','chl_Bglm','chl_Bshare','chl_mix']].round(3).to_string())
