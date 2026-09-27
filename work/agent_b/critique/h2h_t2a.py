import sys,warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'/home/user/Temp/work/agent_b'); import task2a as B
del sys.modules['common']; sys.path.insert(0,'/home/user/Temp/work/agent_a'); import t2a as A
import pandas as pd,numpy as np
wk=A.wk.copy(); wk['start']=wk.start.dt.strftime('%Y-%m-%d')
last=A.W.widx.max(); mirror=wk[(wk.iso_year==2025)&(wk.iso_week==14)].widx.item()
a_orig=sorted(set([mirror]+list(range(last-9,last-60,-5))))
b_orig=[wk[wk.start==o].widx.item() for o in ['2024-09-30','2024-12-02','2025-02-03','2025-03-31','2025-06-02','2025-08-04','2025-10-06','2025-12-01','2026-01-19']]
origins=sorted(set(a_orig+b_orig))
rows=[]
for org in origins:
    act=A.W[(A.W.widx>=org)&(A.W.widx<org+10)][['widx','depot','brand','v','ch']]
    pa=A.forecast(org,'daily_ols'); sh=A.chilled_share(org); pa['pch']=np.where(pa.brand=='Fresh',pa.pred*pa.depot.map(sh),0)
    start=wk.loc[wk.widx==org,'start'].item()
    hist=B.dd[B.dd.date<start]; fut=B.future_frame(start); p=B.m_glm(hist,fut,True)
    pb=p.groupby(['depot','brand','iso_year','iso_week'])[['p_v','p_c']].sum().reset_index().merge(wk[['iso_year','iso_week','widx']])
    m=act.merge(pa[['widx','depot','brand','pred','pch']],how='left').merge(pb[['widx','depot','brand','p_v','p_c']],how='left').fillna(0)
    # B variant: B total with A's constant chilled share
    m['pch_Bsh']=np.where(m.brand=='Fresh',m.p_v*m.depot.map(sh),0)
    for nm,pv,pc in [('A daily_ols (vpo x schedule)','pred','pch'),('B daily GLM','p_v','p_c'),('B total + A share-chilled','p_v','pch_Bsh')]:
        m[nm+'_v']=m[pv]; m[nm+'_c']=m[pc]
    m['blend_v']=(m.pred+m.p_v)/2; m['blend_c']=(m.pch+m.p_c)/2
    fr=m.brand=='Fresh'
    for nm in ['A daily_ols (vpo x schedule)','B daily GLM','B total + A share-chilled','blend']:
        e=(m[nm+'_v']-m.v).abs(); ec=(m[nm+'_c']-m.ch).abs()[fr]
        rows.append(dict(origin=start,A_set=org in a_orig,B_set=org in b_orig,mirror=org==mirror,model=nm,wape_tot=e.sum()/m.v.sum(),wape_chl=ec.sum()/m.ch[fr].sum(),
          wape_tech=e[m.brand=='Tech'].sum()/m.v[m.brand=='Tech'].sum(),wape_fresh=e[fr].sum()/m.v[fr].sum(),bias=(m[nm+'_v']-m.v).sum()/m.v.sum()))
    print(start,'done',flush=True)
r=pd.DataFrame(rows); r.to_csv('h2h_t2a.csv',index=False)
pd.set_option('display.width',250)
for lab,msk in [('ALL origins (%d)'%len(origins),r.origin.notna()),('A origins',r.A_set),('B origins',r.B_set),('mirror 2025-03-31',r.mirror)]:
    print('==',lab); print(r[msk].groupby('model')[['wape_tot','wape_chl','wape_fresh','wape_tech','bias']].mean().round(4).to_string())
print(r.pivot_table(index='origin',columns='model',values='wape_tot').round(3).to_string())
