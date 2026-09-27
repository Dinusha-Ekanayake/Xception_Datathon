import pandas as pd,numpy as np,warnings; warnings.filterwarnings('ignore')
import statsmodels.api as sm, statsmodels.formula.api as smf
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import lightgbm as lgb
from common import *
g=load(); cal=g['calendar'].copy()
cal['fest_next']=cal.festival.bfill().fillna('none')
cal['after_closed']=(cal.is_operating.shift(1)==0).astype(int)
cal['t']=(pd.to_datetime(cal.date)-pd.Timestamp('2024-01-01')).dt.days/365
FESTS=sorted(cal.festival.dropna().unique())
for f in FESTS: cal['fr_'+f]=cal.festival_ramp*(cal.fest_next==f)
dd=pd.read_pickle('/home/user/Temp/work/agent_b/daily.pkl')[['order_date','depot','brand','v','c','n']].merge(cal,left_on='order_date',right_on='date')
KEYS=[(dp,b) for dp in ['Kandy','Peliyagoda'] for b in ['Fresh','Style','Tech']]
def future_frame(start,weeks=10):
    c=cal[(cal.date>=start)&(cal.is_operating==1)]
    wk=c.drop_duplicates(['iso_year','iso_week']).head(weeks)[['iso_year','iso_week']]
    c=c.merge(wk)
    return pd.concat([c.assign(depot=dp,brand=b) for dp,b in KEYS],ignore_index=True)
def weekly(df,col):
    return df.groupby(['depot','brand','iso_year','iso_week'])[col].sum()
FORM='y~C(depot)*C(dow)+'+'+'.join('fr_'+f for f in FESTS)+'+is_payday+monsoon+after_closed'
def m_glm(hist,fut,trend=True,halflife=None):
    out=fut.copy(); out['p_v']=0.0; out['p_c']=0.0
    for b in ['Fresh','Style','Tech']:
        h=hist[hist.brand==b]; f=out.brand==b
        for col,pc in [('v','p_v'),('c','p_c')]:
            if col=='c' and b!='Fresh': continue
            form=FORM.replace('y~',col+'~')+('+t' if trend else '')
            w=None
            if halflife: w=0.5**((h.t.max()-h.t)*365/halflife)
            fit=smf.glm(form,data=h,family=sm.families.Tweedie(var_power=1.5,link=sm.families.links.Log()),freq_weights=w).fit()
            out.loc[f,pc]=fit.predict(out[f]).values
    return out
def m_recent(hist,fut,weeks=8):
    out=fut.copy(); last=hist.date.max()
    h=hist[pd.to_datetime(hist.date)>pd.to_datetime(last)-pd.Timedelta(weeks=weeks)]
    # per depot-brand-dow mean over op days
    r=h.groupby(['depot','brand','dow'])[['v','c']].mean()
    j=out.join(r,on=['depot','brand','dow']); out['p_v']=j.v.fillna(0).values; out['p_c']=j.c.fillna(0).values
    return out
def m_snaive(hist,fut):
    # same iso week last year, per depot-brand; scale per op-day
    w=hist.groupby(['depot','brand','iso_year','iso_week']).agg(v=('v','sum'),c=('c','sum'),op=('v','size')).reset_index()
    out=fut.copy()
    fw=out.groupby(['depot','brand','iso_year','iso_week']).size().rename('opf').reset_index()
    fw['ly']=fw.iso_year-1
    j=fw.merge(w,left_on=['depot','brand','ly','iso_week'],right_on=['depot','brand','iso_year','iso_week'],how='left',suffixes=('','_x'))
    j['pv']=j.v; j['pc']=j.c   # raw last-year week (includes its holidays/festival)
    out=out.merge(j[['depot','brand','iso_year','iso_week','pv','pc','opf']],on=['depot','brand','iso_year','iso_week'])
    out['p_v']=out.pv/out.opf; out['p_c']=out.pc/out.opf
    return out
def m_ets(hist,fut):
    out=fut.copy(); out['p_v']=0.0; out['p_c']=0.0
    for dp,b in KEYS:
        h=hist[(hist.depot==dp)&(hist.brand==b)]
        w=h.groupby(['iso_year','iso_week']).agg(v=('v','sum'),c=('c','sum'),op=('v','size'))
        f=(out.depot==dp)&(out.brand==b)
        dshare=h.groupby('dow').v.mean(); dshare=dshare/dshare.mean()
        dsc=h.groupby('dow').c.mean(); dsc=dsc/dsc.mean() if dsc.mean()>0 else dsc*0
        for col,pc,ds in [('v','p_v',dshare),('c','p_c',dsc)]:
            y=(w[col]/w.op).values
            if y.sum()==0: continue
            fit=ExponentialSmoothing(y,trend='add',damped_trend=True).fit()
            lev=fit.forecast(10)
            wk=out[f].groupby(['iso_year','iso_week'],sort=True).ngroup()
            out.loc[f,pc]=lev[wk.values]*out.loc[f,'dow'].map(ds).fillna(1).values
    return out
GF=['dow','is_payday','monsoon','after_closed','festival_ramp']+['fr_'+f for f in FESTS]
def m_gbm(hist,fut):
    out=fut.copy()
    Z=lambda df:pd.get_dummies(df[['depot','brand']]).astype(float).join(df[GF])
    Xh=Z(hist); Xf=Z(out)[Xh.columns]
    # detrend: target relative to trailing-year level growth handled by weighting recent
    for col,pc in [('v','p_v'),('c','p_c')]:
        m=lgb.train(dict(objective='tweedie',learning_rate=0.03,num_leaves=15,min_data_in_leaf=20,verbose=-1,num_threads=2),lgb.Dataset(Xh,hist[col]),400)
        out[pc]=m.predict(Xf)
    out.loc[out.brand!='Fresh','p_c']=0
    return out
MODELS={'seasonal_naive':m_snaive,'recent8w_dow':m_recent,'ets_damped':m_ets,'gbm_calendar':m_gbm,
        'glm_calendar_notrend':lambda h,f:m_glm(h,f,False),'glm_calendar_trend':lambda h,f:m_glm(h,f,True),
        'glm_trend_recency_w':lambda h,f:m_glm(h,f,True,365)}
def backtest(origins):
    rows=[]
    for o in origins:
        hist=dd[dd.date<o]; fut=future_frame(o)
        act=dd[dd.date.isin(fut.date)]
        av=weekly(act,'v'); ac=weekly(act,'c')
        preds={}
        for name,fn in MODELS.items():
            p=fn(hist,fut); pv=weekly(p,'p_v').reindex(av.index).fillna(0); pc=weekly(p,'p_c').reindex(ac.index).fillna(0)
            preds[name]=(pv,pc)
            rows.append(dict(origin=o,model=name,wape_tot=np.abs(pv-av).sum()/av.sum(),wape_chl=np.abs(pc-ac).sum()/ac.sum(),
                mae_tot=np.abs(pv-av).mean(),mae_chl_fresh=np.abs(pc-ac)[ac.index.get_level_values('brand')=='Fresh'].mean(),bias_tot=(pv-av).sum()/av.sum()))
        # ensemble
        for en,mem in [('ens_glm_trend+ets',['glm_calendar_trend','ets_damped']),('ens_glm_trend+notrend',['glm_calendar_trend','glm_calendar_notrend'])]:
            pv=sum(preds[m][0] for m in mem)/len(mem); pc=sum(preds[m][1] for m in mem)/len(mem)
            rows.append(dict(origin=o,model=en,wape_tot=np.abs(pv-av).sum()/av.sum(),wape_chl=np.abs(pc-ac).sum()/ac.sum(),mae_tot=np.abs(pv-av).mean(),mae_chl_fresh=np.abs(pc-ac)[ac.index.get_level_values('brand')=='Fresh'].mean(),bias_tot=(pv-av).sum()/av.sum()))
    return pd.DataFrame(rows)
if __name__=='__main__':
    origins=['2024-09-30','2024-12-02','2025-02-03','2025-03-31','2025-06-02','2025-08-04','2025-10-06','2025-12-01','2026-01-19']
    r=backtest(origins); r.to_pickle('t2a_bt.pkl')
    pd.set_option('display.width',200)
    print(r.groupby('model')[['wape_tot','wape_chl','mae_tot','mae_chl_fresh','bias_tot']].mean().sort_values('wape_tot').round(4))
    print('analog origin 2025-03-31:'); print(r[r.origin=='2025-03-31'].set_index('model')[['wape_tot','wape_chl','bias_tot']].sort_values('wape_tot').round(4))
    print(r.pivot(index='model',columns='origin',values='wape_tot').round(3))
