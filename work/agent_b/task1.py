import pandas as pd,numpy as np,sys,warnings; warnings.filterwarnings('ignore')
import lightgbm as lgb
from sklearn.metrics import log_loss,roc_auc_score,brier_score_loss
X=pd.read_pickle('X.pkl')
X['cum_units']=X.groupby('route_id').order_units.cumsum()-X.order_units
X['cum_allow_ratio']=X.cum_allow/X.slack_close.clip(lower=1)
X['trend']=(pd.to_datetime(X.date)-pd.Timestamp('2024-01-01')).dt.days/365.0
_cal=pd.read_csv('/home/user/Temp/data/General Data/calendar.csv')
_cal['fest_next']=_cal.festival.bfill()
X=X.merge(_cal[['date','fest_next']],on='date',how='left')
FESTS=sorted(_cal.festival.dropna().unique())
for f_ in FESTS: X['fr_'+f_]=X.festival_ramp*(X.fest_next==f_)
DOW=[0,1,2,3,4,5]
def design(df,outlets,late=None):
    cols=[]; M=[]
    for o in outlets: M.append((df.outlet_id==o).values.astype(float))
    for dw in DOW[1:]: M.append((df.dow==dw).values.astype(float))
    for c in ['lu','lv','lw','monsoon','is_payday','is_holiday','chilled','van','trend']+['fr_'+f for f in FESTS]: M.append(df[c].values.astype(float))
    M.append(np.zeros(len(df)) if late is None else np.asarray(late,float))
    return np.column_stack(M)
class Sim:
    def fit(s,tr):
        s.outlets=sorted(X.outlet_id.unique())
        A=design(tr,s.outlets,tr.late.values); y=np.log(tr.svc.values)
        s.beta=np.linalg.lstsq(A,y,rcond=None)[0]; s.bL=s.beta[-1]
        res=y-A@s.beta
        tr=tr.assign(res=res)
        rm=tr.groupby('route_id').res.agg(['mean','count'])
        s.var_r=max(0,rm['mean'].var()-(res.var()/rm['count']).mean())
        s.svc_res=res; s.sd_res=res.std()
        # travel
        base=tr.planned_travel_duration_min*100/tr.disruption_index
        spd=s.spd(tr.district.values,tr.monsoon.values,tr.actual_depart_time_m.values)
        lr=np.log(tr.actual_travel_duration_min.clip(lower=0.5)/(base*100/spd))
        s.dow_tr=pd.Series(lr).groupby(tr.dow.values).mean().to_dict()
        s.tr_res=(lr-tr.dow.map(s.dow_tr)).values
        s.tr_res_d={DI[d]:s.tr_res[(tr.district==d).values] for d in tr.district.unique()}
        f=tr[tr.seq==0]; s.dd=(f.actual_depart_time_m-f.pdep).values
        return s
    def spd(s,dist,mon,t):
        h=(np.floor(np.asarray(t)/60).astype(int))%24
        return SPD[(DI[d] for d in dist) if False else np.vectorize(DI.get)(dist),h,np.asarray(mon)]
    def mu0(s,df): return design(df,s.outlets,None)@s.beta
    def run(s,df,N=300,seed=0):
        rng=np.random.default_rng(seed)
        df=df.sort_values(['route_id','seq']); idx=df.index.values
        mu0=s.mu0(df); n=len(df)
        rid=df.route_id.values; seq=df.seq.values
        routes,rinv=np.unique(rid,return_inverse=True)
        R=len(routes)
        dep=np.zeros((R,N)); 
        reff=rng.normal(0,np.sqrt(s.var_r),(R,N))
        scale=np.sqrt(max(1e-6,1-s.var_r/s.sd_res**2))
        arr_out=np.zeros((n,N)); svc_out=np.zeros((n,N))
        dist=np.vectorize(DI.get)(df.district.values); mon=df.monsoon.values
        base=(df.planned_travel_duration_min*100/df.disruption_index*np.exp(df.dow.map(s.dow_tr))).values
        pdep=df.pdep.values; wo=df.wo.values; wc=df.wc.values
        for k in range(seq.max()+1):
            ii=np.where(seq==k)[0]; rr=rinv[ii]
            if k==0: dep[rr]=pdep[ii][:,None]+rng.choice(s.dd,(len(ii),N))
            d=dep[rr]
            h=(np.floor(d/60).astype(int))%24
            sp=SPD[dist[ii][:,None],h,mon[ii][:,None]]
            eps=np.zeros((len(ii),N))
            for dd_ in np.unique(dist[ii]):
                jj=np.where(dist[ii]==dd_)[0]; eps[jj]=rng.choice(s.tr_res_d[dd_],(len(jj),N))
            tt=base[ii][:,None]*100/sp*np.exp(eps)
            a=np.round(d+tt)
            late=a>wc[ii][:,None]
            ls=mu0[ii][:,None]+s.bL*late+reff[rr]+scale*rng.choice(s.svc_res,(len(ii),N))
            sv=np.maximum(1,np.round(np.exp(ls)))
            dep[rr]=np.maximum(a,wo[ii][:,None])+sv
            arr_out[ii]=a; svc_out[ii]=sv
        out=pd.DataFrame({'p_sim':(arr_out>wc[:,None]).mean(1),'svc_sim_med':np.median(svc_out,1),'svc_sim_mean':svc_out.mean(1),
                          'arr_sim_mean':arr_out.mean(1),'arr_sim_q90':np.quantile(arr_out,.9,axis=1),'mu0':mu0},index=idx)
        out['sim_margin']=df.wc.values-out.arr_sim_mean.values
        return out.loc[df.index]
# speed lookup array
ts=pd.read_csv('/home/user/Temp/data/General Data/traffic_speed.csv')
DI={d:i for i,d in enumerate(sorted(ts.district.unique()))}
SPD=np.zeros((len(DI),24,2))
for r in ts.itertuples(): SPD[DI[r.district],r.hour,r.monsoon]=r.speed_index

CAT=['brand','dock_type','parking_constraint','district','outlet_id','vehicle_id','vehicle_type','temp_requirement']
NUM=['seq','n_stops','lu','lv','lw','order_units','order_volume_m3','order_weight_kg','service_allowance_min','dow','monsoon','is_payday','festival_ramp','is_holiday',
     'disruption_index','spd_pl','exp_travel','planned_travel_duration_min','distance_km','parr','pdep','wo','wc','slack_close','slack_open','cum_allow','cum_travel_excess',
     'cum_pwait','start_pdep','days_deferred','cum_units','chilled','van']
SIMF=['p_sim','svc_sim_med','arr_sim_mean','arr_sim_q90','sim_margin','mu0']
def prep(df):
    Z=df[CAT+NUM].copy()
    for c in CAT: Z[c]=pd.Categorical(Z[c],categories=sorted(X[c].dropna().unique()))
    return Z
def gbm(tr,va,y,obj,feats_extra=[],trf=None,vaf=None,rounds=600,lr=0.03):
    Ztr=prep(tr); Zva=prep(va)
    for f in feats_extra: Ztr[f]=trf[f].values; Zva[f]=vaf[f].values
    p=dict(objective=obj,learning_rate=lr,num_leaves=31,min_data_in_leaf=50,feature_fraction=0.8,bagging_fraction=0.8,bagging_freq=1,lambda_l2=1.0,verbose=-1,num_threads=2,seed=1,cat_smooth=20)
    mdl=lgb.train(p,lgb.Dataset(Ztr,y),rounds)
    return mdl.predict(Zva),mdl
def evaluate(tr,va,N=300,verbose=True):
    res={}
    sim=Sim().fit(tr)
    sva=sim.run(va,N); str_=sim.run(tr,100,seed=1)
    y=va.svc.values; yl=va.late.values
    def sm(name,p): res['svc:'+name]=(np.abs(p-y).mean(),np.sqrt(((p-y)**2).mean()))
    def lm(name,p): p=np.clip(p,1e-4,1-1e-4); res['late:'+name]=(log_loss(yl,p),brier_score_loss(yl,p),roc_auc_score(yl,p))
    sm('allowance',va.service_allowance_min.values)
    r=(tr.svc/tr.service_allowance_min).groupby([tr.brand,tr.dock_type]).median()
    sm('allow_x_brand_dock_med',va.service_allowance_min.values*r.reindex(pd.MultiIndex.from_arrays([va.brand,va.dock_type])).values)
    om=tr.groupby('outlet_id').svc.median(); sm('outlet_median',va.outlet_id.map(om).values)
    sm('sim_OLS_median',sva.svc_sim_med.values); sm('sim_OLS_mean',sva.svc_sim_mean.values)
    p,_=gbm(tr,va,np.log(tr.svc.values),'regression'); sm('gbm_log_l2(exp)',np.exp(p))
    p,_=gbm(tr,va,tr.svc.values,'regression_l1'); sm('gbm_raw_l1',p)
    p,_=gbm(tr,va,tr.svc.values,'regression'); sm('gbm_raw_l2',p)
    ph,_=gbm(tr,va,tr.svc.values,'regression_l1',SIMF,str_,sva); sm('hybrid_gbm_l1+sim',ph)
    ph2,_=gbm(tr,va,tr.svc.values,'regression',SIMF,str_,sva); sm('hybrid_gbm_l2+sim',ph2)
    # late
    lm('base_rate',np.full(len(va),tr.late.mean()))
    orate=(tr.groupby('outlet_id').late.sum()+tr.late.mean()*20)/(tr.groupby('outlet_id').size()+20); lm('outlet_rate',va.outlet_id.map(orate).fillna(tr.late.mean()).values)
    lm('sim_MC',sva.p_sim.values)
    pd_,_=gbm(tr,va,tr.late.values,'binary',rounds=500); lm('gbm_direct',pd_)
    phl,_=gbm(tr,va,tr.late.values,'binary',SIMF,str_,sva,rounds=500); lm('hybrid_gbm+sim',phl)
    lm('avg(sim,direct)',(sva.p_sim.values+pd_)/2)
    lm('avg(sim,direct,hybrid)',(sva.p_sim.values+pd_+phl)/3)
    # calibration of sim: platt on train-sim
    from sklearn.linear_model import LogisticRegression
    lg=lambda p:np.log(np.clip(p,1e-3,1-1e-3)/(1-np.clip(p,1e-3,1-1e-3)))
    cl=LogisticRegression().fit(lg(str_.p_sim.values)[:,None],tr.late.values); lm('sim_MC_platt',cl.predict_proba(lg(sva.p_sim.values)[:,None])[:,1])
    if verbose:
        for k,v in res.items(): print('%-28s'%k,' '.join('%.4f'%t for t in v))
    return res,sim,sva,str_
if __name__=='__main__':
    T=X[X.part=='train']
    folds={'F1_recent(2026-01-03..02-14)':('2026-01-03','2026-02-14'),'F2_seasonal(2025-02-17..03-29)':('2025-02-17','2025-03-29')}
    allres={}
    for name,(a,b) in folds.items():
        tr=T[T.date<a]; va=T[(T.date>=a)&(T.date<=b)]
        print('==',name,len(tr),len(va),'late rate va',va.late.mean())
        allres[name]=evaluate(tr,va)[0]
    pd.DataFrame(allres).to_pickle('t1_val.pkl')
