"""Head-to-head Task 1: Agent A pipeline (imported read-only) vs Agent B pipeline on identical folds; + road_conditions ablation."""
import sys,os,warnings,pickle; warnings.filterwarnings('ignore')
import pandas as pd,numpy as np
A='/home/user/Temp/work/agent_a'; B='/home/user/Temp/work/agent_b'
which=sys.argv[1]  # 'A' or 'B'
nord=len(sys.argv)>2 and sys.argv[2]=='nord'
folds={'FA_seasonal':('2025-02-17','2025-03-29'),'FB_recent':('2026-01-01','2026-02-14')}
out={}
if which=='A':
    sys.path.insert(0,A); os.chdir(A); import t1_models as AM; os.chdir(B+'/critique')
    df=AM.df
    if nord:
        df['disruption_index']=100.0
        df['tmult']=100.0/df.speed_dep; df['exp_extra_travel']=df.planned_travel_duration_min*(df.tmult-1)
        df['cum_exp_extra_travel']=df.groupby('route_id').exp_extra_travel.cumsum(); df['min_disr_route']=100.0
    d=pd.to_datetime(df.date); trn=df.split=='train'
    for name,(a,b) in folds.items():
        tr=df[trn&(d<a)].copy(); ev=df[trn&(d>=a)&(d<=b)].copy()
        tr,ev=AM.add_sim(tr,ev)
        R=AM.reg_models(tr,ev,sim=False); C=AM.clf_models(tr,ev,sim=True)
        out[name]=pd.DataFrame({'delivery_id':ev.delivery_id.values,'svc':R['ens_l2'],'late':0.5*ev.sim_p_late.values+0.5*C['ens'],
            'sim':ev.sim_p_late.values,'gbm':C['ens'],'y_svc':ev.service_min.values,'y_late':ev.late.values})
        print(which,name,'done',flush=True)
else:
    sys.path.insert(0,B); os.chdir(B)
    import task1 as T1
    if nord:
        X=T1.X; X['disruption_index']=100.0
        X['exp_travel']=X.planned_travel_duration_min*100/X.spd_pl
        X['cum_travel_excess']=X.groupby('route_id').exp_travel.cumsum()-X.groupby('route_id').planned_travel_duration_min.cumsum()
    from task1_final import predict
    T=T1.X[T1.X.part=='train']
    for name,(a,b) in folds.items():
        tr=T[T.date<a]; va=T[(T.date>=a)&(T.date<=b)]
        p=predict(tr,va,300)
        out[name]=pd.DataFrame({'delivery_id':va.delivery_id.values,'svc':p.svc.values,'late':p.late.values,'sim':p.p_sim.values,
            'y_svc':va.svc.values,'y_late':va.late.values})
        print(which,name,'done',flush=True)
pickle.dump(out,open(f'{B}/critique/h2h_{which}{"_nord" if nord else ""}.pkl','wb'))
