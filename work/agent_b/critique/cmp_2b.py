import pandas as pd,sys
sys.path.insert(0,'/home/user/Temp/work/agent_b')
from check_2b import check
D='/home/user/Temp/data/'
s=pd.read_csv(D+'Test Data/task2b_peak_day_scenarios.csv'); dt=pd.read_csv(D+'General Data/district_travel.csv').set_index('district')
sa=pd.read_csv(D+'General Data/service_allowance.csv').set_index(['brand','dock_type']).service_allowance_min
hm=lambda x:int(x[:2])*60+int(x[3:])
def timeline(a,T):
    a=a[a.decision=='served'].merge(s,on=['order_ref','outlet_id']); viol=[]
    for vid,g in a.groupby('vehicle_id'):
        clock={'F':210,'O':540}
        for t in ['1','2']:
            gg=g[g.trip_id==t]
            if gg.empty: continue
            fam='F' if gg.brand.iloc[0]=='Fresh' else 'O'; d=gg.district.iloc[0]; now=clock[fam]+dt.loc[d,'depot_to_district_freeflow_min']
            for i,r in enumerate(gg.sort_values('window_close_time').itertuples()):
                if i: now+=dt.loc[d,'inter_stop_freeflow_min']
                now=max(now,hm(r.window_open_time))
                if now>hm(r.window_close_time): viol.append(f'{r.order_ref}+{now-hm(r.window_close_time)}m')
                now+=sa[(r.brand,r.dock_type)]
            clock[fam]=clock[fam]+T[(T.vehicle_id==vid)&(T.trip_id==t)].minutes.iloc[0] if fam=='F' else now
    return viol
rows=[]
for nm,f in [('A final 77/8','/home/user/Temp/work/agent_a/submission_task2b.csv'),('A maxcount 79/6','/home/user/Temp/work/agent_a/submission_task2b_maxcount79.csv'),
             ('B v1 76/9','critique/my_2b_v1_76.csv'),('B v2 77/8 (new)','submission_task2b.csv')]:
    a=pd.read_csv(f,dtype=str,keep_default_na=False); e,T=check(f,False)
    x=a.merge(s,on=['order_ref','outlet_id']); sv=x[x.decision=='served']; df_=x[x.decision=='deferred']
    ch=sv[sv.temp_requirement=='chilled']
    rows.append(dict(plan=nm,feasible=not e,served=len(sv),chilled_served=len(ch),chilled_m3=round(ch.order_volume_m3.sum(),2),served_m3=round(sv.order_volume_m3.sum(),2),
        at_risk_deferred=int(((df_.deferred_yesterday==1)|(df_.days_since_last_served>=3)).sum()),vanonly_deferred=int((df_.parking_constraint=='van_only').sum()),
        outlets_fully_skipped=len(set(df_.outlet_id)-set(sv.outlet_id)),trips=len(T),window_viol=';'.join(timeline(a,T)) or 'none',deferred=' '.join(df_.order_ref)))
r=pd.DataFrame(rows); pd.set_option('display.width',300); pd.set_option('display.max_colwidth',120); print(r.to_string(index=False)); r.to_csv('critique/cmp_2b.csv',index=False)
