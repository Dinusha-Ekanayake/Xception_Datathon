"""Independent feasibility checker implementing all 7 Task 2B rules."""
import pandas as pd,numpy as np,sys
D='/home/user/Temp/data/'
def check(path,verbose=True):
    s=pd.read_csv(D+'Test Data/task2b_peak_day_scenarios.csv'); f=pd.read_csv(D+'Test Data/task2b_peak_day_fleet.csv')
    v=pd.read_csv(D+'General Data/vehicles.csv').set_index('vehicle_id').rename(columns={'depot':'vdepot'}); dt=pd.read_csv(D+'General Data/district_travel.csv').set_index('district')
    sa=pd.read_csv(D+'General Data/service_allowance.csv').set_index(['brand','dock_type']).service_allowance_min
    tmpl=pd.read_csv(D+'Submission Templates/submission_task2b.csv')
    a=pd.read_csv(path,dtype=str,keep_default_na=False)
    err=[]
    if list(a.columns)!=list(tmpl.columns): err.append('columns differ')
    if len(a)!=len(tmpl) or (a.order_ref.values!=tmpl.order_ref.values).any() or (a.outlet_id.values!=tmpl.outlet_id.values).any() or (a.scenario!='S1').any(): err.append('ids/order differ from template')
    if not a.decision.isin(['served','deferred']).all(): err.append('bad decision values')
    dfr=a[a.decision=='deferred']
    if ((dfr.vehicle_id!='')|(dfr.trip_id!='')).any(): err.append('deferred rows must have blank vehicle/trip')
    x=a[a.decision=='served'].merge(s,on=['order_ref','outlet_id'])
    if not x.trip_id.isin(['1','2']).all(): err.append('trip_id not 1/2')
    avail=set(f[f.status=='available'].vehicle_id)
    bad=set(x.vehicle_id)-avail
    if bad: err.append(f'unavailable/unknown vehicles {bad}')
    x=x[x.vehicle_id.isin(avail)].copy()
    x=x.join(v,on='vehicle_id')
    for (vid,t),grp in x.groupby(['vehicle_id','trip_id']):
        if grp.brand.nunique()>1 or grp.district.nunique()>1: err.append(f'R1 brand/district mix {vid} t{t}')
        if ((grp.temp_requirement=='chilled')&(grp.temp!='reefer')).any(): err.append(f'R2 chilled on non-reefer {vid} t{t}')
        if ((grp.parking_constraint=='van_only')&(grp.type!='van')).any(): err.append(f'R3 van_only on truck {vid} t{t}')
        if (grp.depot!=grp.vdepot).any(): err.append(f'R4 depot {vid}')
        if grp.order_volume_m3.sum()>v.loc[vid,'volume_cap_m3']+1e-9: err.append(f'R6 volume {vid} t{t} {grp.order_volume_m3.sum():.3f}>{v.loc[vid,"volume_cap_m3"]}')
        if grp.order_weight_kg.sum()>v.loc[vid,'weight_cap_kg']+1e-9: err.append(f'R6 weight {vid} t{t} {grp.order_weight_kg.sum():.1f}>{v.loc[vid,"weight_cap_kg"]}')
    if a[a.decision=='served'].order_ref.duplicated().any() or a.order_ref.duplicated().any(): err.append('R5 duplicate order')
    # R7
    trips=[]
    for (vid,t),grp in x.groupby(['vehicle_id','trip_id']):
        d=grp.district.iloc[0]; b=grp.brand.iloc[0]; n=len(grp)
        mins=dt.loc[d,'depot_to_district_freeflow_min']+dt.loc[d,'inter_stop_freeflow_min']*(n-1)+sum(sa[(b,k)] for k in grp.dock_type)
        trips.append(dict(vehicle_id=vid,trip_id=t,brand=b,district=d,n=n,minutes=mins,vol=grp.order_volume_m3.sum(),wt=grp.order_weight_kg.sum(),vcap=v.loc[vid,'volume_cap_m3'],wcap=v.loc[vid,'weight_cap_kg'],temp=v.loc[vid,'temp'],type=v.loc[vid,'type']))
    T=pd.DataFrame(trips)
    for vid,grp in T.groupby('vehicle_id'):
        if len(grp)>2: err.append(f'R7 >2 trips {vid}')
        if grp[grp.brand=='Fresh'].minutes.sum()>270: err.append(f'R7 Fresh budget {vid} {grp[grp.brand=="Fresh"].minutes.sum()}')
        if grp[grp.brand!='Fresh'].minutes.sum()>480: err.append(f'R7 Style/Tech budget {vid}')
    if verbose:
        print('FEASIBLE' if not err else 'INFEASIBLE'); [print(' -',e) for e in err]
    return err,T
if __name__=='__main__':
    e,T=check(sys.argv[1] if len(sys.argv)>1 else 'submission_task2b.csv'); print(T.sort_values(['vehicle_id','trip_id']).round(2).to_string())
