import pandas as pd,numpy as np
from common import *
m=pd.read_pickle('m_tr.pkl'); g=load()
ts=g['traffic_speed']; rc=g['road_conditions']; dt=g['district_travel']
print('rc dup', rc.duplicated(['district','date']).sum(), 'n', len(rc), rc.disruption_index.describe().to_dict())
full=pd.MultiIndex.from_product([rc.district.unique(),pd.date_range('2024-01-01','2026-06-28').strftime('%Y-%m-%d')])
print('rc missing', len(full.difference(pd.MultiIndex.from_frame(rc[['district','date']]))))
m['dep_hr']=(m.actual_depart_time_m//60).astype(int)
m['pdep_hr']=(m.planned_depart_time_m//60).astype(int)
m=m.merge(ts.rename(columns={'hour':'dep_hr','speed_index':'spd_act'}),on=['district','dep_hr','monsoon'],how='left')
m=m.merge(ts.rename(columns={'hour':'pdep_hr','speed_index':'spd_pl'}),on=['district','pdep_hr','monsoon'],how='left')
m=m.merge(rc,on=['district','date'],how='left')
m=m.merge(dt[['district','free_flow_kmh']],on='district')
print('planned travel vs dist/ff:', np.corrcoef(m.planned_travel_duration_min, m.distance_km/m.free_flow_kmh*60)[0,1], (m.planned_travel_duration_min - np.round(m.distance_km/m.free_flow_kmh*60)).describe().to_dict())
m['tr']=m.actual_travel_duration_min/m.planned_travel_duration_min
m['exp1']=m.planned_travel_duration_min*100/m.spd_act*100/m.disruption_index
m['exp_ff']=m.distance_km/m.free_flow_kmh*60*100/m.spd_act*100/m.disruption_index
for c in ['exp1','exp_ff']:
    r=m.actual_travel_duration_min/m[c]
    print(c,'ratio', r.describe().round(3).to_dict(),'logstd',np.log(r).std())
    print('MAE',(m.actual_travel_duration_min-m[c]).abs().mean())
# alternative: use planned hour speed
m['exp2']=m.distance_km/m.free_flow_kmh*60*100/m.spd_pl*100/m.disruption_index
r=m.actual_travel_duration_min/m.exp2; print('planned hr speed logstd',np.log(r).std(),'MAE',(m.actual_travel_duration_min-m.exp2).abs().mean())
m['exp3']=m.distance_km/m.free_flow_kmh*60*100/m.spd_act
r=m.actual_travel_duration_min/m.exp3; print('no rc logstd',np.log(r).std())
# regress log ratio on log speed, log rc
import statsmodels.formula.api as smf
m['lt']=np.log(m.actual_travel_duration_min/(m.distance_km/m.free_flow_kmh*60))
m['ls']=np.log(m.spd_act/100); m['lr']=np.log(m.disruption_index/100)
fit=smf.ols('lt~ls+lr+C(monsoon)+C(vehicle_type)+C(brand)+C(dow)',data=m[m.distance_km>2]).fit(); print(fit.params.round(3), fit.rsquared, np.sqrt(fit.scale))
m.to_pickle('m_tr3.pkl')
