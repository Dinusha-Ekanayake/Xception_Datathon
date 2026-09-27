import pandas as pd,numpy as np
from common import *
import statsmodels.formula.api as smf
m=pd.read_pickle('m_tr3.pkl'); g=load(); ts=g['traffic_speed']
T={(r.district,r.hour,r.monsoon):r.speed_index for r in ts.itertuples()}
def spd(dist,mon,t):
    h=np.floor(t/60).astype(int)%24
    return np.array([T[(a,b,c)] for a,b,c in zip(dist,h,mon)])
base=m.distance_km/m.free_flow_kmh*60*100/m.disruption_index
for name,t in [('dep',m.actual_depart_time_m),('pdep',m.planned_depart_time_m),('mid_pl',m.actual_depart_time_m+m.planned_travel_duration_min/2)]:
    s=spd(m.district,m.monsoon,t); r=np.log(m.actual_travel_duration_min/(base*100/s))
    print(name,'resid std',r[m.distance_km>2].std())
# interpolated
h=m.actual_depart_time_m/60; h0=np.floor(h).astype(int); f=h-h0
s0=spd(m.district,m.monsoon,h0*60); s1=spd(m.district,m.monsoon,(h0+1)*60)
si=s0+(s1-s0)*f; r=np.log(m.actual_travel_duration_min/(base*100/si)); print('interp resid std',r[m.distance_km>2].std())
m['lres']=np.log(m.actual_travel_duration_min/(base*100/m.spd_act))
print(m[m.distance_km>2].groupby('dow').lres.mean().round(3).to_dict())
print(m[m.distance_km>2].groupby('seq').lres.agg(['mean','std']).round(3).head(12).T)
print('resid quantiles',m.lres[m.distance_km>2].quantile([.01,.05,.25,.5,.75,.95,.99]).round(3).to_dict())
# residual autocorrelation within route
m=m.sort_values(['route_id','seq']); m['lres_prev']=m.groupby('route_id').lres.shift()
print('within-route resid corr',m[['lres','lres_prev']].corr().iloc[0,1])
# per-vehicle/per-day effects?
dd=m.groupby(['date','district']).lres.transform('mean'); print('date-district mean std',m.groupby(['date','district']).lres.mean().std())
m.to_pickle('m_tr3.pkl')
