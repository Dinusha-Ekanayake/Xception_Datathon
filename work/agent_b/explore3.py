import pandas as pd,numpy as np
from common import *
l=pd.read_pickle('legs_tr2.pkl'); g=load(); d=g['dtr']
m=l.merge(d[['route_id','seq_in_route','delivery_id','order_date','dispatch_status','temp_requirement','order_units','order_weight_kg','order_volume_m3']],left_on=['route_id','seq'],right_on=['route_id','seq_in_route'])
m['lB']=np.log(m.B); m['ratio']=m.B/m.service_allowance_min
m['svc_start']=np.maximum(m.arrival_time_m,m.wo)
print(m[['B','order_units','order_weight_kg','order_volume_m3']].corr().B)
for b in ['Fresh','Style','Tech']:
    s=m[m.brand==b]
    print(b, s[['ratio','order_units','order_weight_kg','order_volume_m3','seq','distance_km']].corr(method='spearman').ratio.round(3).to_dict())
for c in ['vehicle_type','vehicle_temp','temp_requirement','dispatch_status','dow','monsoon','late','depot','district']:
    print(m.groupby(c).ratio.agg(['mean','median','count']).round(3))
m['yr']=m.date.str[:7]
print(m.groupby('yr').ratio.agg(['mean','median']).round(3).T)
m['svc_hr']=(m.svc_start//60).astype(int)
print(m.groupby(['brand','svc_hr']).ratio.agg(['median','count']).round(3).unstack(0))
m.to_pickle('m_tr.pkl')
