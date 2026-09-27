import pandas as pd,numpy as np
from common import *
import statsmodels.formula.api as smf
m=pd.read_pickle('m_tr3.pkl')
m['la']=np.log(m.service_allowance_min); m['lu']=np.log(m.order_units); m['lw']=np.log(m.order_weight_kg); m['lv']=np.log(m.order_volume_m3)
m['lateF']=m.late.astype(int)
m['lB']=np.log(m.B)
m['svc_hr']=(np.maximum(m.arrival_time_m,m.wo)//60).astype(int)
m['mins_after_close']=np.maximum(0,m.arrival_time_m-m.wc)
for f in ['lB~la','lB~la+lu','lB~la+lv','lB~la+lu+lv+lw','lB~C(brand)*C(dock_type)+lv',
          'lB~C(brand)*C(dock_type)+lv+C(dow)+C(monsoon)+C(district)+C(vehicle_type)+lateF',
          'lB~C(brand)*C(dock_type)+lv+C(dow)+C(monsoon)+C(outlet_id)+C(vehicle_type)+lateF+C(temp_requirement)+np.log(disruption_index)+C(svc_hr)']:
    fit=smf.ols(f,data=m).fit(); print(f,'R2=%.3f sd=%.3f'%(fit.rsquared,np.sqrt(fit.scale)))
print(fit.params[[p for p in fit.params.index if 'outlet' not in p]].round(3).to_string())
m['res']=fit.resid
print('res quantiles',m.res.quantile([.01,.05,.25,.5,.75,.95,.99,.999]).round(3).to_dict())
m['ym']=m.date.str[:7]
print(m.groupby('ym').res.mean().round(3).to_dict())
for k in ['date','vehicle_id','route_id',['date','depot'],['date','district']]:
    gm=m.groupby(k).res.agg(['mean','count']); 
    # variance of group means vs expected under noise
    exp=(m.res.var()/gm['count']).mean()
    print(k,'var of means',round(gm['mean'].var(),4),'expected noise',round(exp,4))
m['res_prev']=m.sort_values(['route_id','seq']).groupby('route_id').res.shift()
print('within route corr',m[['res','res_prev']].corr().iloc[0,1])
# correlation between travel residual and service residual same leg
print('travel-service res corr',m[['res','lres']].corr().iloc[0,1])
# does outlet effect drift over time? split halves
a=m[m.date<'2025-02-01'].groupby('outlet_id').res.mean(); 
fit_o=m.groupby('outlet_id').res.mean()
m.to_pickle('m_tr4.pkl')
