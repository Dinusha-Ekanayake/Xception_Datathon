import pandas as pd,numpy as np
from common import *
import statsmodels.formula.api as smf
m=pd.read_pickle('m_tr4.pkl'); g=load(); cal=g['calendar']
m=m.merge(cal[['date','is_payday','festival_ramp','is_holiday','is_weekend']],on='date',how='left')
base='lB~C(brand)*C(dock_type)+lv+C(dow)+C(monsoon)+C(outlet_id)+C(vehicle_type)+lateF+C(temp_requirement)'
for extra in ['','+C(vehicle_id)','+C(vehicle_id)+is_payday+festival_ramp+is_holiday','+C(vehicle_id)+is_payday+festival_ramp+is_holiday+np.log(disruption_index)+C(seq)']:
    fit=smf.ols(base+extra,data=m).fit(); print(extra,'R2=%.3f sd=%.3f'%(fit.rsquared,np.sqrt(fit.scale)))
print(fit.params[[p for p in fit.params.index if 'outlet' not in p and 'vehicle_id' not in p]].round(3).to_string())
m['res']=fit.resid
gm=m.groupby('date').res.mean(); print('date var after',gm.var())
vp=fit.params[[p for p in fit.params.index if 'vehicle_id' in p]]; print('vehicle effects',vp.describe().round(3).to_dict())
m.to_pickle('m_tr5.pkl')
# date residual autocorrelation across days (is it a smooth process?)
gm.index=pd.to_datetime(gm.index); gm=gm.sort_index(); print('lag1 date autocorr',gm.autocorr(1),'lag7',gm.autocorr(7))
