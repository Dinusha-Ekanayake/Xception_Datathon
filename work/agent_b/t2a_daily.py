import pandas as pd,numpy as np
from common import *
import statsmodels.formula.api as smf
g=load(); cal=g['calendar'].copy()
cal['fest_next']=cal.festival.bfill()
cal['prev_hol']=cal.is_holiday.shift(1).fillna(0); cal['next_hol']=cal.is_holiday.shift(-1).fillna(0)
cal['after_closed']=(cal.is_operating.shift(1)==0).astype(int)  # day after a non-operating day
d=pd.concat([g['dtr'],g['dte']])
d['chv']=np.where(d.temp_requirement=='chilled',d.order_volume_m3,0)
dd=d.groupby(['order_date','depot','brand']).agg(v=('order_volume_m3','sum'),c=('chv','sum'),n=('delivery_id','size')).reset_index()
full=pd.MultiIndex.from_product([cal[(cal.is_operating==1)&(cal.date<='2026-03-28')].date,dd.depot.unique(),dd.brand.unique()],names=['order_date','depot','brand']).to_frame(index=False)
dd=full.merge(dd,how='left').fillna({'v':0,'c':0,'n':0}).merge(cal,left_on='order_date',right_on='date')
dd['t']=(pd.to_datetime(dd.date)-pd.Timestamp('2024-01-01')).dt.days/365
print('zero days by brand',dd.groupby('brand').apply(lambda s:(s.v==0).mean()).round(3).to_dict())
dd.to_pickle('daily.pkl')
for b in ['Fresh','Style','Tech']:
    s=dd[dd.brand==b]
    fit=smf.glm('v~C(depot)+C(dow)+festival_ramp:C(fest_next)+is_payday+monsoon+t+after_closed+next_hol',data=s,family=__import__('statsmodels.api').api.families.Poisson()).fit(scale='X2')
    print(b); print(fit.params.round(3).to_string())
