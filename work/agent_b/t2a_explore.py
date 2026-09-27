import pandas as pd,numpy as np
from common import *
g=load(); cal=g['calendar']
d=pd.concat([g['dtr'].assign(src='train'),g['dte'].assign(src='test')])
print('dup ids',d.delivery_id.duplicated().sum())
d=d.merge(cal[['date','iso_year','iso_week']],left_on='order_date',right_on='date')
d['chv']=np.where(d.temp_requirement=='chilled',d.order_volume_m3,0)
print('chilled by brand',d.groupby('brand').chv.sum().to_dict())
print('not_run/deferred rate by src',d.groupby('src').dispatch_status.value_counts(normalize=True).round(4).to_dict())
w=d.groupby(['depot','brand','iso_year','iso_week']).agg(tot=('order_volume_m3','sum'),chl=('chv','sum'),n=('delivery_id','size')).reset_index()
cw=cal.groupby(['iso_year','iso_week']).agg(op=('is_operating','sum'),fr=('festival_ramp','sum'),frmax=('festival_ramp','max'),pay=('is_payday','sum'),hol=('is_holiday','sum'),mon=('monsoon','mean'),start=('date','min')).reset_index()
w=w.merge(cw,on=['iso_year','iso_week'])
w.to_pickle('weekly.pkl')
t=pd.read_csv(D+'Test Data/task2a_test_inputs.csv').merge(cw,on=['iso_year','iso_week']); print(t.drop_duplicates(['iso_year','iso_week'])[['iso_year','iso_week','start','op','fr','frmax','pay','hol','mon']].to_string())
p=w.pivot_table(index='start',columns=['depot','brand'],values='tot')
print(p.round(1).tail(12).to_string()); print(p.round(1).head(4).to_string())
# yearly growth
w['yr']=w.start.str[:4]
print(w.groupby(['depot','brand','yr']).apply(lambda s:(s.tot/s.op).mean()).unstack().round(2))
# chilled share
print(w[w.brand=='Fresh'].assign(sh=lambda s:s.chl/s.tot).groupby(['depot','yr']).sh.mean().unstack().round(3))
# daily per-op-day by dow
dd=d.groupby(['order_date','depot','brand']).order_volume_m3.sum().reset_index().merge(cal,left_on='order_date',right_on='date')
print(dd.groupby(['brand','dow']).order_volume_m3.mean().unstack().round(1))
print('orders on nonoperating days',dd[dd.is_operating==0].shape[0], dd[dd.is_operating==0].order_date.unique()[:10])
