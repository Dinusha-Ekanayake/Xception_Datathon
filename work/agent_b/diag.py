import pandas as pd,numpy as np
from task1 import *
T=X[X.part=='train']
tr=T[T.date<'2026-01-03']
s=Sim().fit(tr)
tr=tr.assign(tres=s.tr_res)
print('travel resid by district'); print(tr.groupby('district').tres.agg(['mean','std']).round(3).T)
print(tr.groupby(pd.cut(tr.distance_km,[0,1,2,3,5,10,20,50,200])).tres.agg(['mean','std','count']).round(3).T)
tr['dh']=(tr.actual_depart_time_m//60).astype(int)
print(tr.groupby('dh').tres.agg(['mean','std','count']).round(3).T)
print(tr.groupby('seq').tres.agg(['mean','std']).round(3).T)
print(tr.groupby('vehicle_type').tres.agg(['mean','std']).round(3).T)
A=design(tr,s.outlets,tr.late.values); r=np.log(tr.svc.values)-A@s.beta; tr['sres']=r
print('svc res sd by brand',tr.groupby('brand').sres.std().round(3).to_dict(),'var_r',s.var_r)
tr['sh']=(np.maximum(tr.arrival_time_m,tr.wo)//60).astype(int)
print(tr.groupby(['brand','sh']).sres.mean().round(3).unstack(0).T)
print(tr.groupby('seq').sres.mean().round(3).to_dict())
print(tr.groupby(tr.date.str[:7]).sres.mean().round(3).to_dict())
print('svc by days_deferred',tr.groupby('days_deferred').sres.agg(['mean','count']).round(3).T)
