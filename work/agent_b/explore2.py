import pandas as pd,numpy as np
from common import *
l=pd.read_pickle('legs_tr.pkl'); g=load(); o=g['outlets']; sa=g['service_allowance']
l=l.merge(o,left_on='to_outlet',right_on='outlet_id',suffixes=('','_o')).merge(sa,on=['brand','dock_type'])
l['wo']=hm(l.window_open_time); l['wc']=hm(l.window_close_time)
l['A']=l.leave_outlet_time_m-l.arrival_time_m
l['B']=l.leave_outlet_time_m-np.maximum(l.arrival_time_m,l.wo)
l['early']=l.arrival_time_m<l.wo
l['wait']=np.maximum(0,l.wo-l.arrival_time_m)
print('early frac',l.early.mean())
print(l.groupby('early')[['A','B']].describe().T)
print('B<0',(l.B<0).sum(),'B==0',(l.B==0).sum())
# ratio to allowance
l['rB']=l.B/l.service_allowance_min
print(l.groupby(['early','brand']).rB.describe())
# for early: does A-wait == B? trivially yes. check correlation of A with wait among early
e=l[l.early]
print('corr A~wait',np.corrcoef(e.A,e.wait)[0,1],'corr B~wait',np.corrcoef(e.B,e.wait)[0,1])
# regress A on wait for early
import numpy.linalg as la
X=np.c_[np.ones(len(e)),e.wait,e.service_allowance_min]; print('A ~ 1+wait+allow coef',la.lstsq(X,e.A,rcond=None)[0])
# compare B distribution early vs not, within brand/dock
print(l.groupby(['brand','dock_type','early']).B.median().unstack())
l['late']=l.arrival_time_m>l.wc
print('late rate',l.late.mean()); print(l.groupby(['brand']).late.mean()); print(l.groupby(['parking_constraint','dock_type']).late.mean())
l.to_pickle('legs_tr2.pkl')
