import pandas as pd,numpy as np
from task1 import *
T=X[X.part=='train'].copy()
s=Sim().fit(T)
A=design(T,s.outlets,T.late.values); T['sres']=np.log(T.svc.values)-A@s.beta
w=T.groupby(T.date.str[:7]).agg(r=('sres','mean'),u=('lu','mean'),n=('sres','size'))
print(w.round(3).T.to_string())
d=T.groupby('date').agg(r=('sres','mean'),n=('sres','size'),fr=('festival_ramp','first'),pay=('is_payday','first'))
print(d.loc['2025-12-10':'2026-02-14'].round(3).to_string())
