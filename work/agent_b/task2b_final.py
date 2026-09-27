import pandas as pd,numpy as np,pulp
from task2b_v2 import *
VO=lambda E:pulp.lpSum(E['serve'][o] for o in E['serve'] if O.loc[o].parking_constraint=='van_only')
st=[('at_risk',AR,'max'),('van_only_access',VO,'max'),('count',CNT,'max'),('chilled_vol',VOL,'max'),('minutes',TM,'min')]
vals,sol=lex(chil,reef,st,time=240); served=set(k[0] for k in sol); d=[o for o in chil if o not in served]
print('FINAL',vals); print(' deferred chilled',d,'vol %.2f'%O.loc[d].order_volume_m3.sum(),'units',int(O.loc[d].order_units.sum()),'outlets',sorted(O.loc[d].outlet_id))
import task2b_v2 as M; M.MAXF=5
va,sa_=lex(amb,ambv,[('count',CNT,'max'),('minutes',TM,'min')],time=180); print('AMBIENT',va)
write(sol+sa_,'submission_task2b.csv')
e,T=check('submission_task2b.csv'); print(T.sort_values(['vehicle_id','trip_id']).round(2).to_string())
# indicative timeline (not a rule): Fresh trips start 03:30, trip2 starts when trip1 minutes elapse (booklet convention, return absorbed);
# Style/Tech trips start 09:00; stops visited in order of window close; count stops arriving after window close.
a=pd.read_csv('submission_task2b.csv',dtype=str,keep_default_na=False); a=a[a.decision=='served'].merge(O.reset_index()[['order_ref','brand','district','dock_type','allow','window_open_time','window_close_time']],on='order_ref')
hm=lambda s:int(s[:2])*60+int(s[3:])
viol=[]
for (vid),g in a.groupby('vehicle_id'):
    clock={'Fresh':210,'Other':540}
    for t in ['1','2']:
        gg=g[g.trip_id==t]
        if gg.empty: continue
        fam='Fresh' if gg.brand.iloc[0]=='Fresh' else 'Other'; dd=gg.district.iloc[0]
        now=clock[fam]+dt.loc[dd,'depot_to_district_freeflow_min']
        for i,r in enumerate(gg.sort_values('window_close_time').itertuples()):
            if i>0: now+=dt.loc[dd,'inter_stop_freeflow_min']
            now=max(now,hm(r.window_open_time))
            if now>hm(r.window_close_time): viol.append((vid,t,r.order_ref,now-hm(r.window_close_time)))
            now+=r.allow
        clock[fam]=now if fam=='Other' else clock[fam]+T[(T.vehicle_id==vid)&(T.trip_id==t)].minutes.iloc[0]
print('indicative window violations',viol)
T.to_csv('t2b_trips.csv',index=False)
