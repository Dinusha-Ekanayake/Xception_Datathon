from common import *
g=load()
d,l,o=g['dtr'],g['ltr'],g['outlets']
m=d.merge(l,left_on=['route_id','seq_in_route'],right_on=['route_id','seq'],how='left',suffixes=('','_leg'))
print('unmatched dispatched:',(m.leg_id.isna() & d.route_id.notna()).sum())
print('legs matched count', m.leg_id.nunique(), len(l))
# consistency
print('outlet==to_outlet',(m.outlet_id==m.to_outlet)[m.leg_id.notna()].mean())
print('dispatch_date==date',(m.dispatch_date==m.date)[m.leg_id.notna()].mean())
print('planned arr equal',(m.planned_arrival_time==m.planned_arrival_time_leg)[m.leg_id.notna()].mean())
print('vehicle eq',(m.vehicle_id==m.vehicle_id_leg)[m.leg_id.notna()].mean())
# windows vs outlets
mo=m.merge(o[['outlet_id','dock_type','parking_constraint','mall_window','window_open_time','window_close_time']],on='outlet_id',suffixes=('','_o'))
print('win open eq outlets',(mo.window_open_time==mo.window_open_time_o).mean(),'close',(mo.window_close_time==mo.window_close_time_o).mean())
x=mo[(mo.window_open_time!=mo.window_open_time_o)|(mo.window_close_time!=mo.window_close_time_o)]
print(x[['outlet_id','window_open_time','window_close_time','window_open_time_o','window_close_time_o','mall_window']].drop_duplicates().head(20))
# times
for c in ['planned_depart_time','planned_arrival_time','actual_depart_time','arrival_time','leave_outlet_time']:
    l[c+'_m']=hm(l[c])
l2=l.sort_values(['route_id','seq'])
print('arr = dep+travel (mod1440):',(((l2.actual_depart_time_m+l2.actual_travel_duration_min)%1440)==l2.arrival_time_m).mean())
print('parr = pdep+ptravel:',(((l2.planned_depart_time_m+l2.planned_travel_duration_min)%1440)==l2.planned_arrival_time_m).mean())
nxt=l2.groupby('route_id').actual_depart_time_m.shift(-1)
print('next actual dep == leave:',(nxt==l2.leave_outlet_time_m)[nxt.notna()].mean())
diff=(nxt-l2.leave_outlet_time_m)[nxt.notna()]
print(diff.describe())
pn=l2.groupby('route_id').planned_depart_time_m.shift(-1)
gap=(pn-l2.planned_arrival_time_m)[pn.notna()]
print('planned gap', gap.describe()); 
print('min times', l2[['planned_depart_time_m','arrival_time_m','leave_outlet_time_m']].min().to_dict(), l2[['planned_depart_time_m','arrival_time_m','leave_outlet_time_m']].max().to_dict())
print('leave<arrival', (l2.leave_outlet_time_m<l2.arrival_time_m).sum())
print((l2.leave_outlet_time_m-l2.arrival_time_m).describe())
l2.to_pickle('legs_tr.pkl')
