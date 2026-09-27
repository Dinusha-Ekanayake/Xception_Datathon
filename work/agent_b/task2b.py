import pandas as pd,numpy as np,pulp,itertools,sys
D='/home/user/Temp/data/'
s=pd.read_csv(D+'Test Data/task2b_peak_day_scenarios.csv'); f=pd.read_csv(D+'Test Data/task2b_peak_day_fleet.csv')
v=pd.read_csv(D+'General Data/vehicles.csv'); dt=pd.read_csv(D+'General Data/district_travel.csv').set_index('district')
sa=pd.read_csv(D+'General Data/service_allowance.csv').set_index(['brand','dock_type']).service_allowance_min
V=f[f.status=='available'].merge(v,on='vehicle_id'); V=V[V.depot=='Peliyagoda'].set_index('vehicle_id')
s['allow']=[sa[(b,d)] for b,d in zip(s.brand,s.dock_type)]
s['chilled']=(s.temp_requirement=='chilled').astype(int)
s['at_risk']=((s.deferred_yesterday==1)|(s.days_since_last_served>=3)).astype(int)
O=s.set_index('order_ref'); TR=[1,2]
combos=sorted(set(zip(s.brand,s.district)))
def compat(o,vid):
    r=O.loc[o]; q=V.loc[vid]
    if r.chilled and q.temp!='reefer': return False
    if r.parking_constraint=='van_only' and q.type!='van': return False
    if r.order_volume_m3>q.volume_cap_m3 or r.order_weight_kg>q.weight_cap_kg: return False
    return r.depot==q.depot
def solve(stages,fix=None,msg=False,time=120):
    """stages: list of (name, objective-builder); lexicographic: each stage optimum fixed as constraint"""
    P=pulp.LpProblem('alloc',pulp.LpMaximize)
    x={(o,vid,t):pulp.LpVariable(f'x_{o}_{vid}_{t}',cat='Binary') for o in O.index for vid in V.index for t in TR if compat(o,vid)}
    y={(vid,t,c):pulp.LpVariable(f'y_{vid}_{t}_{c[0]}_{c[1]}'.replace(' ','_'),cat='Binary') for vid in V.index for t in TR for c in combos}
    serve={o:pulp.lpSum(x[k] for k in x if k[0]==o) for o in O.index}
    for o in O.index: P+=serve[o]<=1
    for vid in V.index:
        for t in TR:
            P+=pulp.lpSum(y[vid,t,c] for c in combos)<=1
            for c in combos:
                ks=[k for k in x if k[1]==vid and k[2]==t and (O.loc[k[0]].brand,O.loc[k[0]].district)==c]
                for k in ks: P+=x[k]<=y[vid,t,c]
            ks=[k for k in x if k[1]==vid and k[2]==t]
            P+=pulp.lpSum(x[k]*O.loc[k[0]].order_volume_m3 for k in ks)<=V.loc[vid].volume_cap_m3
            P+=pulp.lpSum(x[k]*O.loc[k[0]].order_weight_kg for k in ks)<=V.loc[vid].weight_cap_kg
        # trip 2 only if trip 1 used (symmetry)
        P+=pulp.lpSum(y[vid,2,c] for c in combos)<=pulp.lpSum(y[vid,1,c] for c in combos)
        for fam,bud in [(['Fresh'],270),(['Style','Tech'],480)]:
            mins=[]
            for t in TR:
                for c in combos:
                    if c[0] in fam: mins.append((dt.loc[c[1],'depot_to_district_freeflow_min']-dt.loc[c[1],'inter_stop_freeflow_min'])*y[vid,t,c])
                for k in x:
                    if k[1]==vid and k[2]==t and O.loc[k[0]].brand in fam:
                        r=O.loc[k[0]]; mins.append((dt.loc[r.district,'inter_stop_freeflow_min']+r.allow)*x[k])
            P+=pulp.lpSum(mins)<=bud
    tripmin=pulp.lpSum((dt.loc[c[1],'depot_to_district_freeflow_min']-dt.loc[c[1],'inter_stop_freeflow_min'])*y[k] for k in y for c in [k[2]])+pulp.lpSum((dt.loc[O.loc[k[0]].district,'inter_stop_freeflow_min']+O.loc[k[0]].allow)*x[k] for k in x)
    ntrips=pulp.lpSum(y.values())
    E=dict(serve=serve,O=O,tripmin=tripmin,ntrips=ntrips)
    if fix:
        for o,val in fix.items(): P+=serve[o]==val
    vals=[]
    for i,(name,fn,sense) in enumerate(stages):
        expr=fn(E)
        P.sense=pulp.LpMaximize if sense=='max' else pulp.LpMinimize
        P.setObjective(expr)
        st=P.solve(pulp.PULP_CBC_CMD(msg=msg,timeLimit=time,threads=2,gapRel=0))
        val=pulp.value(expr); vals.append((name,val,pulp.LpStatus[st]))
        if i<len(stages)-1:
            P+=(expr>=val-1e-6) if sense=='max' else (expr<=val+1e-6)
    sol=[(k[0],k[1],k[2]) for k in x if x[k].value()>0.5]
    return vals,sol
# objective components
AR=lambda E:pulp.lpSum(E['serve'][o] for o in O.index if O.loc[o].at_risk)
CHV=lambda E:pulp.lpSum(E['serve'][o]*O.loc[o].order_volume_m3 for o in O.index if O.loc[o].chilled)
TOTV=lambda E:pulp.lpSum(E['serve'][o]*O.loc[o].order_volume_m3 for o in O.index)
NCNT=lambda E:pulp.lpSum(E['serve'].values())
CHN=lambda E:pulp.lpSum(E['serve'][o] for o in O.index if O.loc[o].chilled)
NONCH=lambda E:pulp.lpSum(E['serve'][o] for o in O.index if not O.loc[o].chilled)
TM=lambda E:E['tripmin']
def write(sol,path):
    tm=pd.read_csv(D+'Submission Templates/submission_task2b.csv',dtype=str)
    m={o:(vid,t) for o,vid,t in sol}
    tm['decision']=[ 'served' if o in m else 'deferred' for o in tm.order_ref]
    tm['vehicle_id']=[m[o][0] if o in m else '' for o in tm.order_ref]
    tm['trip_id']=[str(m[o][1]) if o in m else '' for o in tm.order_ref]
    tm.to_csv(path,index=False)
if __name__=='__main__':
    # Bounds (diagnostics)
    for nm,st in [('max_chilled_volume',[('chv',CHV,'max')]),('max_chilled_count',[('chn',CHN,'max')]),('max_nonchilled_count',[('nonch',NONCH,'max')]),('max_total_count',[('cnt',NCNT,'max')])]:
        print(nm,solve(st)[0])
    # Policy: lexicographic
    policy=[('at_risk_served',AR,'max'),('nonchilled_served',NONCH,'max'),('chilled_volume_served',CHV,'max'),('orders_served',NCNT,'max'),('trip_minutes',TM,'min')]
    vals,sol=solve(policy,time=300); print('POLICY',vals)
    write(sol,'submission_task2b.csv')
    # Alternative for cost comparison: maximize count first
    alt=[('at_risk_served',AR,'max'),('nonchilled_served',NONCH,'max'),('orders_served',NCNT,'max'),('chilled_volume_served',CHV,'max'),('trip_minutes',TM,'min')]
    v2,sol2=solve(alt,time=300); print('ALT(count-first)',v2); write(sol2,'alt_task2b_countfirst.csv')
