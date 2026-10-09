import pandas as pd, numpy as np
x=pd.read_pickle("task1_mc/_x2.pkl")
cal=pd.read_csv("data/General Data/calendar.csv").rename(columns={"date":"date"})
x=x.merge(cal[["date","is_payday","festival_ramp","is_holiday","is_weekend"]],on="date",how="left")
sa=pd.read_csv("data/General Data/service_allowance.csv"); x=x.merge(sa,on=["brand","dock_type"])
x["r"]=x.svc/x.service_allowance_min
x["lateby"]=x.arrival_time_m-x.wc; x["wait"]=(x.wo-x.arrival_time_m).clip(lower=0)
print(x.date.min(), x.date.max())
f=x[x.brand=="Fresh"]
print(f.groupby(pd.cut(f.lateby,[-999,-60,-30,0,15,30,60,999]),observed=True).svc.agg(["mean","median","count"]))
print(f.groupby(pd.cut(f.wait,[-1,0,10,30,999]),observed=True).svc.agg(["mean","median","count"]))
print(f.groupby(pd.qcut(f.order_units,6),observed=True).svc.agg(["mean","median"]))
print(f.groupby("is_payday").svc.mean(), f.groupby(pd.cut(f.festival_ramp,[-.1,0,.5,1]),observed=True).svc.mean())
print(f.groupby("temp_requirement").svc.mean(), f.groupby("seq").svc.mean())
print(f.groupby(pd.cut(f.disruption_index,[0,70,90,99,100]),observed=True).svc.mean())
print(f.groupby("parking_constraint").svc.mean(), f.groupby("vehicle_type").svc.mean())
print(np.log(f.svc).groupby(f.outlet_id).mean().describe())
print(f.groupby(f.arrival_time_m//60).svc.mean())
