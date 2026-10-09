import pandas as pd, numpy as np
x=pd.read_pickle("task1_mc/_x.pkl")
D="data/General Data/"
ts=pd.read_csv(D+"traffic_speed.csv"); rc=pd.read_csv(D+"road_conditions.csv"); cal=pd.read_csv(D+"calendar.csv")
diff=x.arrival_time_m-(x.actual_depart_time_m+x.actual_travel_duration_min)
print(diff.describe()); print(diff.value_counts().head(10))
print(x.loc[diff!=0,["seq","actual_depart_time","actual_travel_duration_min","arrival_time","planned_travel_duration_min","dock_type","parking_constraint","mall_window"]].head(10))
print(x.assign(d=diff!=0).groupby(["brand","seq"]).d.mean().unstack().iloc[:, :6])
x["hour"]=(x.actual_depart_time_m//60).astype(int)
x=x.merge(ts,on=["district","hour","monsoon"],how="left").merge(rc,on=["district","date"],how="left")
x["ratio"]=x.actual_travel_duration_min/x.planned_travel_duration_min
x["pred"]=x.planned_travel_duration_min*100/x.speed_index*100/x.disruption_index
print(np.corrcoef(x.actual_travel_duration_min,x.pred)[0,1], np.corrcoef(x.actual_travel_duration_min,x.planned_travel_duration_min)[0,1])
print((x.actual_travel_duration_min/x.pred).describe())
print(x.groupby(pd.cut(x.disruption_index,[0,50,70,85,99,100])).ratio.mean())
x.to_pickle("task1_mc/_x2.pkl")
