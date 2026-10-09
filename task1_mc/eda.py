import pandas as pd, numpy as np
D="data/"
d=pd.read_csv(D+"Training Data/deliveries_train.csv"); L=pd.read_csv(D+"Training Data/route_legs_train.csv")
o=pd.read_csv(D+"General Data/outlets.csv")
print(d.dispatch_status.value_counts())
print("legs",len(L),"dispatched",d.route_id.notna().sum())
def m(s): 
    t=s.str.split(":",expand=True).astype(float); return t[0]*60+t[1]
for c in ["planned_depart_time","planned_arrival_time","actual_depart_time","arrival_time","leave_outlet_time"]: L[c+"_m"]=m(L[c])
x=d.merge(L,left_on=["route_id","seq_in_route"],right_on=["route_id","seq"],suffixes=("","_l"))
print("joined",len(x), "date==dispatch", (x.date==x.dispatch_date).mean())
x=x.merge(o[["outlet_id","dock_type","parking_constraint","mall_window"]],on="outlet_id")
x["wo"]=m(x.window_open_time); x["wc"]=m(x.window_close_time)
x["eff"]=np.maximum(x.arrival_time_m,x.wo)
x["svc"]=x.leave_outlet_time_m-x.eff
x["dwell"]=x.leave_outlet_time_m-x.arrival_time_m
x["late"]=(x.arrival_time_m>x.wc).astype(int)
print(x[["svc","dwell"]].describe())
print("svc<0",(x.svc<0).sum(), "late rate",x.late.mean())
# does next leg actual depart = leave?
L=L.sort_values(["route_id","seq"]); L["prev_leave"]=L.groupby("route_id").leave_outlet_time_m.shift()
print("depart==prev leave", (L.actual_depart_time_m==L.prev_leave)[L.seq>0].mean())
print("arr = dep+travel", (L.arrival_time_m==L.actual_depart_time_m+L.actual_travel_duration_min).mean())
print("planned dep = prev planned arr + ?", (L.planned_depart_time_m - L.groupby('route_id').planned_arrival_time_m.shift()).describe())
print("seq0 depart delay", (L.actual_depart_time_m-L.planned_depart_time_m)[L.seq==0].describe())
# early arrival: wait?  when arrival<wo does svc start at wo
e=x[x.arrival_time_m<x.wo]; print("early n",len(e)); print(e[["dwell","svc"]].describe())
print(x.groupby(["brand","dock_type"]).svc.agg(["mean","median","std","count"]))
print(x.groupby("brand").late.mean(), x.groupby("mall_window").late.mean())
print(x[x.mall_window.notna()][["window_open_time","window_close_time","mall_window"]].drop_duplicates().head())
x.to_pickle("task1_mc/_x.pkl")
