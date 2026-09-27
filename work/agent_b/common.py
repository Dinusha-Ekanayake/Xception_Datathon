import pandas as pd, numpy as np
D='/home/user/Temp/data/'
def hm(s):
    s=s.astype('string')
    out=pd.Series(np.nan,index=s.index)
    m=s.notna()
    p=s[m].str.split(':',expand=True).astype(int)
    out[m]=p[0]*60+p[1]
    return out.astype(float)
def load():
    g={}
    for n in ['calendar','district_travel','outlets','road_conditions','service_allowance','traffic_speed','vehicles']:
        g[n]=pd.read_csv(D+'General Data/'+n+'.csv')
    g['dtr']=pd.read_csv(D+'Training Data/deliveries_train.csv')
    g['ltr']=pd.read_csv(D+'Training Data/route_legs_train.csv')
    g['dte']=pd.read_csv(D+'Test Data/task1_test_inputs.csv')
    g['lte']=pd.read_csv(D+'Test Data/route_legs_test.csv')
    return g
