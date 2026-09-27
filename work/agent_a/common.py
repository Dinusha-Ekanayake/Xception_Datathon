import pandas as pd, numpy as np
D='/home/user/Temp/data/'
def tmin(s):
    s=s.astype('string')
    h=pd.to_numeric(s.str.slice(0,2),errors='coerce'); m=pd.to_numeric(s.str.slice(3,5),errors='coerce')
    return (h*60+m).astype(float)
def load():
    dl=pd.read_csv(D+'Training Data/deliveries_train.csv')
    lg=pd.read_csv(D+'Training Data/route_legs_train.csv')
    te=pd.read_csv(D+'Test Data/task1_test_inputs.csv')
    lt=pd.read_csv(D+'Test Data/route_legs_test.csv')
    out=pd.read_csv(D+'General Data/outlets.csv')
    cal=pd.read_csv(D+'General Data/calendar.csv')
    return dl,lg,te,lt,out,cal
