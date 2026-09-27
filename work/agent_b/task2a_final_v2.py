"""Final 2A recipe (converged): total = Agent A 'A-fest' (volume-per-order x fixed weekday schedule, festival-specific ramps);
chilled (Fresh only) = A-fest total x Agent B GLM weekday-aware chilled share (B chilled GLM / B total GLM, per depot-week). Style/Tech chilled = 0."""
import sys,warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'/home/user/Temp/work/agent_b'); import task2a as B
del sys.modules['common']; sys.path.insert(0,'/home/user/Temp/work/agent_a'); import t2a as A
import pandas as pd,numpy as np
t2=pd.read_csv(B.D+'Test Data/task2a_test_inputs.csv').merge(A.wk,on=['iso_year','iso_week'])
org=A.W.widx.max()+1; assert t2.widx.min()==org
af=A.forecast(org,'daily_ols_fest',H=t2.widx.max()-org+1).rename(columns={'pred':'af_v'})
p=B.m_glm(B.dd,B.future_frame('2026-03-30'),True)
pb=p.groupby(['depot','brand','iso_year','iso_week'])[['p_v','p_c']].sum().reset_index()
x=t2.merge(af,on=['widx','depot','brand']).merge(pb,on=['depot','brand','iso_year','iso_week'])
x['pred_total_volume_m3']=x.af_v.round(2)
x['pred_chilled_volume_m3']=np.where(x.brand=='Fresh',np.minimum(x.af_v*x.p_c/x.p_v,x.af_v),0.0).round(2)
tm=pd.read_csv(B.D+'Submission Templates/submission_task2a.csv')[['row_id']]
sub=tm.merge(x[['row_id','pred_total_volume_m3','pred_chilled_volume_m3']],on='row_id',how='left')
assert len(sub)==60 and sub.notna().all().all() and (sub.row_id==tm.row_id).all() and (sub.pred_chilled_volume_m3<=sub.pred_total_volume_m3).all()
sub.to_csv('/home/user/Temp/work/agent_b/submission_task2a.csv',index=False)
print(x.pivot_table(index='iso_week',columns=['depot','brand'],values='pred_total_volume_m3').round(1)); print('chilled share',(x[x.brand=='Fresh'].pred_chilled_volume_m3/x[x.brand=='Fresh'].pred_total_volume_m3).describe().round(3).to_dict())
old=pd.read_csv('/home/user/Temp/work/agent_b/critique/my_2a_v1_glm.csv'); print('mean abs diff vs my v1 GLM total %.1f%%'%(100*(sub.pred_total_volume_m3-old.pred_total_volume_m3).abs().sum()/old.pred_total_volume_m3.sum()))
