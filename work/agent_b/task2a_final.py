from task2a import *
fut=future_frame('2026-03-30')
p=m_glm(dd,fut,True)
wv=weekly(p,'p_v').rename('pred_total_volume_m3'); wc=weekly(p,'p_c').rename('pred_chilled_volume_m3')
w=pd.concat([wv,wc],axis=1).reset_index()
t=pd.read_csv(D+'Test Data/task2a_test_inputs.csv').merge(w,on=['depot','brand','iso_year','iso_week'],how='left')
t.loc[t.brand!='Fresh','pred_chilled_volume_m3']=0.0
tmpl=pd.read_csv(D+'Submission Templates/submission_task2a.csv')
sub=tmpl[['row_id']].merge(t,on='row_id',how='left'); assert sub.pred_total_volume_m3.notna().all() and (sub.row_id==tmpl.row_id).all()
sub[['pred_total_volume_m3','pred_chilled_volume_m3']]=sub[['pred_total_volume_m3','pred_chilled_volume_m3']].round(2)
sub[['row_id','pred_total_volume_m3','pred_chilled_volume_m3']].to_csv('submission_task2a.csv',index=False)
print(sub.pivot_table(index=['iso_week'],columns=['depot','brand'],values='pred_total_volume_m3').round(1))
