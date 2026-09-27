import json, t1_models as M
d = M.pd.to_datetime(M.df.date); trn = M.df.split == 'train'
r = M.run_fold('F1_B_2026', trn & (d < '2026-01-03'), trn & (d >= '2026-01-03') & (d <= '2026-02-14'))
json.dump(r, open('val_t1_F1_B_2026.json', 'w'), indent=1)
