"""Chosen policy: L0 no outlet deferred two days running (force-serve every deferred_yesterday=1 order that is individually servable),
then L1 max count, L2 urgency, L3 volume, L4 fewest trips. Same decomposition argument (chilled<->reefers) gives proven optimality."""
from t2b_final import *
chil = OA.temp_requirement == 'chilled'
must = OA[(OA.deferred_yesterday == 1)].order_ref.tolist()
solc, vc = lex(chil, VA.temp == 'reefer', ['count', 'priority', 'volume', 'trips'], force_in=must)
sola, va = lex(~chil, VA.temp == 'ambient', ['count', 'priority', 'volume', 'trips'], force_in=must)
print('chilled', vc, 'ambient', va)
sol = pd.concat([solc, sola]); errs, tr = check(sol); print('checker errors:', errs)
out = write_sub(sol); print(out.decision.value_counts())
tr.sort_values(['vehicle_id', 'trip_id']).to_csv('t2b_trips.csv', index=False)
print(tr.sort_values(['vehicle_id', 'trip_id']).to_string())
m = out.merge(S, on=['scenario', 'order_ref', 'outlet_id']); d = m[m.decision == 'deferred']
print(d[['order_ref', 'outlet_id', 'brand', 'district', 'temp_requirement', 'order_volume_m3', 'order_weight_kg', 'deferred_yesterday', 'days_since_last_served']].to_string())
print('deferred_yesterday served', m[(m.deferred_yesterday == 1)].decision.value_counts().to_dict())
# resource usage
from t2b import AV
print('reefer weight used', tr[tr.vtemp=='reefer'].wt.sum(), 'of', 2*AV[AV.temp=='reefer'].weight_cap_kg.sum(), '; chilled demand kg', S[S.temp_requirement=='chilled'].order_weight_kg.sum())
print('reefer minutes used', tr[tr.vtemp=='reefer'].minutes.sum(), 'of', 270*4)
json.dump(dict(chilled=vc, ambient=va), open('t2b_fair_vals.json', 'w'), indent=1)
