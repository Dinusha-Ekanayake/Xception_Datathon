import sys; sys.path.insert(0,'/home/user/Temp/work/agent_b'); sys.path.insert(0,'/home/user/Temp/work/agent_b/critique')
import t2b_relax as M
from t2b_relax import *
# note ok() filter uses raw caps: relax that too by scaling V in place
import task2b
for nm,bud,vx in [('base',270,1.0),('time relaxed (budget 10000)',10000,1.0),('capacity relaxed (x10)',270,10.0),('both relaxed',10000,10.0)]:
    M.FRESH_BUD=bud; M.VOLX=vx
    V2=task2b.V.copy(); V2['volume_cap_m3']*=vx; V2['weight_cap_kg']*=vx; M.V=V2
    r1=M.lex(chil,reef,[('cnt',CNT,'max')],time=240)[0]; r2=M.lex(chil,reef,[('vol',VOL,'max')],time=240)[0]
    print(nm,'max chilled count',r1,'max chilled vol',r2,flush=True)
