import sys; sys.path[:0]=['/home/claude/wt/videos060']
import numpy as np
from bioelastic.mundo import breakout as BK
for n in ("seguidor","interceptor","planificador"):
  for peg in (0.1,0.0):
    R=[]
    for s in range(150100,150103):
        m=BK.MundoBreakout(BK.ConfigBreakout(pegajosa=peg),s); a=BK.AgentePlanificador(m) if n=="planificador" else (BK.AgenteSeguidor() if n=="seguidor" else BK.AgenteInterceptor())
        o=m.observar(); c=0
        for _ in range(15000):
            o=m.paso(a.paso(o)); c+=o.ladrillos if hasattr(o,'ladrillos') else o.lad
            if o.fin: R.append(c); c=0
    print(n,peg,len(R),np.mean(R) if R else None,np.median(R) if R else None,flush=True)
