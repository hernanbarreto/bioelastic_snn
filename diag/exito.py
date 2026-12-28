import sys,json,numpy as np
W='/home/claude/wt/capas'; sys.path[:0]=[W,W+'/experiments']
import juegos_capas as J
from bioelastic.mundo import nucleo
k=json.load(open(W+'/experiments/version04_criterios.json'))['brazos']['v04']
g,a,b,T=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); piso={'montana':-200,'acrobot':-500}[g]
D=[]
for s in range(a,b):
    r=nucleo.vida(g,s,T,cerebro=k); E=r['episodios']; ok=np.array([e[2]>piso for e in E]); t=np.array([e[1] for e in E])
    if s==a: print({x:(str(v)[:70]) for x,v in r.items()})
    p=int(ok.argmax()) if ok.any() else -1
    racha=m=0
    for o in ok: racha=racha+1 if o else 0; m=max(m,racha)
    dec=[ok[(t>i*T/10)&(t<=(i+1)*T/10)].mean().round(2) if ((t>i*T/10)&(t<=(i+1)*T/10)).any() else None for i in range(10)]
    tras=ok[p+1:]; n10=tras[:10].mean() if p>=0 and len(tras) else np.nan
    D.append((n10,tras.mean() if p>=0 and len(tras) else 0,m)); print(s,'primero en',t[p] if p>=0 else None,'10 sig',round(float(n10),2),'racha max',m,'por decimo',[float(x) if x is not None else None for x in dec],flush=True)
print('MEDIA',np.nanmean(np.array(D,float),0).round(2))
