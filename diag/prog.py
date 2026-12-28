import sys,json,numpy as np
from dataclasses import replace
W='/home/claude/wt/capas'; sys.path[:0]=[W,W+'/experiments']
from bioelastic.mundo import nucleo, montana as M
k=json.load(open(W+'/experiments/version04_criterios.json'))['brazos']['v04']
cfg=next(getattr(M,n) for n in dir(M) if n.startswith('Config'))()
for s in range(61000,61016):
    r=nucleo.vida('montana',s,100000,cfg=replace(cfg,moldeado=0.3),cerebro=k); E=r['episodios']
    L=np.array([e[1]-e[0] for e in E]); ok=L<200; t=np.array([e[1] for e in E]); 
    print(s,'primero',t[ok.argmax()] if ok.any() else None,[float(ok[(t>i*1e4)&(t<=(i+1)*1e4)].mean().round(2)) for i in range(10)],'largo final',L[t>8e4].mean().round(0),flush=True)
