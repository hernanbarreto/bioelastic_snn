import sys,json,numpy as np
W='/home/claude/wt/capas'; sys.path[:0]=[W,W+'/experiments']
from bioelastic.mundo import nucleo
import inspect; from bioelastic.mundo.cerebro import CerebroTasas; p=inspect.signature(CerebroTasas.__init__).parameters
print({n:str(p[n].default) for n in p if n in('gamma','lam','genes','emocion','eta_critico')})
k=json.load(open(W+'/experiments/version04_criterios.json'))['brazos']['v04']
from bioelastic.mundo import genoma as GG
def gen(g):
    v=np.array(GG.DEFECTO,float); n=[x[0] for x in next(getattr(GG,a) for a in dir(GG) if isinstance(getattr(GG,a),(tuple,list)) and len(getattr(GG,a)) and isinstance(getattr(GG,a)[0],tuple) and any(q[0]=='gamma' for q in getattr(GG,a)))].index('gamma'); v[n]=g; o=GG.Genoma.desde(v); assert abs(o.gamma-g)<1e-9; return o
for g in (0.97,0.99,0.995):
    R=[]
    for s in range(62000,62010):
        r=nucleo.vida('montana',s,100000,cerebro=k,genoma=gen(g)); E=r['episodios']
        ok=np.array([e[2]>-200 for e in E]); t=np.array([e[1] for e in E]); R.append(ok[t>8e4].mean())
    print(g,np.round(R,2),'dominan',sum(x>=.95 for x in R),flush=True)
