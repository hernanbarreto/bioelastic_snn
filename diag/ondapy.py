# la regla por grupo en la referencia en Python, comparada con el núcleo de prueba (ONDA_MODO=1|2|3)
import os,sys; sys.path[:0]=['/tmp','/home/claude/wt/tomografo/experiments']
from ev import vida
import numpy as np
from bioelastic.mundo import marco as MM
M=int(os.environ['ONDA_MODO']); PASO=MM.PASO
def lazos(E):
    L=np.zeros((E.n,E.n))
    for a in range(len(E.m)):
        if E.contrario[a]!=a: L=np.maximum(L,np.minimum(E.S[a],E.S[E.contrario[a]].T))
    return L
def ondear(self,q):
    k=0
    for a in range(len(self.m)):
        if not self.m[a].any(): continue
        v=q
        for _ in range(self.onda):
            p=np.minimum(self.S[a,v],self.S[self.contrario[a],:,v]); p[self.juntas[v]]=0.0; p[v]=0.0
            for j in np.flatnonzero(p>=PASO):
                L=lambda x,y:max(min(self.S[b,x,y],self.S[self.contrario[b],y,x]) for b in range(len(self.m)) if self.contrario[b]!=b)
                x=L(v,j); o=[b for b in range(self.n) if b not in(v,j)]
                if any((self.juntas[b,j] and not self.juntas[b,v] and L(v,b)>=PASO and L(v,b)>x) or (self.juntas[b,v] and not self.juntas[b,j] and L(j,b)>=PASO and L(j,b)>x) for b in o): p[j]=0.0
            i=int(np.argmax(p))
            if p[i]<PASO: break
            d=0.5*self.eta*p[i]*(self.m[a]-(self.W[:,i]-self.W[:,v]))*(self.m[a]!=0.0); self.W[:,i]+=d; self.W[:,v]-=d
            k+=2*int((np.abs(d)>=self.res).sum()); v=i
    return k
if M&1: MM.MarcoPropio._ondear=ondear
if M&2:
    def otra(self): self.antes=None
    MM.MarcoPropio.otra_situacion=otra
v=vida(sys.argv[1],int(sys.argv[2])); ag=v.agente(); o=v.m.observar(); tope=int(sys.argv[3]) if len(sys.argv)>3 else 10**9
while not v.fin() and v.m.t<tope: o=v.m.paso(ag.paso(o),ag.spikes,ag.sinapsis)
F=v.medida['fases']; print('núcleo',[f['intentos'][:40].count('1') for f in F]); 
if v.fin(): print('diferencias',v.comprobar(ag,[]))
else:
    a=''.join(str(x) for f in v.m.fases for _,x in f['intentos']); b=''.join(f['intentos'] for f in F); print('hasta',v.m.t,'intentos iguales',b.startswith(a),len(a))
