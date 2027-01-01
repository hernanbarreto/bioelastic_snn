# 161024: desde el paso `desde` de la fase invertida, la onda (o todo) no puede pasar de una línea de la pelota a una de la paleta. oráculo, solo para la causa
import sys; sys.path[:0]=['/tmp','/home/claude/wt/tomografo/experiments']
from ev import vida
import numpy as np
modo=sys.argv[3]; desde=int(sys.argv[4]); v=vida(sys.argv[1],int(sys.argv[2])); F=v.medida['fases']; t0=F[1]['t0']; ag=v.agente(); o=v.m.observar(); E=ag.red.ejes
C=np.zeros_like(E.juntas); C[:9,9:14]=True; C[9:14,:9]=True; on0=E._ondear; cruza=[0]; por=[]
def w(q):
    global E
    if modo=='onda' and v.m.t>=t0+desde:
        g=E.juntas; E.juntas=g|C; r=on0(q); E.juntas=g; return r
    a=E.W[0].copy(); r=on0(q)
    if abs((E.W[0]-a)[:9].sum())>1e-6: por.append(v.m.t-t0)
    return r
E._ondear=w
while not v.fin() and not (len(v.m.fases)>2 and len(v.m.fases[2]['intentos'])>=42):
    if modo=='todo' and v.m.t>=t0+desde: E.juntas|=C
    o=v.m.paso(ag.paso(o),ag.spikes,ag.sinapsis)
f=v.m.fases; I=[x for _,x in f[1]['intentos']]
print(modo,desde,'invertida, por 40:',[sum(I[k:k+40]) for k in range(0,len(I),40)],'al volver',sum(x for _,x in f[2]['intentos'][:40]),'largo',f[1]['t1']-f[1]['t0'],'W',E.W[0][:14].round(2).tolist(),'la onda cruzó',len(por),'veces; por mil pasos',np.bincount(np.array([p for p in por if p>=0],int)//1000).tolist() if por else 0,'primeros',[p for p in por if p>=0][:5],'juntas',int(E.juntas.sum())//2,flush=True)
