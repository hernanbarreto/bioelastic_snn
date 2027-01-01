# de dónde sale lo que se corre W[3]: pares directos (misma cosa / pelota con paleta) y la onda
import sys; sys.path[:0]=['/tmp','/home/claude/wt/tomografo/experiments']
from ev import vida
import numpy as np
from collections import defaultdict
v=vida(sys.argv[1],int(sys.argv[2])); F=v.medida['fases']; t0=F[1]['t0']; ag=v.agente(); o=v.m.observar(); E=ag.red.ejes
on0=E._ondear if hasattr(E,'_ondear') else None; W=E.W; acc=defaultdict(lambda: defaultdict(float)); blo=0; cru=defaultdict(float); ocho=defaultdict(lambda:[0,0.0])
tipo=lambda l:'pelota' if l<9 else 'paleta' if l<14 else 'otra'
onda=np.zeros(W.shape[1])
if on0:
    def w(q):
        a=W[0].copy(); r=on0(q); onda[:]+=W[0]-a; return r
    E._ondear=w
while v.m.t<t0+10360:
    t=v.m.t; B=(t-t0)//1000
    antes=None if E.antes is None else E.antes.copy(); W0=W[0].copy(); S0=E.S.copy() if antes is not None and t>=t0 else None; J=E.juntas.copy(); onda[:]=0; vio=v.intento(o)
    act=int(ag.red._a_prev) if antes is not None else None
    a=ag.paso(o)
    if t>=t0:
        d=W[0]-W0; directo=d-onda; acc[B]['onda3']+=onda[3]; acc[B]['directo3']+=directo[3]; acc[B]['onda_pelotas']+=onda[:9].mean(); acc[B]['directo_pelotas']+=directo[:9].mean()
        if antes is not None and E.antes is not None:
            z=E.antes; 
            for q in np.flatnonzero(z&~antes):
                for l in np.flatnonzero(antes&~z):
                    if not J[q,l] and tipo(q)!=tipo(l) :
                        cru[(B,tipo(l)+'→'+tipo(q))]+=1; k=(int(l),int(q)); ocho[(B>=8,)+k][0]+=1; ocho[(B>=8,)+k][1]+=abs(directo[q])
    o=v.m.paso(a,ag.spikes,ag.sinapsis)
for B in sorted(acc): print(B,{k:round(x,2) for k,x in acc[B].items()},{k[1]:int(n) for k,n in cru.items() if k[0]==B},'W3',None)
for k,(n,x) in sorted(ocho.items(),key=lambda z:-z[1][1])[:16]: print(k,n,round(x,2))
print('juntas pelota-paleta',E.juntas[:9,9:14].astype(int).tolist())
