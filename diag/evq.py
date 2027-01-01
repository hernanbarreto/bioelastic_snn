import sys,os; sys.path[:0]=['/tmp','/home/claude/wt/tomografo/experiments']
from ev import vida
v=vida('cu_Z',161022); ag=v.agente(); o=v.m.observar(); A=ag.red.ram.actos; viv=A.vive; f=[]
def w(l,a,c,p): f.append((l,a,c)); return viv(l,a,c,p)
A.vive=w; mal=[];tot=0; M={1:[2,1,0]}
por={}
while v.m.t<21895:
    j=v.m.j.o; p0=j.paleta; f.clear(); a=ag.paso(o); t=v.m.t
    # el efecto anotado ahora es del acto anterior: compara con lo que se movió de verdad
    if t>11449:
        for l,ac,c in f:
            d=p0-ant; real={0:0,-1:1,1:2}.get(d)
            k=(t-11449)//500; por.setdefault(k,[0,0]); por[k][1]+=1
            if real is not None and real!=c: por[k][0]+=1; mal.append((t,l,ac,c,real))
    ant=p0; o=v.m.paso(a,ag.spikes,ag.sinapsis)
print({11449+500*k:x for k,x in por.items()}); print([m for m in mal if 20340<m[0]<20800])
