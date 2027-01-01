# de dónde sale la marca: cada vez que sube marca[q] (o tramo) en toda la vida
import sys; sys.path[:0]=['/tmp','/home/claude/wt/tomografo/experiments']
from ev import vida
s=int(sys.argv[2]); v=vida(sys.argv[1],s); F=v.medida["fases"]; ag=v.agente(); o=v.m.observar(); A=ag.red.ram.actos; t0=F[2]["t0"]
E=ag.red.ejes
pm=list(A.marca); h=0; ram=ag.red.ram
print(s,'fases',[f['t0'] for f in F],flush=True)
while v.m.t<t0+5:
    o=v.m.paso(ag.paso(o),ag.spikes,ag.sinapsis)
    for a,b,c in ram.historia[h:]:
        if b=='actos' or v.m.t>t0-3000: print(v.m.t-1,b,c,'mapa',A.mapa)
    h=len(ram.historia)
    for q,m in enumerate(A.marca):
        if m>(pm[q] if q<len(pm) else 0)+3: print('   SUBE marca',v.m.t-1,'desde fase',[v.m.t-1-f['t0'] for f in F],q,A.otras[q] if q<len(A.otras) else None,round(pm[q],1),'->',round(m,1),'mapa',A.mapa,'n',len(A.ultimos),'prueba',A.prueba is not None,flush=True)
    pm=list(A.marca)
