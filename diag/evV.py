# la vida entera con juntas que no se borran desde que nace; fronteras de fase propias. uso: evV.py brazo semilla
import sys,os; sys.path[:0]=['/tmp','/home/claude/wt/tomografo/experiments']
from ev import vida
b,s=sys.argv[1],int(sys.argv[2]); v=vida(b,s); ag=v.agente(); o=v.m.observar(); E=ag.red.ejes; A=ag.red.ram.actos
def otra(): E.antes=None
E.otra_situacion=otra
while not v.fin() and not (len(v.m.fases)>2 and len(v.m.fases[2]['intentos'])>=60): o=v.m.paso(ag.paso(o),ag.spikes,ag.sinapsis)
F=v.m.fases; t2=F[2]['t0'] if len(F)>2 else 0
print('>>',b,s,'como es',[f["intentos"][:40].count("1") for f in v.medida["fases"]],'sin borrar nunca',[sum(x for _,x in f['intentos'][:40]) for f in F],'pasos por fase',[(f['t1'] or 0)-f['t0'] for f in F],'contra',[f['t1']-f['t0'] for f in v.medida['fases']],'mapa',A.mapa,'actos',[t+4000-t2 if 0 else t-t2 for t,q,n in ag.red.ram.historia if q=='actos' and t-t2>-400],flush=True)
