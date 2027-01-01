import sys,os,json; sys.path[:0]=['/home/claude/wt/tomografo/experiments']
import tomografo as T, diag_cuerpo as DC, exp_actos as EA, numpy as np
from math import log
X=T.X; 
def vida(b,s):
    K=X.criterios(); at={"juego":"atrapar","racha":40,"tope":40000,"quedarse":10000}; K["desafios"].update(propio=at,cambiado={**at,"tope":20000,**EA.CAMBIO["espejo"]}); K["guiones"]["cambio"]={"fases":["propio","cambiado","propio"],"examen":4000}
    X.CONDICIONES["_ev"]=dict(X.CONDICIONES[b]); T.NOMBRES.update(propio="Atrapar",cambiado="El contrario")
    return T.VidaDesafios("cambio",s,None,red="_ev",criterios=K)
def sigue(b,s,fase,antes=int(os.environ.get("ANTES",12)),despues=420,ver=True):
    v=vida(b,s); F=v.medida["fases"]; t0=F[fase]["t0"]; ag=v.agente(); o=v.m.observar(); ram=ag.red.ram; A=ram.actos; L=[]
    I=F[fase]["intentos"]; print(b,s,[ (f["t0"],f["t1"]) for f in F],'primeros 40 por fase',[f["intentos"][:40].count("1") for f in F],'hechos',[(t+4000-t0,q,n) for t,q,n in v.medida["ramas"] if -30<=t+4000-t0<=despues+1200][:40])
    while v.m.t<t0-antes: o=v.m.paso(ag.paso(o),ag.spikes,ag.sinapsis)
    viv=A.vive; fila=[]
    E=ag.red.ejes
    if os.environ.get('SIN_BORRAR'):
        def otra(): E.antes=None                 # al abrir otra rama no olvida qué líneas son de cosas distintas
        E.otra_situacion=otra
    def w(l,a,c,p):
        mp=list(A.mapa); pr=A.prueba is not None; sosp=[(tuple(z[0]),round(z[1],1)) for z in A.otros]; r=viv(l,a,c,p); i=mp.index(a) ; cada=A.ultimos[-1][4] if A.ultimos else None
        S=None
        if A.prueba is None and len(A.ultimos): 
            Q=[A._explica(q) for q in range(len(A.otras))]; q=max(range(len(Q)),key=lambda k:Q[k][0]); m=list(A.mapa)
            for bb,j in enumerate(A.otras[q]): m[j]=A.mapa[bb]
            S=dict(mapa=m,x=round(Q[q][0],1),raro=round(Q[q][1],1),n=Q[q][2],vara=round(max(log(20*A.total),5*A.marca[q]),1),sobra=round(A._sobra(m,Q[q][2]),1))
        fila.append(dict(linea=l,acto=a,efecto=c,p=[round(float(np.exp(z[0])),3) for z in cada] if cada else None,S=S,cambio=r,prueba=None if A.prueba is None else round(A.prueba[1],1),sosp=sosp,junto=len(A.ultimos),cuenta=A.contados)); return r
    A.vive=w; h=len(ram.historia)
    while v.m.t<t0+despues and not v.fin():
        t=v.m.t-t0; fila.clear(); obs=v.m._obs; j=v.m.j.o; mp=tuple(A.mapa); a=ag.paso(o); ev=[(q,n) for _,q,n in ram.historia[h:]]; h=len(ram.historia)
        x=v.intento(o); L.append(dict(t=t,intento=x,col=j.col,paleta=j.paleta,fila=j.fila,hace=a,mapa=mp,queda=tuple(A.mapa),efectos=[dict(f) for f in fila],hechos=ev)); o=v.m.paso(a,ag.spikes,ag.sinapsis)
    II=[q['intento'] for q in L if q['intento']>=0]; print('   >>',b,s,'sin borrar juntas' if os.environ.get('SIN_BORRAR') else 'como es','primeros 40:',sum(II[1:41]),'de',len(II[1:41]),'| medido',F[fase]['intentos'][:40].count('1'),'| mapa al final',tuple(A.mapa),'| avisos',[q['t'] for q in L if any(h[0]=='actos' for h in q['hechos'])],flush=True)
    if ver:
        for q in L:
            e=q['efectos']; print(q['t'],{1:'ACIERTA',0:'FALLA'}.get(q['intento'],''),'bola',q['col'],'paleta',q['paleta'],'hace',q['hace'],'mapa',''.join(map(str,q['mapa'])),*(f"| línea {f['linea']} acto {f['acto']} efecto {f['efecto']} p {f['p']} junta {f['junto']} {f['S'] or ''} prueba {f['prueba']} {f['sosp'] or ''}{' CAMBIA' if f['cambio'] else ''}" for f in e),q['hechos'] or '')
    return L
if __name__=='__main__': sigue(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),despues=int(sys.argv[4]),ver=len(sys.argv)<6)
