"""Con la red congelada y sin azar: en cada situación de un intento, desviarse k pasos con otro acto y seguir como prefiere. Cuánto se acorta de verdad (el mundo se copia), y qué diría la
estimación de la propia red: V al volver, descontado, contra V donde se apartó."""
import sys,os,copy,json; os.environ.update(OPENBLAS_CORETYPE="Haswell",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",BIOELASTIC_NUCLEO="0"); W=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0]=[W,W+"/experiments"]
import numpy as np,time; from scipy.stats import spearmanr; import exp_desafios as X; from bioelastic.mundo import juegos,acrobot,montana,pong
m_,s,T=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); mod={"acrobot":acrobot,"montana":montana}[m_]; M=getattr(mod,{"acrobot":"MundoAcrobot","montana":"MundoMontana"}[m_]); Cf=getattr(mod,{"acrobot":"ConfigAcrobot","montana":"ConfigMontana"}[m_]); MAX={"acrobot":500,"montana":200}[m_]
pong.VERSIONES["t"]=dict(X.CONDICIONES["hr_todo"]); t0=time.time(); ag,m=juegos.AgenteCerebro(mod.Interfaz(),s,"t"),M(Cf(),s); o=m.observar()
V_=[]
for h in range(T):
    a=ag.paso(o)
    if h>=T-10000: V_.append((m.t if hasattr(m,'t') else h,ag.red._ve.copy()))
    o=m.paso(a,float(ag.spikes),float(ag.sinapsis))
fin_=np.array([e[1] for e in m.episodios]); tt=np.array([v[0] for v in V_]); ok=tt<fin_[-1]; idx=np.searchsorted(fin_,tt[ok],side='right'); falta=fin_[idx]-tt[ok]; ojo=np.array([v[1] for v,z in zip(V_,ok) if z])
def tabla(x): d=((ojo-x)**2).sum(1); j=np.argpartition(d,15)[:15]; return float(falta[j].mean())
ult=np.median([e[3] for e in m.episodios[-40:]])
q=X.congelar(ag); q.E_prev=q.V_prev=None; q.accion=-1; q.red._E_prev=None; r=q.red
if r.ram.practica is not None: r.ram.practica.cancelar(r.ram); r.ram.practica=None
if not r.sabe: r.ram.guardar(False)
r.suf.cerrada,r.suf.A,r.ram.prueba=True,0.0,False; r.pendientes,r._alarma,r.w_exp=0,False,0.0
forz=[None]; ac=r.actuar.__func__
def actuar(self,sesgo,temp):
    a=ac(self,sesgo,1e-3); 
    if forz[0] is not None: a=forz[0]; self._a_prev=a
    return a
type(r).actuar=actuar
def paso(ag,m,o,f=None): forz[0]=f; a=ag.paso(o); forz[0]=None; n=len(m.episodios); o=m.paso(a,float(ag.spikes),float(ag.sinapsis)); return o,len(m.episodios)>n,a
m=M(Cf(),s+500000); o=m.observar(); rng=np.random.default_rng(s); G=[]; base=[]; g=r.gamma
for ep in range(int(sys.argv[4])):
    fin=False; E=[]; n=0
    while not fin:
        E.append((copy.deepcopy(q),copy.deepcopy(m),o)) if n%(10 if MAX>200 else 8)==0 else None
        o,fin,a=paso(q,m,o); n+=1
    L=m.episodios[-1][3]; base.append(L)
    for i,(aq,am,ao) in enumerate(E):
        t=i*(10 if MAX>200 else 8)
        for k in (2,5,12):
            for f in range(3):
                bq,bm=copy.deepcopy(aq),copy.deepcopy(am); bo,fi,c,va=ao,False,0,None; pref=0
                while not fi and c<k: 
                    bo,fi,a=paso(bq,bm,bo,f); c+=1
                    if c==1: va,xa=bq.red.valor,bq.red._ve.copy()
                if fi: G.append((ep,t,k,f,L-bm.episodios[-1][3],None,None,xa.tolist())); continue
                bo,fi,a=paso(bq,bm,bo); c+=1; vb=bq.red.valor; cb=tabla(bq.red._ve)
                while not fi: bo,fi,a=paso(bq,bm,bo)
                G.append((ep,t,k,f,L-bm.episodios[-1][3],g**(c-1)*vb-va,tabla(xa)-(c-1)-cb,xa.tolist()))
print(m_,s,"intentos al final de lo vivido",ult,"| congelada sin azar",base,"| gamma",round(g,4),"|",round(time.time()-t0),"s")
ep_=np.array([a[0] for a in G]); gan=np.array([a[4] for a in G],float); XA=np.array([a[7] for a in G])
for k in (2,5,12):
    I=[i for i,a in enumerate(G) if a[2]==k]; x=gan[I]; z=np.array([(G[i][4],G[i][5],G[i][6]) for i in I if G[i][5] is not None],float); n=max(len(z)//20,2)
    rep=[]
    for i in I:
        J=[j for j in I if ep_[j]!=ep_[i] and G[j][3]==G[i][3]]
        if J: d=((XA[J]-XA[i])**2).sum(1); rep.append((gan[i],gan[J[int(np.argmin(d))]]))
    rep=np.array(rep); b=rep[rep[:,0]>=0.1*np.mean(base)]
    f=lambda c:f"corr {spearmanr(z[:,0],z[:,c])[0]:+.2f}, su 5 % gana {z[np.argsort(-z[:,c])[:n],0].mean():+.1f}"
    print(f"   desvío {k:2d}: {len(x)}, 10 % o más {np.mean(x>=0.1*np.mean(base)):.2f}, mejor {x.max():.0f} | V: {f(1)} | tabla: {f(2)} | se repite en otro intento: corr {spearmanr(rep[:,0],rep[:,1])[0]:+.2f}; los que ganaron 10 %, en el parecido {b[:,1].mean() if len(b) else float('nan'):+.1f}")
json.dump([base,[a[:7] for a in G]],open(f"{W}/results/busca/tramos/tr_{m_}_{s}.json","w"))
