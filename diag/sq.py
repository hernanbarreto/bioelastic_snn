import sys; sys.path[:0]=['/tmp/cunaN/experiments','/tmp/cunaN','/home/claude/wt/tomografo/experiments']
import exp_cuna as C, tomografo as T, numpy as np, json
from bioelastic.mundo import acrobot as AC
from bioelastic.mundo.juegos import AgenteCerebro
s=470074; out=[]
H=json.load(open('/home/claude/wt/tomografo/results/tomografo/hamaca.json'))
for b,V in zip(('sale','cuna'),H['vidas']):
    T.X.PG.VERSIONES['sp']=C.X.con_cuerpo(C.B[b],'acrobot'); m=AC.MundoAcrobot(AC.ConfigAcrobot(),s); ag=AgenteCerebro(AC.Interfaz(),s,'sp'); r=ag.red; o=m.observar(); L=[]; P={}
    def envuelve(obj,n,k,suma):
        f=getattr(obj,n)
        def g(*a):
            if suma: z=a[0].copy(); f(*a); P[k]=a[0]-z; return None
            q=f(*a); P[k]=np.array(q,float); return q
        setattr(obj,n,g)
    envuelve(r.ejes,'averiguar','averiguar',True); envuelve(r,'_mecer','cuna',True); envuelve(r,'_sesgo_explorar','explorar',False)
    while m.t<8000:
        P.clear(); ag_=ag.paso(o); w=r.W_a.w@r.phi; L.append([w[2]-w[0]]+[(P[k][2]-P[k][0]) if k in P else 0.0 for k in('explorar','averiguar','cuna')]); o=m.paso(ag_,ag.spikes,ag.sinapsis)
    E=[[e[0],e[3],int(e[4])] for e in m.episodios]; assert E==V['intentos'][:len(E)]
    L=np.array(L); out.append([[round(float(x),3) for x in L[t:t+250].mean(0)] for t in range(0,8000,250)]); print(b,out[-1][:6])
json.dump(out,open('/home/claude/wt/tomografo/results/tomografo/hamaca_quien.json','w'))
