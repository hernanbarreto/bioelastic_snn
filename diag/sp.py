import sys; sys.path[:0]=['/tmp/cunaN/experiments','/tmp/cunaN','/home/claude/wt/tomografo/experiments']
import exp_cuna as C, tomografo as T, numpy as np
from bioelastic.mundo import acrobot as AC
from bioelastic.mundo.juegos import AgenteCerebro
for s in map(int,sys.argv[2].split(',')):
  for b in sys.argv[1].split(','):
    T.X.PG.VERSIONES['sp']=C.X.con_cuerpo(C.B[b],'acrobot'); m=AC.MundoAcrobot(AC.ConfigAcrobot(),s); ag=AgenteCerebro(AC.Interfaz(),s,'sp'); r=ag.red; o=m.observar(); L=[]; pa=[0]; 
    av=r.ejes.averiguar
    def avq(logit):
        z=logit.copy(); av(logit); pa[0]=logit-z
    r.ejes.averiguar=avq; se=r._sesgo_explorar
    def seq():
        q=se(); pa.append(np.array(q)); return q
    r._sesgo_explorar=seq
    while m.t<6000:
        pa[:]=[np.zeros(3)]; a=ag.paso(o); ex=pa[1] if len(pa)>1 else np.zeros(3); L.append([a,*(r.W_a.w@r.phi),*pa[0],*ex]); o=m.paso(a,ag.spikes,ag.sinapsis)
    L=np.array(L); print(s,b,'primera llegada',next((e[0]+e[3] for e in m.episodios if e[4]),None))
    for t in range(0,6000,500):
        q=L[t:t+500]; d=lambda i:(round(float((q[:,i+2]-q[:,i]).mean()),2),round(float((q[:,i+1]-q[:,i]).mean()),2)); print('  ',t,'uso',[round(float((q[:,0]==k).mean()),2) for k in range(3)],'(der-izq, quieta-izq) actor',d(1),'averiguar',d(4),'explorar',d(7))
