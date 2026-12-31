import sys,os,json; os.environ['BIOELASTIC_NUCLEO']='1'; os.environ['BIOELASTIC_MODOS']='1'
import diag_cuerpo as C, numpy as np
from bioelastic.mundo import nucleo as N, montana as MC
X=C.V.X; K=X.CONDICIONES; K['cu_QMSA_sin_llena']={**K['cu_QMSA'],'suficiencia':{q:v for q,v in K['cu_QMSA']['suficiencia'].items() if q!='llena'}}; assert '/tmp/rivN' in N.__file__
for s in map(int,sys.argv[2].split(',')):
  J=json.load(open(f'/tmp/rec/riv/montana/hr_todo/rapido/s{s}.json')); p=J['rivales'][-1][1]
  for b in sys.argv[1].split(','):
    r=N.vida('montana',s,200000,cerebro=X.con_cuerpo(dict(X.CONDICIONES[f'cu_{b}']),'montana'),cfg=MC.ConfigMontana(rivales=((0,0),(100000,p))),registrar=True)
    ep=np.array([[e[0],e[3],int(e[4])] for e in r['episodios']]); E=np.array([q[3] for q in r['registro']]); q=np.array(r.get('modos',[]),int); np.savez(f'/tmp/rv_{s}_{b}.npz',ep=ep,E=E,p=p,modos=q)
    ig=[list(map(int,e)) for e in ep]==[[int(z) for z in e] for e in J['ep']]
    c=lambda a,b_:(lambda z:round(float(((z[:,1]<=p)&(z[:,2]==1)).mean()),2) if len(z) else None)(ep[(ep[:,0]>=a)&(ep[:,0]<b_)])
    cortes=[(int(i)+1,int(q[i+1])) for i in np.flatnonzero(np.diff(q)) if i>90000][:14] if len(q) else []
    print(s,b,'rival',p,'igual a la medida' if ig else '','cobra por 10 000:',[c(a,a+10000) for a in range(90000,200000,10000)],'E',[round(float(E[a:a+10000].mean()),1) for a in range(90000,200000,10000)],'modos',cortes,flush=True)
