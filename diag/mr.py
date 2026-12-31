import sys,os,json; os.environ['BIOELASTIC_NUCLEO']='1'
import exp_rival as R, numpy as np
from bioelastic.mundo import nucleo as N
X=R.X; assert '/tmp/compN' in N.__file__
s=int(sys.argv[1]); J=json.load(open(f'/tmp/rec/riv/montana/hr_todo/rapido/s{s}.json')); p=J['rivales'][-1][1]
r=N.vida('montana',s,200000,cerebro=X.con_cuerpo(dict(X.CONDICIONES['hr_todo']),'montana'),cfg=R.CFG['montana'](rivales=((0,0),(100000,p))),registrar=True)
ep=np.array([[e[0],e[3],int(e[4])] for e in r['episodios']]); nom=os.environ.get('CONGELA','')+'_'+os.environ.get('RESERVA','')+'_'+os.environ.get('APAGA','')
E=np.array([q[3] for q in r['registro']]); V=np.array([q[4] for q in r['registro']])
np.savez(f'/tmp/mr_{s}_{nom}.npz',ep=ep,E=E,V=V,p=p)
ig=[list(map(int,e)) for e in ep]==[[int(z) for z in e] for e in J['ep']]
c=lambda a,b:(lambda q:round(float(((q[:,1]<130)&(q[:,2]==1)).mean()),2) if len(q) else None)(ep[(ep[:,0]>=a)&(ep[:,0]<b)])
print(s,nom,'rival',p,'igual a la medida' if ig else '','cortos por 10 000:',[c(a,a+10000) for a in range(90000,200000,10000)],'E media',[round(float(E[a:a+10000].mean()),2) for a in range(90000,200000,10000)],[(t+4000,q) for t,q,n in r['ramas'] if t>95000][-5:],flush=True)
