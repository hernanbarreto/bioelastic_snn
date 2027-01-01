import sys,os,json; os.environ['BIOELASTIC_NUCLEO']='1'
import exp_cuna as Q, numpy as np
from bioelastic.mundo import nucleo as N
assert '/tmp/cunaN' in N.__file__
Q.B['sinexp']={**Q.SALE,'explorar':0.0,'sustento':False,'silencio':False}; s=int(sys.argv[1]); b=sys.argv[2]; nom=b+'_'+os.environ.get('CUNA_RIGE','')
r=N.vida('acrobot',s,200000,cerebro=Q.X.con_cuerpo(Q.B[b],'acrobot'),examen=Q.L.EXAMEN['acrobot'],registrar=True)
A=np.array([x[0] for x in r['registro']],np.int8); ep=np.array([[e[0],e[3],int(e[4])] for e in r['episodios']]); np.savez(f'/tmp/cu_a_{s}_{nom}.npz',A=A,ep=ep)
u=lambda a,b_:[round(float((A[a:b_]==i).mean()),2) for i in range(3)]
p=f'/home/claude/wt/cunafija/results/cuna/acrobot/{b}/s{s}.json'; q=json.load(open(p)) if os.path.exists(p) else None
print(s,nom,'retorno',round(float(np.mean([e[2] for e in r['episodios'][-100:]])),2),'medido',q and q['retorno'],'uso final',u(133000,200000),'mediana final',np.median(ep[ep[:,0]>133000][:,1]),'cierra',r['suficiencia']['cambios'][:1],flush=True)
if len(sys.argv)>3: [print('  ',a,u(a,a+500),'largos',ep[(ep[:,0]>=a)&(ep[:,0]<a+500)][:,1].tolist()) for a in range(0,9000,500)]
