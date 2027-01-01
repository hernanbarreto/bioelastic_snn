import sys,os,json; os.environ['BIOELASTIC_NUCLEO']='1'; os.environ['CORTES']='1'
import diag_cuerpo as C, numpy as np
from bioelastic.mundo import nucleo as N
X=C.V.X; assert '/tmp/rivN' in N.__file__
import bancos060 as BC
P={'carro':50000,'montana':100000,'acrobot':200000,'atrapar':50000,'pong':100000,'breakout':200000,'buscar':50000}
def nota(m,q):
    E=q['episodios']; 
    if m=='pong': return None
    if m in('carro','acrobot','montana'): return float(np.mean([e[3] for e in E])) if E else float(q['pasos'])
    return None
m,a,b=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
for s in range(a,b):
    k=dict(X.CONDICIONES['hr_todo'])
    if m=='buscar':
        from bioelastic.mundo.buscar import Interfaz; k={**k,'marco_ejes':tuple(Interfaz.OPUESTOS),'marco':3.0}
    else: k=X.con_cuerpo(k,m)
    r=N.vida(m,s,P[m],cerebro=k,examen=4000)
    json.dump({'examen':r['examen'],'cortes':r['cortes']},open(f'/tmp/co_{m}_{s}.json','w'))
    if s==a: print(m,{q:(v['episodios'][:2],len(v['episodios']),[z for z in v if z not in('episodios',)]) for q,v in {'mejor':r['examen']['mejor']}.items()})
    print(m,s,{q:nota(m,v) for q,v in {'todo':r['examen']['mejor'],**r['cortes']}.items()},flush=True)
