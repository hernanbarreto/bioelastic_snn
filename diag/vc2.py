import sys,os,json; os.environ['BIOELASTIC_NUCLEO']='1'
import diag_cuerpo as C, numpy as np
from bioelastic.mundo import nucleo as N
X=C.V.X; assert '/tmp/neuN' in N.__file__
P={'carro':50000,'montana':100000,'acrobot':200000}
m,a,b=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); q=os.environ.get('VIDA_CORTA','')
from pathlib import Path; D=Path('/tmp/vc')/m/(q or 'nada'); D.mkdir(parents=True,exist_ok=True)
for s in range(a,b):
    f=D/f's{s}.json'
    if f.exists(): continue
    r=N.vida(m,s,P[m],cerebro=X.con_cuerpo(dict(X.CONDICIONES['hr_todo']),m),examen=4000)
    f.write_text(json.dumps({'ep':[[e[0],e[3],int(e[4])] for e in r['episodios']],'mejor':[[e[3],int(e[4])] for e in r['examen']['mejor']['episodios']],'azar':[[e[3],int(e[4])] for e in r['examen']['azar']['episodios']],'gasto':r['gasto']}))
print(m,q or 'nada',a,b,'listo',flush=True)
