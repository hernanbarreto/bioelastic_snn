import json,numpy as np
from pathlib import Path
CAP={'carro':500,'montana':200,'acrobot':500}; MIT={'carro':50000,'montana':100000,'acrobot':200000}
for m in ('carro','montana','acrobot'):
    D={q.name:{int(f.stem[1:]):json.loads(f.read_text()) for f in q.glob('s*.json')} for q in sorted((Path('/tmp/vc')/m).glob('*'))}
    if 'nada' not in D: continue
    def med(r):
        ep=np.array(r['ep']); fin=ep[ep[:,0]>=.75*MIT[m]]; ex=np.mean([e[0] for e in r['mejor']]) if r['mejor'] else 4000
        k=20; L=ep[:,1]; ok=L>=475 if m=='carro' else (ep[:,2]==1)&(L<=(150 if m=='montana' else 150)); d=next((int(ep[i,0]) for i in range(k,len(L)) if ok[i-k:i].mean()>=.8),MIT[m])
        return [fin[:,1].mean(),ex,d]
    for q,R in D.items():
        if not R: continue
        S=sorted(set(R)&set(D['nada'])); x=np.array([med(R[s]) for s in S]); y=np.array([med(D['nada'][s]) for s in S]); d=x-y; e=1.96*d.std(0,ddof=1)/len(S)**.5 if len(S)>2 else d[0]*0
        print(m,q,len(S),'| último cuarto',x[:,0].mean().round(1),f'({d[:,0].mean():+.1f} ± {e[0]:.1f})','| examen sin azar',x[:,1].mean().round(1),f'({d[:,1].mean():+.1f} ± {e[1]:.1f})','| lo domina en',x[:,2].mean().round(0),f'({d[:,2].mean():+.0f} ± {e[2]:.0f})')
# para la página
out=[]
for m,nom in (('carro','CartPole'),('montana','MountainCar'),('acrobot','Acrobot')):
    D={q.name:{int(f.stem[1:]):json.loads(f.read_text()) for f in q.glob('s*.json')} for q in (Path('/tmp/vc')/m).glob('*')}
    D={k:v for k,v in D.items() if v}
    if not {'nada','1','2','h'}<=set(D): continue
    S=sorted(set.intersection(*[set(v) for v in D.values()])); MI=MIT[m]
    def dm(r):
        L=np.array(r['ep']); k=20; ok=L[:,1]>=475 if m=='carro' else L[:,2]==1; v=.8 if m=='carro' else 1.0; return next((int(L[i,0]) for i in range(k,len(L)) if ok[i-k:i].mean()>=v),MI)
    b={}; y=np.array([dm(D['nada'][s]) for s in S],float)
    for q in D: x=np.array([dm(D[q][s]) for s in S],float); d=x-y; e=1.96*d.std(ddof=1)/len(S)**.5; b[q]={'domina':float(x.mean()),'dif':float(d.mean()),'mas':float(e),'mal':bool(d.mean()>e and q!='nada'),'nunca':int((x>=MI).sum())}
    out.append({'juego':nom,'n':len(S),'brazos':b}); z=lambda q:np.array([dm(D[q][s]) for s in S],float)
    for q in('1','2'): d=z(q)-z('h'); print(nom,q,'contra media y media',round(d.mean()),'±',round(1.96*d.std(ddof=1)/len(S)**.5))
json.dump(out,open('/tmp/vidas_sin_datos.json','w'))
print({g['juego']:{k:(round(v['domina']),v['nunca']) for k,v in g['brazos'].items()} for g in out})
