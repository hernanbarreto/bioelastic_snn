import json,glob,numpy as np
def nota(m,q):
    E=q['episodios']
    if m=='pong':
        v=[e[1] for e in q['eventos'][:]]; return np.mean([x==1 for x in v]) if v else np.nan
    if m=='carro': return np.mean([e[3] for e in E]) if E else q['pasos']
    if m in('montana','acrobot'): return np.mean([e[3] for e in E]) if E else np.nan
    if m in('atrapar','buscar'): return np.mean([e[2]>0 for e in E])
    return np.mean([e[2] for e in E])
K=['todo','1','2','12','e','m','em','12m','e12']
for m in('atrapar','pong','buscar','carro','montana','acrobot','breakout'):
    R=[]
    for f in sorted(glob.glob(f'/tmp/co_{m}_*.json')):
        d=json.load(open(f)); R.append([nota(m,d['examen']['mejor'])]+[nota(m,d['cortes'][k]) for k in K[1:]])
    if R:
        R=np.array(R,float); print(m,len(R),{k:(round(float(np.mean(R[:,i])),3)) for i,k in enumerate(K)},'| sin entrada menos todo:',np.round(R[:,4]-R[:,0],2).tolist())
