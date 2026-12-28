# lee los mundos COMPLETOS de la confirmación de la 0.6.0: python3 lee06.py mundo ...
import json,pathlib,sys,numpy as np
from scipy import stats
b=pathlib.Path('/home/claude/wt/reposo06/results/conjunta/confirma')
C={m.name:sorted(sum(1 for _ in a.glob('*.json')) for a in m.iterdir()) for m in b.iterdir()}; print(C)
for m in sys.argv[1:]:
    L={a.name:{f.stem:json.loads(f.read_text()) for f in a.glob('*.json')} for a in (b/m).iterdir()}
    n=min(map(len,L.values()))
    if n!=max(map(len,L.values())): print(m,'incompleto'); continue
    ks=[k for k,v in next(iter(L['todo'].values())).items() if isinstance(v,(int,float)) and k not in('semilla','segundos','E')]
    for y in [q for q in('v05','sin_premio','sin_horizonte','sin_repaso','sin_azar') if q in L]:
        print('==',m,'todo contra',y,'n',n)
        for k in ks:
            s=sorted(set(L['todo'])&set(L[y])); z=np.array([(L['todo'][i].get(k) or 0)-(L[y][i].get(k) or 0) for i in s],float); h=stats.t.ppf(.9875,len(z)-1)*z.std(ddof=1)/len(z)**.5
            if y=='v05' or abs(z.mean())>h: print(f"   {k}: {np.mean([L['todo'][i].get(k) or 0 for i in s]):.5g} contra {np.mean([L[y][i].get(k) or 0 for i in s]):.5g}  {z.mean():+.4g} [{z.mean()-h:.4g}, {z.mean()+h:.4g}]{' *' if abs(z.mean())>h else ''}")
