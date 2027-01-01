"""Cuánto de lo que tarda de más es notar que es otro juego (hasta que empieza una rama) y cuánto aprender después. etapas.py LLAVES DESDE"""
import json,sys,numpy as np
k,DE=sys.argv[1],int(sys.argv[2]); J='atrapar bajo carro montana acrobot'.split(); A=[];n_=0
R=lambda f:{r['s']:r for r in map(json.loads,open(f)) if r['s']>=DE}
for b in J:
    N=R(f'm/{b}_{k}.jsonl'); fila=[]
    for a in J:
        if a==b: continue
        for s,r in R(f'm/{a}__{b}_{k}.jsonl').items():
            t0,D,y=r['t0'][1],r['dom'][1],N[s]['dom'][0]; ap=[t+4000-t0 for t,q,_ in r['R'] if q=='aprende' and t0<=t+4000<t0+D]; n_+=1
            p=None;pr=0
            for t,q,_ in r['R']:
                t+=4000-t0
                if t<0 or t>=D: continue
                if p is not None: pr+=t-max(p,ap[0] if ap else 0) if ap and t>ap[0] else 0; p=None
                if q=='prueba': p=t
            if ap: A.append((b,a,ap[0],D-ap[0],pr,y,D))
X=np.array([v[2:] for v in A],float); m=X.mean(0)
print(f'{k}: {len(A)} de {n_} vidas empiezan una rama; medias: notar {m[0]:.0f}, después {m[1]:.0f} (de eso, probando guardadas {m[2]:.0f}), recién nacida {m[3]:.0f}')
g=lambda v: float(np.exp(np.mean(np.log(v))))
print('   razón entera %.2f; si notar fuera gratis %.2f; si además no probara guardadas %.2f'%(g(X[:,4]/X[:,3]),g(X[:,1]/X[:,3]),g(np.maximum(X[:,1]-X[:,2],1)/X[:,3])), '| mediana de notar',np.median(X[:,0]))
for b in J:
    q=np.array([v[2:] for v in A if v[0]==b],float); print(f'   {b:8s} notar {q[:,0].mean():.0f} después {q[:,1].mean():.0f} probando {q[:,2].mean():.0f} nacida {q[:,3].mean():.0f}')
