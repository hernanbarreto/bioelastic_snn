import json,sys,os,numpy as np
DE=int(sys.argv[2]) if len(sys.argv)>2 else 0
k=sys.argv[1]; J='atrapar bajo carro montana acrobot'.split()
L=lambda m:{(r:=json.loads(l))['s']:r for l in open(f"m/{m}_{k}.jsonl") if r_ok(l)}
r_ok=lambda l: json.loads(l)["s"]>=DE
top=dict(atrapar=40000,bajo=80000,carro=50000,montana=100000,acrobot=100000)
print('pasos en dominar; fila: juego que aprende. media (diferencia pareada con recién nacida ± 2 errores)[no llega]')
T={}
for b in J:
    n=L(b); f=f'{b:8s} nacida {np.mean([r["dom"][0] for r in n.values()]):6.0f}'
    for a in J:
        if a==b: continue
        r=L(f'{a}__{b}'); S=sorted(n); x=np.array([r[s]['dom'][1] for s in S]); y=np.array([n[s]['dom'][0] for s in S]); d=x-y
        e=2*d.std(ddof=1)/len(S)**.5; T[a,b]=x.mean()/y.mean(); f+=f' | {a} {x.mean():6.0f} ({d.mean():+.0f}±{e:.0f}){"*" if abs(d.mean())>e else ""}[{sum(x>=top[b])}]'
    print(f)
print('media geométrica de las veces que tarda', round(float(np.exp(np.mean(np.log(list(T.values()))))),2))
