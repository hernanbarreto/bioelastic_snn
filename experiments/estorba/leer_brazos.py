import json,sys,numpy as np
# razón pareada de cada brazo contra el primero, por par y en total
K=sys.argv[2:]; DE=int(sys.argv[1]); J='atrapar bajo carro montana acrobot'.split()
L=lambda m,k:{r['s']:r['dom'][1] for r in map(json.loads,open(f'm/{m}_{k}.jsonl')) if r['s']>=DE}
T={k:{} for k in K[1:]}
for b in J:
    for a in J:
        if a==b: continue
        x=L(f'{a}__{b}',K[0])
        for k in K[1:]:
            y=L(f'{a}__{b}',k)
            for s in x.keys()&y.keys(): T[k].setdefault(s,{})[f'{a}__{b}']=np.log(y[s]/x[s])
for k in K[1:]:
    v=np.array([np.mean(list(d.values())) for d in T[k].values() if len(d)==20]); e=2*v.std(ddof=1)/len(v)**.5
    print(k,'semillas',len(v),'razón %.2f [%.2f, %.2f]'%tuple(np.exp([v.mean(),v.mean()-e,v.mean()+e])))
    P={p:[d[p] for d in T[k].values() if p in d] for p in next(iter(T[k].values()))}
    print('    ',{p:round(float(np.exp(np.mean(q))),2) for p,q in P.items()})
