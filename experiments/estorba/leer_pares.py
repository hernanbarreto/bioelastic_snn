import json,sys,numpy as np
m,A,B=sys.argv[1:4]
L=lambda k:{(r:=json.loads(l))['s']:r for l in open(f'd/{m}_{k}.jsonl')}
a,b=L(A),L(B); S=sorted(a.keys()&b.keys())
def med(r):
    o={}
    for k,v in r.items():
        if isinstance(v,(int,float)) and k not in('s','segundos'): o[k]=v
    if 'dom' in r:
        o['domina, suma de las primeras']=sum(r['dom'][:3]); n=len(r['ac']); q=[x for x in range(n) if x>=3]
        o['acierto en la vida']=np.mean(r['ac']); 
        if q: o['acierto al volver']=np.mean([r['ac'][x] for x in q]); o['primeros 40 al volver']=np.mean([r['p40'][x] for x in q])
        for g in dict.fromkeys(r['nom']):
            o['vida '+g]=np.mean([x for x,y in zip(r['ac'],r['nom']) if y==g])
        for g,v in r['final'].items(): o['final '+g]=v
    return o
X,Y=[med(a[s]) for s in S],[med(b[s]) for s in S]
d_=sum({k:v for k,v in a[s].items() if k!='segundos'}!={k:v for k,v in b[s].items() if k!='segundos'} for s in S)
print(f'== {m}: {B} contra {A}, {len(S)} pares, cambian {d_}')
for k in X[0]:
    x,y=np.array([v[k] for v in X],float),np.array([v[k] for v in Y],float); d=y-x; e=2*d.std(ddof=1)/len(S)**.5
    if d.any(): print(f'   {k:32s} {x.mean():.5g} a {y.mean():.5g}  ({d.mean():+.3g} ± {e:.2g}){" *" if abs(d.mean())>e else ""}')
