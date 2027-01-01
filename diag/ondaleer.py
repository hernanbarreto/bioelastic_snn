import json,sys,numpy as np
# después de dominar (40 seguidos): ¿cruza la onda?, ¿cuánto?, y el acierto por bloques de 40 con cruces antes o sin cruces, a igual altura
def lee(m,b,modo='0'): return [json.loads(l) for l in open(f'/tmp/onda/{modo}/{m}_{b}.jsonl')]
def sabe(I,n=40):
    c=0
    for i,x in enumerate(I):
        c=c+1 if x=='1' else 0
        if c==n: return i+1
if __name__=='__main__':
    for m,b in [a.split(':') for a in sys.argv[1:]]:
        R=lee(m,b); print(f'\n== {m} {b}: {len(R)} vidas'); n=0; nac=[]; tarde=[]; P={}
        for r in R:
            for h,F in enumerate(r['fases']):
                I=F['intentos']; T=F['t1']-F['t0']; paso=T/max(len(I),1); d=sabe(I)
                if d is None: continue
                td=d*paso; C=[c for c in r['cruces'] if c[0]==h and c[1]>td+100]; k=sum(c[4] for c in C); g=P.setdefault((h,F['nombre']),[])
                fin=I[d:]; prim=min((c[1] for c in C),default=None)
                peor=min((fin[i:i+40].count('1') for i in range(0,max(1,len(fin)-39),40)),default=None) if len(fin)>=40 else None
                g.append((r['s'],k,prim,fin.count('1')/max(1,len(fin)),peor,fin[-40:].count('1')/max(1,len(fin[-40:])) if fin else np.nan))
        for (h,n),g in sorted(P.items()):
            a=[x for x in g if x[1]>=40]; c=[x for x in g if x[1]==0]; q=[x for x in g if 0<x[1]<40]; f=lambda z,i:round(float(np.nanmean([x[i] for x in z])),4) if z else None
            print(f'  fase {h} {n}: {len(g)} dominan; después de dominar no cruza {len(c)}, cruza poco {len(q)}, mucho(40+) {len(a)} | acierto después: no {f(c,3)} poco {f(q,3)} mucho {f(a,3)} | últimos 40: no {f(c,5)} poco {f(q,5)} mucho {f(a,5)} | peor bloque<34: no {sum(x[4] is not None and x[4]<34 for x in c)} poco {sum(x[4] is not None and x[4]<34 for x in q)} mucho {sum(x[4] is not None and x[4]<34 for x in a)}')
            print('      más cruces:',[(x[0],x[1],round(x[2]),round(x[3],3),x[4]) for x in sorted(a,key=lambda x:-x[1])[:6]])
