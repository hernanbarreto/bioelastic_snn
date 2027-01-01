import json,sys,numpy as np
L=lambda f:{(r:=json.loads(l))['s']:r['dom'][-1] for l in open(f)}
for m in sys.argv[1].split(','):
    b=L(f'd/{m}_0.jsonl')
    for k in sys.argv[2].split(','):
        try: a=L(f'd/{m}_{k}.jsonl')
        except FileNotFoundError: continue
        S=sorted(a.keys()&b.keys()); d=np.array([a[s]-b[s] for s in S]); print(f'{m:12s} {k:10s} {len(S)} {np.mean([b[s] for s in S]):.0f} a {np.mean([a[s] for s in S]):.0f} mediana {np.median([a[s] for s in S]):.0f} dif {d.mean():+.0f} ± {2*d.std(ddof=1)/len(S)**.5:.0f}')
