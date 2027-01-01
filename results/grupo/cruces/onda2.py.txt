import json,sys,numpy as np
from ondaleer import lee,sabe
from scipy.stats import binomtest
def bloques(r,h,F):
    I=[int(x) for x in F['intentos']]; d=sabe(F['intentos']); 
    if d is None: return None
    N=(len(I)-d)//40; a=[sum(I[d+40*j:d+40*j+40]) for j in range(N)]; t=[9*(d+40*j) for j in range(N+1)]; c=[sum(z[4] for z in r['cruces'] if z[0]==h and t[j]<=z[1]<t[j+1]) for j in range(N)]
    return a,c
b=sys.argv[1]; m=sys.argv[2] if len(sys.argv)>2 else 'cambio'; R0=lee(m,b,'0')
# racha: primer bloque con 10+ cruces después de dominar; lo anterior sin cruces
A=[];ctrl={}
for r in R0:
    for h,F in enumerate(r['fases']):
        q=bloques(r,h,F)
        if not q: continue
        a,c=q; j=next((i for i,x in enumerate(c) if x>=10),None)
        for i in range(len(a)):
            if sum(c[:i+1])==0: ctrl.setdefault(i,[]).append(a[i])
        if j is not None and j>=1 and sum(c[:j])==0: A.append((r['s'],h,j,a,c))
print(b,'fases con arranque limpio (ningún cruce hasta j, después 10+):',len(A))
for k in range(-3,4):
    x=[a[j+k] for _,_,j,a,c in A if 0<=j+k<len(a)]; y=[np.mean(ctrl[j+k]) for _,_,j,a,c in A if 0<=j+k<len(a) and j+k in ctrl]
    print(f'   bloque {k:+d} respecto del primer cruce: acierta {np.mean(x):.2f} de 40, sin cruces al mismo bloque {np.mean(y):.2f}, con menos de 34: {sum(z<34 for z in x)} de {len(x)}')
# al revés: después de un bloque malo sin cruces previos, ¿arranca a cruzar más?
B={0:[0,0],1:[0,0]}
for r in R0:
    for h,F in enumerate(r['fases']):
        q=bloques(r,h,F)
        if q:
            a,c=q
            for j in range(len(a)-1):
                if sum(c[:j+1])==0: z=B[int(a[j]<=37)]; z[1]+=1; z[0]+=c[j+1]>=10
print('   arranca a cruzar en el bloque siguiente: tras uno bueno (38+)',B[0],'tras uno con 3 o más fallas',B[1])
for modo in sys.argv[3:]:
    R1={r['s']:r for r in lee(m,b,modo)}; S=[r for r in R0 if r['s'] in R1]; print(f'  regla {modo} contra como es, {len(S)} vidas')
    for h in range(len(S[0]['fases'])):
        g=lambda r,f:f(r['fases'][h]['intentos'],r)
        for n,f in (('primeros 40',lambda I,r:I[:40].count('1')/40),('pasos hasta dominar',lambda I,r:9*(sabe(I) or len(I))),('acierto después de dominar',lambda I,r:np.nan if not sabe(I) else I[sabe(I):].count('1')/max(1,len(I)-sabe(I))),('bloques de 40 con menos de 34',lambda I,r:np.nan if not sabe(I) else sum(I[i:i+40].count('1')<34 for i in range(sabe(I),len(I)-39,40))),('cruces después de dominar',lambda I,r:sum(z[4] for z in r['cruces'] if z[0]==h and z[1]>9*(sabe(I) or 0)+100))):
            x,y=np.array([g(r,f) for r in S],float),np.array([g(R1[r['s']],f) for r in S],float); d=y-x; e=2.28*np.nanstd(d,ddof=1)/np.isfinite(d).sum()**.5
            print(f"     fase {h} {n:32s} {np.nanmean(x):9.4g} a {np.nanmean(y):9.4g} ({np.nanmean(d):+.3g} ± {e:.2g}){' *' if abs(np.nanmean(d))>e else ''}  mejora {int((d>0).sum())} empeora {int((d<0).sum())}")
