import sys,os,json,pathlib; W=os.path.abspath(__file__+'/../..'); os.environ.update(OPENBLAS_CORETYPE='Haswell',OPENBLAS_NUM_THREADS='1',BIOELASTIC_NUCLEO='1'); sys.path[:0]=[W,W+'/experiments']
import diag_cuerpo as D, exp_camino as C
q=sys.argv[1]; S=pathlib.Path(W)/'results'/'porta_piezas'; S.mkdir(exist_ok=True)
if q=='camino': C.correr(range(42000,42030),['cu_ZL','cu_ZLb','cu_ZLmb'],S/'camino',{'quiere': {**C.VIDAS, **C.CAUSA}['quiere']}); C.leer(range(42000,42030),['cu_ZL','cu_ZLb','cu_ZLmb'],S/'camino',{'quiere': {**C.VIDAS, **C.CAUSA}['quiere']})
if q=='espejo':
    import numpy as np; V=D.V; m='pong_espejo'; V.correr(m,range(168000,168030),['cu_ZL','cu_ZLm','cu_ZLmb'],S)
    for b in ('cu_ZLm','cu_ZLmb'):
        R={c:V.datos(m,c,range(168000,168030),S) for c in ('cu_ZL',b)}; M={c:V.medidas(m,r) for c,r in R.items()}; print(b,'cambian de actos',{c:sum(V.cambios(m,r)>0 for r in x.values()) for c,x in R.items()})
        for k,(d,sg,t) in M[b].items():
            x=np.array([d[s]-M['cu_ZL'][k][0][s] for s in d],float); print('  ',k,round(float(np.mean(list(M['cu_ZL'][k][0].values()))),3),'a',round(float(np.mean(list(d.values()))),3),'%+.3f ± %.3f'%(np.nanmean(x),2*np.nanstd(x,ddof=1)/len(x)**.5))
if q=='motores':
    K=C.criterios(42000,'quiere'); n=('segundos','motor','codigo','cond','pasos_por_segundo','con_mapa')
    z=lambda r:{k:z(v) for k,v in r.items() if k not in n} if isinstance(r,dict) else [z(v) for v in r] if isinstance(r,list) else r
    j=lambda r:z(json.loads(json.dumps(r,default=float))); a,b=j(C.X.vivir('quiere','cu_ZLmb',42000,K)),j(C.X.vivir_nucleo('quiere','cu_ZLmb',42000,K)); print('camino, Python y Rust iguales:',a==b,[k for k in a if a[k]!=b.get(k)])
