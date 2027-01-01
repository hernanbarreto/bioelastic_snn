# cuenta por dónde pasa la onda. uso: ONDA_MODO=m onda.py mundo brazo,... desde hasta segundos   -> /tmp/onda/<modo>/<mundo>_<brazo>.jsonl (retoma)
import os,sys,json,time,ctypes
os.environ['BIOELASTIC_NUCLEO']='1'; sys.path[:0]=['/home/claude/wt/tomografo/experiments']
import tomografo as T
import diag_cuerpo as DC, exp_actos as EA, numpy as np
from bioelastic.mundo import nucleo
X,V=DC.V.X,DC.V; modo=os.environ.get('ONDA_MODO','0'); m=sys.argv[1]; fin=time.time()+float(sys.argv[5])
def K():
    if m=='cambio':
        K=X.criterios(); at={"juego":"atrapar","racha":40,"tope":40000,"quedarse":10000}; K["desafios"].update(propio=at,cambiado={**at,"tope":20000,**EA.CAMBIO["espejo"]}); K["guiones"]["cambio"]={"fases":["propio","cambiado","propio"],"examen":4000}; return K
    return DC.PROPIOS[m]() if m in DC.PROPIOS else V.criterios(m)
k=K() if m not in('montana','carro','atrapar','pong','acrobot') else None
L=nucleo.biblioteca(); L.onda_cuenta.argtypes=[ctypes.c_void_p,ctypes.c_size_t]; L.onda_cuenta.restype=ctypes.c_size_t
buf=np.zeros((400000,5),np.uint32)
def etiquetas(d):
    e={}; i=int(d.get('desde') or 0)
    for g in T.grupos_ojo(d['juego']):
        for _ in range(g['n']): e[i]=g['nombre']; i+=1
    return e
os.makedirs(f'/tmp/onda/{modo}',exist_ok=True)
for s in range(int(sys.argv[3]),int(sys.argv[4])):
    for b in sys.argv[2].split(','):
        f=f'/tmp/onda/{modo}/{m}_{b}.jsonl'; ya={json.loads(l)['s'] for l in open(f)} if os.path.exists(f) else set()
        if s in ya: continue
        if time.time()>fin: print('sin tiempo en',s,b); sys.exit()
        L.onda_cuenta(buf.ctypes.data,0); t=time.time()
        if k: r=X.vivir_motor(m,'cu_'+b,s,k)
        else: r=V.A.vida(m,'cu_'+b,s)
        n=L.onda_cuenta(buf.ctypes.data,len(buf)); Q=buf[:n].tolist(); o=dict(s=s,n=n,todas=int(sum(q[3] for q in Q)),seg=round(time.time()-t,1))
        if k:
            o['fases']=[dict(nombre=F['nombre'],t0=F['t0'],t1=F['t1'],juego=k['desafios'][F['nombre']]['juego'],intentos=F['intentos'],domina=F.get('domina')) for F in r['fases']]; o['sabe_final']={a:z['acierto'] for a,z in (r.get('sabe_final') or {}).items()}; C=[]; raras=0
            E=[etiquetas({**k['desafios'][F['nombre']]}) for F in r['fases']]
            for B,v,i,c,p in Q:
                h=max(j for j,F in enumerate(r['fases']) if F['t0']<=max(p,0)); e=E[h]
                if e.get(v)!=e.get(i): C.append([h,p-r['fases'][h]['t0'],v,i,c])
                raras+=v not in e or i not in e
            o['cruces'],o['raras']=C,raras
        else: o['r']={a:z for a,z in r.items() if isinstance(z,(int,float))}; o['filas']=[q for q in Q]
        open(f,'a').write(json.dumps(o)+'\n'); print(m,b,s,o['seg'],'s onda',o['todas'],'cruces',sum(c[4] for c in o.get('cruces',[])),'primero',o.get('cruces',[None])[:1],'raras',o.get('raras'),[F['intentos'][:40].count('1') for F in o.get('fases',[])],flush=True)
