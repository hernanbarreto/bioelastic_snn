import os,sys
os.environ.update(BIOELASTIC_SORTEOS="1",BIOELASTIC_NUCLEO="1",OPENBLAS_CORETYPE="Haswell",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
sys.path[:0]=["/home/claude/wt/desvio","/home/claude/wt/desvio/experiments"]; sys.dont_write_bytecode=True
import json, numpy as np
from bioelastic.mundo import nucleo
V=[]
for s in range(151600,151612):
    r=nucleo.vida("breakout",s,300_000,examen=30_000)
    V.append({k:float(np.mean([e[2] for e in x["episodios"]])) for k,x in r["sorteos"].items()}|{"mejor":float(np.mean([e[2] for e in r["examen"]["mejor"]["episodios"]]))})
    print(s,{k:round(v,1) for k,v in V[-1].items()},flush=True)
json.dump(V,open("/tmp/camino/v/sorteo_breakout.json","w"))
for k in V[0]: d=[v[k]-v["0"] for v in V]; print(k,round(np.mean([v[k] for v in V]),2),"contra hoy",round(np.mean(d),2),"±",round(2.2*np.std(d,ddof=1)/len(d)**.5,2))
