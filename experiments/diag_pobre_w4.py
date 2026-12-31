"""W4 con el examen también en deuda (QMSAVCP), 3 000 pares sobre vidas ya leídas de base: diseño."""
import json
import sys

import numpy as np

sys.argv = ["x", "nada", ""]
import diag_memoria as D, diag_cuerpo as C
V=C.V; D.brazo=D.J.brazo=V.A.brazo=V.A.J.brazo=lambda b:dict(V.X.CONDICIONES[b]); O=C.V.X.RAIZ/"results"/"pobre"/"w4"
S=range(310000,313000); R={}
B="/home/claude/wt/memoria07b/results/examen_sabe/w4/base/"
for s in S:
    f=O/"QMSAVCP"/f"s{s}.json"
    if not f.exists(): D.J.N.XF._guardar(f,D.vida("w4","cu_QMSAVCP",s))
    R[s]=json.loads(f.read_text())
b={s:json.load(open(f"{B}s{s}.json")) for s in S}
for k in b[310000]:
    x=np.array([R[s][k]-b[s][k] for s in S],float); x=x[np.isfinite(x)]; print(f"w4 {k:18s} base {np.nanmean([b[s][k] for s in S]):.5g} con pobre {np.nanmean([R[s][k] for s in S]):.5g}  {x.mean():+.4g} ± {2.24*x.std(ddof=1)/len(x)**.5:.2g}",flush=True)
