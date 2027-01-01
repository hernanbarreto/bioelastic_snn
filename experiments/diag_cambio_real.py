import sys; sys.path.insert(0,"/home/claude/wt/vara2/experiments"); sys.argv=["x","nada",""]
import diag_cuerpo as C, numpy as np
V=C.V; S=range(161000,161040); B=["X2","nomi","node","nova"]
C.correr("cambio_espejo",S,[f"cu_{b}" for b in B],C.SAL)
import json
for b in ["base","QMSAVC",*B]:
    x=np.array([json.loads((C.SAL/"cambio_espejo"/f"cu_{b}"/f"s{s}.json").read_text())["volver_40"] for s in S]); y=np.array([json.loads((C.SAL/"cambio_espejo"/f"cu_{b}"/f"s{s}.json").read_text())["cambio_40"] for s in S]); print(b,"volver_40 %.3f"%x.mean(),"vidas bajo 0.7:",int((x<.7).sum()),"| cambio_40 %.3f"%y.mean(),"bajo 0.7:",int((y<.7).sum()))
