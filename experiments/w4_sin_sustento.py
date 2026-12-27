"""W4: la pieza sin la cuenta de sustento (`sil`), contra el default 0.3.0 y contra la forma corregida, en las 272
semillas de la confirmación. Las 136 de la medición se leyeron antes (w4_sin_sustento_136.json) y se extendió para resolver la duda.

    PIEZA=sil FORMA=sus python experiments/w4_sin_sustento.py

Control agregado después de leer la medición: descriptivo, no decide. El daño de `sil` en W4 se había medido contra el default que no duerme
(README 6.35); acá las tres redes duermen y comparten semilla. Vidas en results/progreso/w4_nucleo/.
"""
import json

import confirmar_sustento_w4 as K
import numpy as np

M, N = K.M, K.N
S = K.SEM
M.P.w4(["sil"], S, sueno=M.SUENO_DEFECTO)
V = {c: [N._hecho(f"{N.PREFIJO}_{c}_s{s}") for s in S] for c in ("base", "sil", "sus")}
out = {"n": len(S)}
for a, b in (("sil", "base"), ("sus", "sil"), ("sus", "base")):
    for k in ("vida", "pred_real_acierto"):
        x, y = (np.array([float(r[k]) for r in V[c]]) for c in (a, b))
        out[f"{a}_menos_{b}:{k}"] = {"a": float(x.mean()), "b": float(y.mean()), "dif": float((x - y).mean()), "ic975": M.ic(x - y, 0.975)}
    t = [np.array([r["vida"] < 8000 for r in V[c]]) for c in (a, b)]
    q = M.comparar(np.zeros(len(S)), np.zeros(len(S)), *t)
    out[f"{a}_menos_{b}:mueren_antes_8000"] = {"a": int(t[0].sum()), "b": int(t[1].sum()), "solo_a": q["mcnemar_solo_a"],
                                               "solo_b": q["mcnemar_solo_b"], "p_mas_en_a": q["p_a_mejor"]}
M.C._guardar(M.P.SALIDA / "w4_sin_sustento.json", out)
print(json.dumps(out, indent=1))
