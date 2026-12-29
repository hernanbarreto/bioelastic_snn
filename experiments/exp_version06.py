"""La 0.6.0 contra la 0.4.0 en memoria y uso de lo aprendido (version06_criterios.json; README 4.2).

    BIOELASTIC_NUCLEO=1 python experiments/exp_version06.py correr mundo,... | leer mundo,...
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import exp_desafios as X
import exp_entera as XE
import exp_recuerdos as Q
import numpy as np

C = json.loads((X.RAIZ / "experiments" / "version06_criterios.json").read_text())
SALIDA = X.RAIZ / "results" / "version06"
X.CONDICIONES["v06"] = {}


def medidas(m: str, L: dict, K: dict) -> dict:
    if not m.startswith("familia"):
        return Q.medidas(m, L, K)
    dom = {s: [X.hasta_dominar(q, K) for q in r["fases"]] for s, r in L.items()}
    return {"pasos_los_tres": ({s: float(sum(d)) for s, d in dom.items()}, -1, False), "pasos_el_tercero": ({s: float(d[2]) for s, d in dom.items()}, -1, False),
            "sabe_al_final": ({s: float(np.mean([v["acierto"] for v in r["sabe_final"].values()])) for s, r in L.items()}, 1, True),
            "gasto_de_aprender": ({s: float(sum(q["energia_aprender"] for q in r["fases"])) for s, r in L.items()}, -1, False)}


if __name__ == "__main__":
    for m in sys.argv[2].split(","):
        S, K = range(*C["semillas"][m]), XE.criterios(m)[1]
        if sys.argv[1] == "correr":
            X.SALIDA = SALIDA
            X.correr(m, list(C["redes"]), S, K)
            continue
        L = {c: {s: json.loads((SALIDA / m / c / f"s{s}.json").read_text()) for s in S} for c in C["redes"]}
        M, out = {c: medidas(m, L[c], K) for c in L}, {}
        print("##", m, len(S), "pares: la 0.6.0 contra la 0.4.0")
        for k, (x, signo, prop) in M["v06"].items():
            T = [s for s in S if np.isfinite(x[s]) and np.isfinite(M["v04"][k][0][s])]
            v = out[k] = X.comparar([x[s] for s in T], [M["v04"][k][0][s] for s in T], signo, techo=prop)
            print(f"  {k:32s} n{v['n']} {v['pieza']:.5g} contra {v['default']:.5g}  mejora {v['mejora']:.5g} [{v['ic'][0]:.5g}, {v['ic'][1]:.5g}] {v['estado']}")
        (SALIDA / f"informe_{m}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
