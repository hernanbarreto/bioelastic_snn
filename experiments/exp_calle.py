"""La calle cerrada, ampliación con tamaño por potencia (experiments/calle_criterios.json; README 6.36).

    python experiments/exp_calle.py correr      # con BIOELASTIC_NUCLEO=1
    python experiments/exp_calle.py leer
"""
from __future__ import annotations

import json
import sys

import exp_desafios as X
import numpy as np
from scipy import stats

R = json.loads((X.RAIZ / "experiments" / "calle_criterios.json").read_text())


def correr() -> None:
    X.correr("calle", R["condiciones"], range(*R["semillas"]))


def medidas(r: dict, C: dict) -> dict:
    """Más alto es mejor en las tres."""
    return {"pasos_hasta_dominar_el_cruce": -X.hasta_dominar(r["fases"][1], C),
            "acierto_en_los_primeros_40_al_volver": float(np.mean(r["fases"][2]["primeros"])),
            "pasos_hasta_volver_a_dominar": -X.hasta_dominar(r["fases"][2], C)}


def leer(semillas=None) -> dict:
    C = X.criterios()
    a, b = R["condiciones"]
    A, B = (X.cargar("calle", c, [semillas or R["semillas"]]) for c in (a, b))
    S = sorted(set(A) & set(B))
    out = {"n": len(S), "completa": len(S) == R["semillas"][1] - R["semillas"][0]}
    for k in medidas(A[S[0]], C):
        x, y = (np.array([medidas(M[s], C)[k] for s in S]) for M in (A, B))
        d = x - y
        i = X.ic(d, R["confianza"])
        out[k] = {"con_ramas": abs(float(x.mean())), "default": abs(float(y.mean())), "mejora": float(d.mean()), "ic": i,
                  "mediana": float(np.median(d)), "vidas_mejor_peor_igual": [int((d > 0).sum()), int((d < 0).sum()), int((d == 0).sum())],
                  "wilcoxon_p": float(stats.wilcoxon(d).pvalue) if d.any() else 1.0,
                  "resultado": "gana" if i[0] > 0 else "pierde" if i[1] < 0 else "no se separa de cero"}
    out["nota"] = X.leer_calle(A, B, C)["nota"] | {"pasos": None}
    out["dominan_el_cruce"] = [sum(M[s]["fases"][1]["domina"] for s in S) for M in (A, B)]
    return out


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior("0.3.0")      # medido contra ese default (README 6.37)
    if sys.argv[1] == "correr":
        correr()
    else:
        o = {"ampliacion": leer(), "los_30_que_la_sugirieron": leer([11100, 11130])}
        (X.SALIDA / "informe_calle.json").write_text(json.dumps(o, indent=1, ensure_ascii=False))
        print(json.dumps(X._redondo(o), indent=1, ensure_ascii=False))
