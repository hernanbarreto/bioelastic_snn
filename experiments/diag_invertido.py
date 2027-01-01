"""Diseño: notar que los mandos se invirtieron en Pong contando solo lo que se movió (ramas.actos con mueve; actos.py).

    BIOELASTIC_NUCLEO=1 python experiments/diag_invertido.py mundo desde hasta carpeta brazo,...
"""
import sys
from pathlib import Path

import exp_version07 as V  # noqa: I001  primero: prepara el entorno del núcleo antes de NumPy
import numpy as np

X = V.X
T = X.CONDICIONES["hr_todo"]
X.CONDICIONES["mueve"] = {**T, "ramas": {**T["ramas"], "mueve": True}}
# lo mismo sobre el candidato: el examen, los mapas de cada rama, probar las que alguna vez lo vieron y despertar si va a aprender algo que no conoce
S_ = {"evidencia": True, "examina": True, "llena": True, "descansa": True, "mejorando": True, "ya": True, "cierra": True}
C_ = {**T, "suficiencia": S_, "reparte_sabe": True, "ramas": {**T["ramas"], "mapas": True, "termina": True, "vieron": True, "despierta": True}}
X.CONDICIONES.update(conjunta=C_, conjunta_mueve={**C_, "ramas": {**C_["ramas"], "mueve": True}})


def main(m: str, a: int, b: int, sal: Path, B: list[str]) -> None:
    S = range(a, b)
    V.correr(m, S, B, sal)
    D = {c: V.datos(m, c, S, sal) for c in B}
    print("##", m, len(S), "vidas;", "cambia de actos, vidas:", {c: sum(V.cambios(m, r) > 0 for r in d.values()) for c, d in D.items()}, "veces:", {c: round(float(np.mean([V.cambios(m, r) for r in d.values()])), 2) for c, d in D.items()})
    M = {c: V.medidas(m, d) for c, d in D.items()}
    for k, (_, signo, prop) in M[B[0]].items():
        x = {c: np.array([M[c][k][0][s] for s in S]) for c in B}
        for c in B[1:]:
            q = X.comparar(list(x[c]), list(x[B[0]]), signo, techo=prop)
            print(f"  {k:28s} {B[0]} {q['default']:10.3f}  {c} {q['pieza']:10.3f}  mejora {q['mejora']:+.3f} [{q['ic'][0]:+.3f}, {q['ic'][1]:+.3f}]")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]), sys.argv[5].split(","))
