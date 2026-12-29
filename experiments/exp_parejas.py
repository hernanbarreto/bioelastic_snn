"""Qué actos se oponen: dicho por el cuerpo, aprendido de lo que hacen, o mal dicho (parejas.py; registro 6.44).

    exp_parejas.py correr|leer mundo[,mundo] a b [base]        base: hr, hr_actos (guiones, permutados y juegos sueltos) o hr_nunca (elegir)

Brazos: <base>; <base>_apr, aprendido; y <base>_mal, uno de los dos pares equivocados de tres actos, (0, 1) con semilla par y (1, 2) con impar. Diseño: no decide nada.
"""
from __future__ import annotations

import sys

import exp_version07 as V  # noqa: I001  primero: prepara el núcleo
import numpy as np

SAL, X = V.X.RAIZ / "results" / "parejas", V.X
_datos, _medidas = V.datos, V.medidas


def datos(m, c, S, sal=SAL):
    return {s: r for s in S for r in [_datos(m, c + str(s % 2) if c.endswith("_mal") else c, [s], sal).get(s)] if r}


def medidas(m, D):
    out = _medidas(m, D)
    if m.startswith("familia"):                 # lo que sabe al final de cada juego, y si lo recuerda
        out.update({f"sabe_al_final, {n}": ({s: r["sabe_final"][n]["acierto"] for s, r in D.items()}, 1, True) for n in next(iter(D.values()))["sabe_final"]})
        out.update({f"primeros 40, {f['nombre']}": ({s: float(np.mean([int(x) for x in r["fases"][i]["intentos"][:40]])) if "intentos" in r["fases"][i] else float(np.mean(r["fases"][i]["primeros"][:40]))
                                                     for s, r in D.items()}, 1, True) for i, f in enumerate(next(iter(D.values()))["fases"])})
    return out


V.datos, V.medidas = datos, medidas
if __name__ == "__main__":
    base = sys.argv[5] if len(sys.argv) > 5 else "hr"
    S = list(range(int(sys.argv[3]), int(sys.argv[4])))
    for m in sys.argv[2].split(","):
        if sys.argv[1] == "correr":
            V.correr(m, S, [base, base + "_apr"], SAL)
            if m != "w4":
                for i in (0, 1):
                    V.correr(m, [s for s in S if s % 2 == i], [f"{base}_mal{i}"], SAL)
        else:
            B = [base, base + "_apr"] + (["" + base + "_mal"] if m != "w4" else [])
            V.leer(m, S, B, [(b, base) for b in B[1:]] + ([(B[1], B[2])] if len(B) > 2 else []), SAL)
