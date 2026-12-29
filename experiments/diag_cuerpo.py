"""Diseño: qué hace cada acto es del cuerpo de ahora (ramas.cuerpo) y una sola vista no deshace un cambio (ramas.repetido), sobre version07.

    BIOELASTIC_NUCLEO=1 python experiments/diag_cuerpo.py verificar | correr|leer mundo desde hasta brazo,...
Brazos: base (hr_todo), C cuerpo, R repetido, CR los dos. Mundos: los de exp_version07.
"""
import json
import os
import sys
from pathlib import Path

import exp_version07 as V  # noqa: E402,I001
import numpy as np  # noqa: E402

T = V.X.CONDICIONES["hr_todo"]
con = lambda **k: dict(T, ramas=dict(T["ramas"], **k))  # noqa: E731
V.X.CONDICIONES.update(cu_base=T, cu_C=con(cuerpo=True), cu_R=con(repetido=True), cu_CR=con(cuerpo=True, repetido=True))
SAL = Path(V.X.RAIZ) / "results" / "cuerpo"
ALTERNA = "alterna"                                    # dos cuerpos que se turnan: Atrapar derecho e invertido, tres veces cada uno
_correr, _medidas = V.correr, V.medidas


def guion() -> dict:
    K = V.X.criterios()
    at = {"juego": "atrapar", "racha": 40, "tope": 40000, "quedarse": 5000}
    K["desafios"].update(derecho=at, invertido={**at, "actos": [2, 1, 0]})
    K["guiones"][ALTERNA] = {"fases": ["derecho", "invertido"] * 3, "examen": 4000}
    return K


def correr(m, S, B, sal) -> None:
    if m != ALTERNA:
        return _correr(m, S, B, sal)
    V.X.SALIDA = sal
    V.X.correr(m, B, S, guion())


def medidas(m, R) -> dict:
    if m != ALTERNA:
        return _medidas(m, R)
    n = lambda r, k, a: float(np.mean([int(x) for x in r["fases"][k]["intentos"][:a]]))  # noqa: E731
    f = {"primera_40": lambda r: n(r, 0, 40), "cambio_40": lambda r: n(r, 1, 40), "vuelve_10": lambda r: np.mean([n(r, k, 10) for k in range(2, 6)]),
         "vuelve_40": lambda r: np.mean([n(r, k, 40) for k in range(2, 6)]), "final_derecho": lambda r: r["sabe_final"]["derecho"]["acierto"],
         "final_invertido": lambda r: r["sabe_final"]["invertido"]["acierto"], "ramas": lambda r: r["ramas_guardadas"]["total"], "avisos": lambda r: sum(x[1] == "actos" for x in r["ramas"])}
    return {k: ({s: float(g(r)) for s, r in R.items()}, 1, k not in ("ramas", "avisos")) for k, g in f.items()}


def verificar() -> None:
    from verificar_nucleo_necesaria import diferencias
    for m in ("cambio_espejo", V.VUELVE):
        K = V.criterios(V.VUELVE)
        for x in K["desafios"].values():
            if "tope" in x:
                x.update(tope=9000, quedarse=3000)
        if m == "cambio_espejo":
            continue
        K["guiones"][m]["examen"] = 500
        for b in ("cu_C", "cu_R", "cu_CR"):
            r = []
            for motor in "01":
                os.environ["BIOELASTIC_NUCLEO"] = motor
                r.append(json.loads(json.dumps(V.X.vivir_motor(m, b, 90101, K), default=float)))
            d = [x for x in diferencias(*r) if "pasos_por_segundo" not in x]
            print(m, b, "igual" if not d else d[:4], [e[1] for e in r[0]["ramas"]][:16], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "verificar":
        verificar()
    else:
        m, S, B = sys.argv[2], range(int(sys.argv[3]), int(sys.argv[4])), [f"cu_{b}" for b in sys.argv[5].split(",")]
        if sys.argv[1] == "correr":
            correr(m, S, B, SAL)
        R = {b: V.datos(m, b, S, SAL) if m != ALTERNA else {s: json.loads((SAL / m / b / f"s{s}.json").read_text()) for s in S} for b in B}
        Q = {b: medidas(m, R[b]) for b in B}
        print(f"\n== {m}, {len(S)} vidas por brazo")
        for k in Q[B[0]]:
            y = np.array([Q[B[0]][k][0][s] for s in S], float)
            f = []
            for b in B:
                x = np.array([Q[b][k][0][s] for s in S], float)
                d = x - y
                e = 2.28 * np.nanstd(d, ddof=1) / len(S) ** 0.5
                f.append(f"{b[3:]} {np.nanmean(x):.4g}" + ("" if b == B[0] else f" ({np.nanmean(d):+.3g} ± {e:.2g}{'*' if abs(np.nanmean(d)) > e else ''})"))
            print(f"   {k:30s}", "  ".join(f))
