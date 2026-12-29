"""Examinarse antes de darse por sabida, sobre la red de version07 (experiments/examen_sabe_criterios.json; registro 6.44).

    BIOELASTIC_NUCLEO=1 python experiments/exp_examen_sabe.py correr|leer w4|mundo,...

Una vida por archivo, en results/examen_sabe/<mundo>/<brazo>/; retoma. Solo se lee la tanda completa.
"""
from __future__ import annotations

import json
import sys

import diag_memoria as D  # noqa: I001  primero: prepara el entorno del núcleo antes de NumPy
import exp_version07 as V
import numpy as np

CR = json.loads((D.J.N.RAIZ / "experiments" / "examen_sabe_criterios.json").read_text())
SAL = D.J.N.RAIZ / "results" / "examen_sabe"
B = ("base", "EL")
OTROS = {"vuelta": V.VUELVE, "elegir": "elegir"}                # los que mide exp_version07
for b in B:
    V.X.CONDICIONES[f"sabe_{b}"] = D.brazo(b)
D.J.brazo = V.A.brazo = V.A.J.brazo = lambda b: D.brazo(b) if b in B else dict(V.X.CONDICIONES[b])


def semillas(m: str) -> list[int]:
    return list(range(*(CR["w4"]["semillas"] if m == "w4" else CR["mundos"][m])))


def correr(m: str) -> None:
    if m in OTROS:
        V.correr(OTROS[m], semillas(m), [f"sabe_{b}" for b in B], SAL)
        return
    for s in semillas(m):
        for b in B:
            f = SAL / m / b / f"s{s}.json"
            if not f.exists():
                D.J.N.XF._guardar(f, D.vida(m, b, s))


def leer(m: str) -> None:
    S = semillas(m)
    if m in OTROS:
        V.leer(OTROS[m], S, [f"sabe_{b}" for b in B], [["sabe_EL", "sabe_base"]], SAL)
        return
    R = {b: {s: json.loads(f.read_text()) for s in S if (f := SAL / m / b / f"s{s}.json").exists()} for b in B}
    if any(len(r) < len(S) for r in R.values()):
        raise SystemExit(f"{m}: falta completar la tanda")
    print(f"\n== {m}, {len(S)} pares: con el examen, hr_todo, diferencia")
    for q in R["base"][S[0]]:
        x, y = (np.array([R[b][s][q] for s in S], float) for b in ("EL", "base"))
        v = np.isfinite(x) & np.isfinite(y)
        if v.sum() > 2:
            i = D.J.N.XV.ic(x[v] - y[v], 0.975)
            print(f"   {q:30s} {x[v].mean():.5g}  {y[v].mean():.5g}  {(x[v] - y[v]).mean():+.4g} [{i[0]:+.4g}, {i[1]:+.4g}]{'*' if i[0] * i[1] > 0 else ''}")
    if "domina" in R["base"][S[0]]:
        print("   domina, décimo peor", *(f"{b} {np.percentile([R[b][s]['domina'] for s in S], 90):.0f}" for b in B), "| no dominan", *(f"{b} {sum(R[b][s]['llega'] < 1 for s in S)}" for b in B))
    if m == "acrobot":
        print("   trabadas", *(f"{b} {sum(R[b][s]['retorno'] < -130 for s in S)}" for b in B))


if __name__ == "__main__":
    for m_ in sys.argv[2].split(","):
        (correr if sys.argv[1] == "correr" else leer)(m_)
