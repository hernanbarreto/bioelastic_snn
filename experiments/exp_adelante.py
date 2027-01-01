"""Mirar adelante (bioelastic/mundo/adelante.py) sobre la 0.8.0: diseño y confirmación, de a pares contra la 0.8.0 (adelante_criterios.json; registro 6.50).

    BIOELASTIC_NUCLEO=1 python experiments/exp_adelante.py correr|leer mundo,... [desde hasta]

Sin semillas, las de la confirmación, y se lee una vez, con la tanda completa. Con semillas, diseño: en results/diag/mira. La 0.8.0 no se corre de nuevo donde
sus vidas ya están publicadas (results/version08, cu_ZL).
Mundos: los de mundos.py; viento, Atrapar con el viento que corre la paleta a la izquierda un paso de cada dos; pacman, el laberinto chico (exp_pacman.py).
"""
from __future__ import annotations

import json
import sys

import mundos as M  # noqa: I001  primero: prepara el entorno del núcleo antes de NumPy
import numpy as np
from bioelastic.mundo import atrapar, nucleo

RAIZ = M.X.RAIZ
CR = json.loads((RAIZ / "experiments" / "adelante_criterios.json").read_text())
PUBLICADAS = RAIZ / "results" / "version08"
M.CONDICIONES["adelante"] = {"adelante": 8}
B = ("0.8.0", "adelante")


def viento(c: str, s: int) -> dict:
    T, racha, examen = M.JUEGOS["atrapar"]
    r = nucleo.vida("atrapar", s, T, cerebro=M.cerebro(c, "atrapar"), cfg=atrapar.ConfigAtrapar(viento=2), examen=examen)
    A = {x: M.aciertos("atrapar", r["examen"][x], r["cfg"]) for x in ("mejor", "azar")}
    return {**M.dominio(M.aciertos("atrapar", r, r["cfg"]), [e[1] for e in r["episodios"]], T, racha), "sabe": float(np.mean(A["mejor"])), "sabe_azar": float(np.mean(A["azar"])),
            "gasto": M.P_SPK * r["spikes_por_paso"] + M.P_SYN * r["sinapsis_por_paso"]}


def pacman(c: str, s: int) -> dict:
    import exp_pacman as P
    r = P.vida(M.CONDICIONES[c], s)
    return {**r["final"], "domina": r["domina"], **{f"{k}, congelada": r[q][k] for q in ("azar",) for k in ("come todo", "bolitas")}}


M.SUELTOS.update(viento=viento, pacman=pacman)


def correr(m: str, S, sal) -> None:
    for s in S:
        for c in B:
            if c == "0.8.0" and (PUBLICADAS / m / "cu_ZL" / f"s{s}.json").exists():
                continue
            M.correr(m, [s], [c], sal)


def leer(m: str, S, sal, entera: bool) -> None:
    R = {c: M.datos(m, c, S, sal) for c in B}
    if m != "elegir":
        R["0.8.0"] = {**M.datos(m, "cu_ZL", S, PUBLICADAS), **R["0.8.0"]}
    if entera and any(len(r) < len(S) for r in R.values()):
        raise SystemExit(f"{m}: falta completar la tanda {({c: len(r) for c, r in R.items()})}")
    N = [s for s in S if all(s in r for r in R.values())]
    Q = {c: M.medidas(m, {s: r[s] for s in N}) for c, r in R.items()}
    print(f"\n== {m}, {len(N)} pares; la 0.8.0 y con la pieza. Entre corchetes, 97.5 %; * lo excluye el 0", flush=True)
    for k in Q["0.8.0"]:
        u, w = (np.array([Q[c][k][0][s] for s in N], float) for c in B)
        d = (w - u)[np.isfinite(w - u)]
        if len(d) < 3 or not d.any():
            print(f"   {k:48s} {np.nanmean(u):.5g} igual")
            continue
        i = M.X.ic(d)
        print(f"   {k:48s} {np.nanmean(u):.5g} a {np.nanmean(w):.5g}  {d.mean():+.4g} [{i[0]:+.4g}, {i[1]:+.4g}]{'*' if i[0] * i[1] > 0 else ''}", flush=True)


if __name__ == "__main__":
    que, mundos_, *s_ = sys.argv[1:]
    for m_ in mundos_.split(","):
        S = range(*map(int, s_)) if s_ else range(*CR["semillas"][m_])
        sal = RAIZ / "results" / ("diag/mira" if s_ else "adelante")
        if que == "correr":
            correr(m_, S, sal)
        if que == "leer" or s_:
            leer(m_, S, sal, not s_)
