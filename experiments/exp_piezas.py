"""Confirmación de una pieza sobre la versión vigente (experiments/mueve_criterios.json, busca_criterios.json).

    BIOELASTIC_NUCLEO=1 python experiments/exp_piezas.py correr|leer mueve|busca [mundo,...]
    BIOELASTIC_NUCLEO=1 python experiments/exp_piezas.py identicas mueve|busca w4
    BIOELASTIC_NUCLEO=1 python experiments/exp_piezas.py probar mueve|busca       una semilla ya leída por mundo, para ver que corre

Una vida por archivo, en results/piezas/<pieza>/<mundo>/<brazo>/; retoma. Solo se lee la tanda completa, una vez.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import exp_candidato as E  # noqa: I001  primero: prepara el entorno del núcleo antes de NumPy
import exp_camino as CA
import numpy as np
from scipy.stats import binomtest

CAMINO = {"camino, quiere": "quiere", "camino, recuerda": "recuerda"}


def preparar(pieza: str) -> dict:
    CR = json.loads((E.RAIZ / "experiments" / f"{pieza}_criterios.json").read_text())
    E.B.clear()
    E.B.update(base=CR["brazos"]["base"], cand=CR["brazos"]["pieza"])
    E.CR = {"mundos": {m: v["semillas"] if isinstance(v, dict) else v for m, v in CR["mundos"].items()}}
    E.SAL = E.RAIZ / "results" / "piezas" / pieza
    return E.CR["mundos"]


def correr(m: str) -> None:
    if m in CAMINO:
        CA.correr(E.semillas(m), list(E.B.values()), E.SAL / "camino", {CAMINO[m]: None})
    else:
        E.correr(m)


def leer_camino(v: str, S: list[int]) -> None:
    R = {}
    for b, c in E.B.items():
        F = [E.SAL / "camino" / v / c / f"s{s}.json" for s in S]
        if not all(f.exists() for f in F):
            raise SystemExit(f"camino, {v}: falta completar la tanda")
        R[b] = [json.loads(f.read_text()) for f in F]
    fin = {b: np.array([r["fases"][-1]["por"][-100:].count("c") >= 90 for r in x]) for b, x in R.items()}
    g, p = int((fin["cand"] & ~fin["base"]).sum()), int((fin["base"] & ~fin["cand"]).sum())
    print(f"\n== camino, {v}, {len(S)} pares: terminan por el corto {fin['base'].sum()} a {fin['cand'].sum()}; lo ganan {g}, lo pierden {p}; p exacta {binomtest(g, max(g + p, 1)).pvalue:.3g}")
    for b, x in R.items():
        P, n = [r["fases"][-1]["por"] for r in x], sum(len(f["por"]) for r in x for f in r["fases"])
        que = [h[1] for r in x for h in r["ramas"]]
        peor = [min((1 - q[i:i + 50].count("x") / 50 for i in range(len(q) - 49)), default=1.0) for q in P]
        print(f"   {b}: prueban el corto {sum('c' in q for q in P)}; buscó {que.count('busca')}, falló buscando {que.count('busca falla')} en {n} intentos ({1000 * que.count('busca falla') / n:.2f} cada mil);"
              f" fallos en la última fase {sum(q.count('x') for q in P)}; peor tramo de 50, media {np.mean(peor):.3f}; energía por llegada {np.mean([CA.medir(r['fases'][-1])['energia_por_llegada'] for r in x]):.4f}")
    M = {b: [CA.medir(r["fases"][-1]) for r in x] for b, x in R.items()}
    for k in ("llega", "llega_final", "energia_por_llegada"):
        x = np.array([c[k] - d[k] for c, d in zip(M["cand"], M["base"])])
        i = E.D.J.N.XV.ic(x, 0.975) if x.any() else (0.0, 0.0)
        print(f"   {k:22s} {x.mean():+.4g} [{i[0]:+.4g}, {i[1]:+.4g}]")


def leer(m: str) -> None:
    S = E.semillas(m)
    if m in CAMINO:
        return leer_camino(CAMINO[m], S)
    E.leer(m)
    # en los mundos que se cuidan se dice siempre cuántas veces actuó
    for b, c in E.B.items():
        R = [json.loads((E.SAL / m / c / f"s{s}.json").read_text()) for s in S]
        h = [[x[1] for x in r.get("ramas") or []] for r in R]
        a = [x.count("actos") for x in h] if any(h) else [r.get("cambios", 0) for r in R]
        print(f"   {b}: cambian de actos {sum(x > 0 for x in a)} vidas, {np.mean(a):.2f} veces; buscó {sum(x.count('busca') for x in h)}, falló buscando {sum(x.count('busca falla') for x in h)}")


def identicas(m: str) -> None:
    """Donde la pieza no tiene qué hacer, las vidas tienen que ser las mismas. Si una difiere, se detiene."""
    v = {c: [json.loads((E.SAL / m / c / f"s{s}.json").read_text()) for s in E.semillas(m)] for c in E.B.values()}
    a, b = ([{k: w for k, w in r.items() if k != "_commit"} for r in x] for x in v.values())
    malas = [s for s, x, y in zip(E.semillas(m), a, b) if x != y]
    print(f"{m}: {len(a) - len(malas)} de {len(a)} vidas idénticas", malas[:10])
    if malas:
        raise SystemExit(1)


if __name__ == "__main__":
    que, pieza = sys.argv[1:3]
    M = preparar(pieza)
    if que in ("correr", "probar"):
        E.firmar()                          # con qué código, y con el examen con que se publicó la 0.8.0
    if que == "probar":
        E.SAL = Path("/tmp/probar_piezas") / pieza
        E.CR["mundos"].update({m: [166000, 166002] for m in M})
        for m_ in M:
            correr(m_)
            leer(m_)
    else:
        for m_ in sys.argv[3].split(",") if len(sys.argv) > 3 else M:
            {"correr": correr, "leer": leer, "identicas": identicas}[que](m_)
