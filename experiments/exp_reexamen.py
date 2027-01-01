"""Las vidas publicadas de las dos versiones, con el examen corregido (reexamen_criterios.json).

    BIOELASTIC_NUCLEO=1 python experiments/exp_reexamen.py correr|leer|mirar mundo,...

correr guarda en results/reexamen y compara cada vida, sin los exámenes, con la publicada. mirar: en las 10 primeras semillas, si cambia algún examen.
"""
from __future__ import annotations

import json
import sys

import exp_candidato as E  # noqa: I001  primero: prepara el entorno del núcleo antes de NumPy
import numpy as np
from verificar_version import sin_tiempos

M, B = E.M, E.B
SAL, PUB = M.X.RAIZ / "results" / "reexamen", M.X.RAIZ / "results" / "version08"
EXAMENES = {"sabe", "sabe_azar", "sabe_final", "con_mapa", "sabe_cambiado", "sabe_propio"}


def sola(r: dict) -> str:
    """La vida sin lo que se examinó aparte."""
    r = {k: v for k, v in sin_tiempos(r).items() if k not in EXAMENES}
    if "fases" in r:
        r["fases"] = [{k: v for k, v in f.items() if k not in EXAMENES} for f in r["fases"]]
    return repr(r)


def correr(m: str) -> None:
    mal = []
    for s in E.semillas(m):
        for c in B.values():
            f = SAL / m / c / f"s{s}.json"
            if not f.exists():
                M.guardar(f, M.vida(m, c, s))
            if sola(json.loads(f.read_text())) != sola(M.datos(m, c, [s], PUB)[s]):
                mal.append((c, s))
    print(m, "vidas distintas de las publicadas:", len(mal), mal[:5], flush=True)


def mirar(m: str) -> None:
    for b, c in B.items():
        S = E.semillas(m)[:10]
        V, P = {s: M.vida(m, c, s) for s in S}, M.datos(m, c, S, PUB)
        print(m, b, "misma vida", sum(sola(V[s]) == sola(P[s]) for s in S), "examen distinto", sum(repr(sin_tiempos(V[s])) != repr(sin_tiempos(P[s])) for s in S), "de 10", flush=True)


def es_examen(k: str) -> bool:
    return k.strip().startswith(("sabe", "examen", "justo", "final", "al final", "carro_tras"))


def leer(m: str) -> None:
    S = E.semillas(m)
    Q = {}
    for donde, sal in (("antes", PUB), ("ahora", SAL)):
        for b, c in B.items():
            R = M.datos(m, c, S, sal)
            if len(R) < len(S):
                raise SystemExit(f"{m}: falta completar la tanda, {b} {len(R)}")
            Q[donde, b] = M.medidas(m, R)
    print(f"\n== {m}, {len(S)} pares: 0.7.0 a 0.8.0 con el examen de antes | con el corregido; 97.5 %; * lo excluye el 0; D: daño por la regla 9")
    for k in Q["ahora", "base"]:
        v = {q: np.array([Q[q][k][0][s] for s in S], float) for q in Q}
        if all(np.array_equal(v["antes", b], v["ahora", b], equal_nan=True) for b in B):
            continue
        t = []
        for d in ("antes", "ahora"):
            u, w = v[d, "base"], v[d, "cand"]
            x = (w - u)[np.isfinite(w - u)]
            a, z = M.X.ic(x)
            p, q = np.nanmean(u), np.nanmean(w)
            dano = z < 0 and (1 - q >= 1.5 * (1 - p) or p - q >= 0.1 * p)
            t.append(f"{p:.4f} a {q:.4f}  {x.mean():+.4f} [{a:+.4f}, {z:+.4f}]{'*' if a * z > 0 else ' '}{'D' if dano else ' '} bajo 0.8: {int((u < .8).sum())} a {int((w < .8).sum())}")
        print(f"   {k:44s} {t[0]} | {t[1]}")


if __name__ == "__main__":
    if sys.argv[1] == "correr":
        M.FIRMA["_commit"] = E.codigo()
    for m_ in sys.argv[2].split(","):
        {"correr": correr, "leer": leer, "mirar": mirar}[sys.argv[1]](m_)
