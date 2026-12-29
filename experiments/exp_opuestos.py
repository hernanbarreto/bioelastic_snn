"""Qué actos se oponen: la confirmación (parejas_criterios.json; registro 6.44). Diseño en exp_parejas.py.

    exp_opuestos.py correr|leer mundo [ampliacion]

Brazos: la base, con las parejas dadas; _cor, dadas pero corregibles; _cormal, dadas mal y corregibles; _apr, aprendidas sin que nadie las diga; y _mal, dadas
mal y sin corregir, el control. Mal dada es uno de los dos pares equivocados, según la semilla sea par o impar.
Cada medida que decide tiene su margen escrito en el JSON, en sus unidades: «no es peor» si el lado malo del IC del 97.5 % no lo pasa.
"""
from __future__ import annotations

import json
import sys

import exp_parejas as P  # noqa: I001  primero: prepara el núcleo
import numpy as np

V, X = P.V, P.X
F = X.RAIZ / "experiments" / "parejas_criterios.json"
SAL = X.RAIZ / "results" / "parejas_confirma"


def juicio(mejora: np.ndarray, margen: float) -> dict:
    """mejora: a menos b, con el signo puesto para que más sea mejor."""
    a, b = X.ic(mejora)
    return {"n": len(mejora), "mejora": float(np.mean(mejora)), "ic": [float(a), float(b)], "margen": margen,
            "es": "gana" if a > 0 else "peor" if b < -margen else "no es peor" if a > -margen else "duda", "pierde": bool(b < 0)}


def semillas(q: dict, tanda: str) -> list[int]:
    return [s for t in (("primera",) if tanda == "primera" else ("primera", "ampliacion")) for s in range(*q[t])]


def correr(m: str, q: dict, S: list[int]) -> None:
    if m == "dos":
        P.dos("correr", S, q["base"], q["brazos"], SAL / "dos.jsonl")
        return
    enteros = [c for c in q["brazos"] if not c.endswith("mal")]
    V.correr(q.get("como", m), S, [q["base"] + c for c in enteros], SAL / m)
    for i in (0, 1):
        if mal := [f"{q['base']}{c}{i}" for c in q["brazos"] if c.endswith("mal")]:
            V.correr(q.get("como", m), [s for s in S if s % 2 == i], mal, SAL / m)


def datos(m: str, q: dict, S: list[int]) -> dict:
    if m == "dos":
        R = P.leer_dos(SAL / "dos.jsonl")
        D = {c: {s: R[q["base"] + c, s] for s in S if (q["base"] + c, s) in R} for c in q["brazos"]}
    else:
        D = {c: P.datos(q.get("como", m), q["base"] + c, S, SAL / m) for c in q["brazos"]}
    if any(len(v) < len(S) for v in D.values()):
        raise SystemExit(f"{m}: falta completar la tanda {[(c, len(v), len(S)) for c, v in D.items()]}")
    return D


def leer(m: str, q: dict, S: list[int]) -> dict:
    D, w = datos(m, q, S), q.get("como", m)
    igual = {"elegir": lambda a, b: a == b, "dos": lambda a, b: all(a[k] == b[k] for k in ("pasado", "llega", "nueva"))}.get(w, lambda a, b: V.misma(w, a, b))
    n = sum(igual(D["_cor"][s], D[""][s]) for s in S) if "_cor" in D else None
    out = {"pares": len(S), "corregible contra dada, vidas idénticas": n, "medidas": {}, "medias": {}}
    print(f"## {m}, {len(S)} pares. Dada bien y corregible: {n} vidas idénticas a la dada")
    M = {c: P.medidas_dos(v) if m == "dos" else P.medidas(w, v) for c, v in D.items()}
    for k, margen in q.get("margen", {}).items():
        out["medias"][k] = {c or "dada": float(np.mean([M[c][k][0][s] for s in S])) for c in M}
        print(f"  {k}: " + ", ".join(f"{c} {v:.4g}" for c, v in out["medias"][k].items()))
        for a, b in q.get("pares", [["_cor", ""], ["_cormal", ""], ["_apr", ""], ["_cormal", "_mal"], ["_mal", ""]]):
            if a not in M or b not in M or (a == "_cor" and n == len(S)):
                continue
            r = out["medidas"][f"{k}: {a} contra {b or 'dada'}"] = juicio(M[a][k][1] * np.array([M[a][k][0][s] - M[b][k][0][s] for s in S], float), margen)
            print(f"    {a} contra {b or 'dada':8s} {r['mejora']:+.4g} [{r['ic'][0]:+.4g}, {r['ic'][1]:+.4g}] margen {margen:g}: {r['es']}" + ", pérdida demostrada" * r["pierde"])
    return out


if __name__ == "__main__":
    que, m, tanda = (sys.argv + ["primera"])[1:4]
    q = {"base": "hr_todo", **json.loads(F.read_text())["mundos"][m]}
    S = semillas(q, tanda)
    if que == "correr":
        correr(m, q, S)
    else:
        V.EN._guardar(SAL / f"informe_{m}_{tanda}.json", leer(m, q, S))
