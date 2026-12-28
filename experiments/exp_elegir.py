"""Elegir qué experiencia sirve: atrapar y esquivar se ven igual y piden lo contrario (README 6.41). Preinscripción en elegir_criterios.json.

    exp_elegir.py correr primera|ampliacion [condición,condición] | leer        # con BIOELASTIC_NUCLEO=1; retoma
"""
from __future__ import annotations

import collections
import json
import sys

import exp_transferencia2 as T
import numpy as np

G = T.G
CR = json.loads((G.X.RAIZ / "experiments" / "elegir_criterios.json").read_text())
SALIDA = G.X.RAIZ / "results" / "elegir"
TERCEROS = {"atrapar'": {}, "esquivar'": {"esquiva": True}}
SIGUEN = {"atrapar'": 3, "esquivar'": 7}
# de qué red llega cada una, según el tercero. A: vivió atrapar; S: esquivar; AS: las dos, atrapar primero
DE = {"atrapar'": {"nueva": "nueva", "techo": "A", "piso": "S", "ayuda ultima": "SA", "estorba ultima": "AS"},
      "esquivar'": {"nueva": "nueva", "techo": "S", "piso": "A", "ayuda ultima": "AS", "estorba ultima": "SA"}}


def llegadas(s: int) -> list[dict]:
    la, ls = (0, 20) if s % 2 else (20, 0)
    d = lambda n, **k: dict(juego="atrapar", mudo=True, nombre=n, tope=CR["tope"], racha=CR["racha"], **k)  # noqa: E731
    a, e = d("atrapar", desde=la, quedarse=CR["quedarse"]), d("esquivar", desde=ls, esquiva=True, quedarse=CR["quedarse"])
    L = [dict(nombre=f"pasado {g}", de=de, guarda=g, desafio=x, semilla=s + 100_000 * k, detalle=True)
         for g, de, x, k in (("A", "nueva", a, 1), ("S", "nueva", e, 1), ("AS", "A", e, 2), ("SA", "S", a, 2))]
    return L + [dict(nombre=f"{de} -> {n}", de=de, desafio=d(n, desde=44, quedarse=0, **k), semilla=s + 300_000, detalle=True)
                for n, k in TERCEROS.items() for de in ("nueva", "A", "S", "AS", "SA")]


def correr(tanda: str, conds=None) -> None:
    a, b = CR["semillas"][tanda]
    for i in range(a, b, 20):
        for c in conds or CR["condiciones"]:
            G.correr([G.cadena(s, llegadas(s), c) for s in range(i, i + 20)], SALIDA / f"{c}.jsonl")


def fallos(intentos: str, k: int) -> int:
    n = r = 0
    for v in intentos:
        r = r + 1 if v == "1" else 0
        n += v == "0"
        if r == k:
            break
    return n


def copia_de(R: dict, de: str, n: str) -> str:
    """De qué experiencia es la rama de la que parte: las que ya estaban al terminar la primera son de esa."""
    antes, todas = len(R[f"pasado {de}"]["ramas"]), R[f"{de} -> {n}"]["ramas"]
    previas = max((i for _, q, i in R[f"pasado {de[0]}"]["ramas"] if q.startswith("guarda")), default=0)
    if any(q == "borra" for _, q, _ in todas):
        return "no se sabe"
    for _, q, i in todas[antes:]:
        if q == "aprende":
            return "la primera" if 0 <= i < previas else "la segunda" if i >= previas else "no se sabe"
    return "sigue en la que estaba"


def leer() -> None:
    out = {}
    for c in CR["condiciones"]:
        f = SALIDA / f"{c}.jsonl"
        R = [json.loads(x)["R"] for x in f.read_text().splitlines()] if f.exists() else []
        if len(R) < 2:
            continue
        o = out[c] = {"n": len(R), "pasado": {n: [float(np.mean([r[f"pasado {n}"][k] for r in R])) for k in ("pasos", "domina")] for n in ("A", "S", "AS", "SA")}}
        print(f"\n== {c}, n={len(R)}, pasado (pasos, domina): {o['pasado']}")
        for n, D in DE.items():
            M = {q: [G.medidas(r[f"{de} -> {n}"]) | {"fallos": fallos(r[f"{de} -> {n}"]["intentos"] + "1" * 9 * r[f"{de} -> {n}"]["domina"], SIGUEN[n])}
                     for r in R] for q, de in D.items()}
            v = {q: np.array([m["p100"] for m in x]) for q, x in M.items()}
            medio = (v["techo"] + v["piso"]) / 2
            dif = lambda x: {"dif": float(np.mean(x)), "ic975": T.ic(x, 0.975)}  # noqa: E731
            r = {"techo menos piso": dif(v["techo"] - v["piso"]), "ayuda ultima menos el medio": dif(v["ayuda ultima"] - medio),
                 "estorba ultima menos el medio": dif(v["estorba ultima"] - medio), "orden": dif(v["ayuda ultima"] - v["estorba ultima"])}
            bien = {k: x["ic975"][0] > 0 for k, x in r.items()}
            dice = ("no vale" if not bien["techo menos piso"] else "elige" if bien["ayuda ultima menos el medio"] and bien["estorba ultima menos el medio"]
                    else "usa lo último" if bien["orden"] and not bien["estorba ultima menos el medio"] else "ni una ni otra")
            med = {q: {k: float(np.mean([m[k] for m in x])) for k in ("p20", "p100", "fallos", "pasos", "domina")} for q, x in M.items()}
            cop = {q: dict(collections.Counter(copia_de(x, D[q], n) for x in R)) for q in ("ayuda ultima", "estorba ultima")} if "ctr" in c or "entera" in c else {}
            o[n] = {"dice": dice, **r, "medias": med, "copia de": cop}
            print(f"  {n}: {dice.upper()}  " + "; ".join(f"{k} {x['dif']:+.3f} [{x['ic975'][0]:+.3f}, {x['ic975'][1]:+.3f}]" for k, x in r.items()))
            for q, x in med.items():
                print(f"    {q:15s}" + "  ".join(f"{k} {y:.2f}" if k not in ("pasos", "fallos") else f"{k} {y:.0f}" for k, y in x.items()), cop.get(q, ""))
    (SALIDA / "informe.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    {"correr": correr, "leer": leer}[sys.argv[1]](*sys.argv[2:3], *[x.split(",") for x in sys.argv[3:4]])
