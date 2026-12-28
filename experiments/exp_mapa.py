"""Ubicarse y elegir sobre la 0.6.0 (experiments/mapa_criterios.json; README 6.41).

    exp_mapa.py correr mundo | leer mundo        # con BIOELASTIC_NUCLEO=1; retoma. Solo se lee la tanda completa
"""
from __future__ import annotations

import json
import sys

import exp_turnos as T
import numpy as np

EL, EN, G, Q, X = T.EL, T.EN, T.G, T.Q, T.X
CR = json.loads((X.RAIZ / "experiments" / "mapa_criterios.json").read_text())
SALIDA = X.RAIZ / "results" / "mapa"
CONDS = list(CR["condiciones"])
DE = {**EL.DE, "pong'": {"nueva": "nueva", "techo": "A", "piso": "S", "ayuda ultima": "SA", "estorba ultima": "AS"}}


def llegadas(s: int) -> list[dict]:
    pong = dict(EN.criterios("familia_muda")[1]["desafios"]["pong' mudo"], nombre="pong'", quedarse=0)
    return EL.llegadas(s) + [dict(nombre=f"{de} -> pong'", de=de, desafio=pong, semilla=s + 300_000, detalle=True) for de in ("nueva", "A", "S", "AS", "SA")]


def correr(mundo: str) -> None:
    a, b = CR["elegir"]["semillas"] if mundo == "elegir" else CR["mundos"][mundo]
    if mundo == "elegir":
        for i in range(a, b, 10):
            for c in CONDS:
                G.correr([G.cadena(s, llegadas(s), c) for s in range(i, i + 10)], SALIDA / "elegir" / f"{c}.jsonl")
    elif mundo in T.SUELTOS:
        for s in range(a, b):
            for c in CONDS:
                f = SALIDA / mundo / c / f"s{s}.json"
                if not f.exists():
                    EN._guardar(f, Q.vida(mundo, c, s))
    else:
        X.SALIDA = SALIDA
        X.correr(mundo, CONDS, range(a, b), EN.criterios(mundo)[1])


def leer(mundo: str) -> None:
    S, out = range(*(CR["elegir"]["semillas"] if mundo == "elegir" else CR["mundos"][mundo])), {}
    if mundo == "elegir":
        R = {c: {r["semilla"]: r["R"] for r in map(json.loads, (SALIDA / "elegir" / f"{c}.jsonl").read_text().splitlines())} for c in CONDS}
        if any(s not in R[c] for c in CONDS for s in S):
            raise SystemExit("falta completar la tanda")
        p = lambda c, de, n: [G.medidas(R[c][s][f"{de} -> {n}"])["p100"] for s in S]  # noqa: E731
        for n, D in DE.items():
            for c in CONDS:
                m = {q: p(c, de, n) for q, de in D.items()}
                vale, elige = (X.comparar(m[q], m["nueva"], 1, techo=True) for q in ("techo", "estorba ultima"))
                dice = "no mide elegir" if vale["ic"][0] <= 0 else "elige" if elige["ic"][0] > 0 else "no elige"
                print(f"## {n}, {c}: {dice.upper()}", {q: round(float(np.mean(x)), 3) for q, x in m.items()})
                out[f"{n}, {c}: solo la que ayuda contra recién nacida"], out[f"{n}, {c}: estorba última contra recién nacida"] = vale, elige
            for q, de in D.items():
                out[f"{n}, {q}: v06_mapa contra v06"] = X.comparar(p("v06_mapa", de, n), p("v06", de, n), 1, techo=True)
    else:
        L = {c: {s: json.loads(f.read_text()) for s in S if (f := SALIDA / mundo / c / f"s{s}.json").exists()} for c in CONDS}
        if any(len(v) < len(S) for v in L.values()):
            raise SystemExit("falta completar la tanda")
        M = {c: T.medidas(mundo, v, EN.criterios(mundo)[1]) for c, v in L.items()}
        for k, (x, signo, prop) in M["v06_mapa"].items():
            y = M["v06"][k][0]
            V = [s for s in S if np.isfinite(x[s]) and np.isfinite(y[s])]
            out[k] = X.comparar([x[s] for s in V], [y[s] for s in V], signo, techo=prop)
    print("##", mundo)
    for k, v in out.items():
        T._linea(k, v)
    EN._guardar(SALIDA / f"informe_{mundo}.json", out)


if __name__ == "__main__":
    {"correr": correr, "leer": leer}[sys.argv[1]](*sys.argv[2:])
