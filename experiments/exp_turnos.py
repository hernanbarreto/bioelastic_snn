"""Separar y turnos sobre la 0.5.0 (experiments/turnos_criterios.json; README 6.41).

    exp_turnos.py correr mundo [ampliacion] | leer mundo        # con BIOELASTIC_NUCLEO=1; retoma
"""
from __future__ import annotations

import json
import sys

import exp_elegir as EL
import exp_entera as EN
import numpy as np

X, Q, G = EN.X, EN.Q, EN.G
CR = json.loads((X.RAIZ / "experiments" / "turnos_criterios.json").read_text())
SALIDA = X.RAIZ / "results" / "turnos"
CR["mundos"].update({m: {"primera": ab} for m, ab in CR["enmienda_1"]["mundos"].items()})
SUELTOS = (*Q.JUEGOS, "pong")


def condiciones(mundo: str) -> list[str]:
    return CR["enmienda_1"]["condiciones"] if mundo in CR["enmienda_1"]["mundos"] else CR["condiciones"]


def correr(mundo: str, tanda: str = "primera", solo: str = "") -> None:
    conds = solo.split(",") if solo else condiciones(mundo)
    a, b = CR["mundos"][mundo][tanda]
    if mundo == "elegir":
        for i in range(a, b, 10):
            for c in conds:
                G.correr([G.cadena(s, EL.llegadas(s), c) for s in range(i, i + 10)], SALIDA / "elegir" / f"{c}.jsonl")
        return
    if mundo in SUELTOS:
        for s in range(a, b):
            for c in conds:
                f = SALIDA / mundo / c / f"s{s}.json"
                if not f.exists():
                    EN._guardar(f, Q.vida(mundo, c, s))
        return
    X.SALIDA = SALIDA
    X.correr(mundo, conds, range(a, b), EN.criterios(mundo)[1])


def _linea(k: str, v: dict) -> None:
    print(f"  {k:32s} n{v['n']} {v['pieza']:.4g} contra {v['default']:.4g}  mejora {v['mejora']:.4g} [{v['ic'][0]:.4g}, {v['ic'][1]:.4g}] {v['estado']}")


def medidas(mundo: str, L: dict, K: dict) -> dict:
    if not mundo.startswith("familia"):
        M = Q.medidas(mundo, L, K)
        if mundo == "espejo":
            M.update({f"sabe_al_final_{n}": ({s: r["sabe_final"][n]["acierto"] for s, r in L.items()}, 1, True) for n in ("atrapar", "espejo")})
        return M
    dom = {s: [X.hasta_dominar(q, K) for q in r["fases"]] for s, r in L.items()}
    return {"pasos_los_tres": ({s: float(sum(d)) for s, d in dom.items()}, -1, False), "pasos_el_tercero": ({s: float(d[2]) for s, d in dom.items()}, -1, False),
            "p100_el_tercero": ({s: float(np.mean(([int(i) for i in r["fases"][2]["intentos"]] + [1] * 100)[:100])) for s, r in L.items()}, 1, True),
            "sabe_al_final": ({s: float(np.mean([v["acierto"] for v in r["sabe_final"].values()])) for s, r in L.items()}, 1, True),
            "gasto_de_aprender": ({s: float(sum(q["energia_aprender"] for q in r["fases"])) for s, r in L.items()}, -1, False)}


def leer(mundo: str) -> None:
    S = [s for t in CR["mundos"][mundo].values() for s in range(*t)]
    out = {}
    if mundo == "elegir":
        R = {c: {r["semilla"]: r["R"] for r in map(json.loads, (SALIDA / "elegir" / f"{c}.jsonl").read_text().splitlines())} for c in CR["condiciones"]}
        S = [s for s in S if all(s in v for v in R.values())]
        p = lambda c, de, n: [G.medidas(R[c][s][f"{de} -> {n}"])["p100"] for s in S]  # noqa: E731
        for n, D in EL.DE.items():
            print("##", n, {c: {q: round(float(np.mean(p(c, de, n))), 3) for q, de in D.items()} for c in R})
            for c in R:
                out[f"{n}, {c}: estorba última contra recién nacida"] = X.comparar(p(c, D["estorba ultima"], n), p(c, "nueva", n), 1, techo=True)
            for a, b in CR["comparaciones"]:
                for q, de in D.items():
                    out[f"{n}, {q}: {a} contra {b}"] = X.comparar(p(a, de, n), p(b, de, n), 1, techo=True)
        for k, v in out.items():
            _linea(k, v)
    else:
        K = EN.criterios(mundo)[1]
        L = {c: {s: json.loads(f.read_text()) for s in S if (f := SALIDA / mundo / c / f"s{s}.json").exists()} for c in condiciones(mundo) if (SALIDA / mundo / c).exists()}
        S = sorted(set.intersection(*map(set, L.values())))
        M = {c: medidas(mundo, {s: v[s] for s in S}, K) for c, v in L.items()}
        for a, b in [q for q in CR["comparaciones"] if set(q) <= set(L)]:
            print("##", mundo, a, "contra", b)
            for k, (x, signo, prop) in M[a].items():
                T = [s for s in S if np.isfinite(x[s]) and np.isfinite(M[b][k][0][s])]
                out[f"{k}: {a} contra {b}"] = v = X.comparar([x[s] for s in T], [M[b][k][0][s] for s in T], signo, techo=prop)
                _linea(k, v)
    EN._guardar(SALIDA / f"informe_{mundo}.json", out)


if __name__ == "__main__":
    {"correr": correr, "leer": leer}[sys.argv[1]](*sys.argv[2:])
