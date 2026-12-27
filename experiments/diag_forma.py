"""Por qué las ramas atrasan el Pong alto y el Pong que evoluciona (README 6.36). Diagnóstico, sin criterio preinscrito.

    python experiments/diag_forma.py medidas                # sobre las 200 vidas por condición de la forma, ya medidas
    python experiments/diag_forma.py vivir corta0 a b       # vidas de diseño: Pong bajo y después el alto. Con BIOELASTIC_NUCLEO=1
    python experiments/diag_forma.py piezas                 # qué agrega cada pieza, sobre esas vidas; escribe results/forma/diag_causa.json

corta: después de dominar el Pong bajo sigue 10 000 pasos en él, como en la secuencia. corta0: pasa enseguida al alto.
"""
from __future__ import annotations

import json
import os
import sys

import exp_desafios as X
import exp_forma as F
import numpy as np

SALIDA = X.RAIZ / "results" / "forma" / "diag"
NACE = 4000        # el período crítico: las ramas cuentan los pasos desde que termina
PIEZAS = ("default", "suf", "suf_ram")


def criterios() -> dict:
    C = X.criterios()
    for g in C["guiones"].values():
        g.pop("fotos", None)
    C["guiones"]["corta"] = {"fases": ["bajo", "alto"], "examen": 4000}
    C["guiones"]["corta0"] = {"fases": [{"de": "bajo", "quedarse": 0}, "alto"], "examen": 4000}
    return C


def quieta(r: dict, a: int, b: int) -> int:
    """Pasos de [a, b) en que no cambia pesos: en reposo o probando lo guardado."""
    n, cerrada, t = 0, False, 0
    for q, c in [*r.get("cambios", []), (b, False)]:
        if cerrada:
            n += max(0, min(q, b) - max(t, a))
        cerrada, t = c, q
    return n


def alto(r: dict, C: dict, k: int) -> dict:
    """Lo que hace en el Pong alto, la fase k, hasta dominarlo."""
    f, a = r["fases"][k], r["fases"][k]["t0"]
    d = X.hasta_dominar(f, C)
    H = [h for h in r.get("ramas", []) if a <= h[0] + NACE < a + d]
    return {"pasos": d, "sin_aprender": quieta(r, a, int(a + d)),
            **{n: sum(h[1] == q for h in H) for n, q in (("busquedas", "recuerda"), ("pruebas", "prueba"), ("empieza_a_aprender", "aprende"))}}


def origen(r: dict) -> str:
    """De qué rama parte la primera vez que aprende en el Pong alto de la secuencia."""
    fases, guardadas, abierta = r["fases"], [], None
    a, b = fases[2]["t0"], fases[2]["t1"]
    for t, que, i in r["ramas"]:
        t += NACE
        if que in ("guarda", "guarda a medias"):
            if i > len(guardadas):
                guardadas.append(None)
                abierta = len(guardadas) - 1
            if abierta is not None:
                k = next((j for j, q in enumerate(fases) if q["t0"] <= t < q["t1"]), len(fases))
                guardadas[abierta] = ("CartPole", "Pong bajo", "Pong alto")[min(k, 2)] + (" completa" if que == "guarda" else " a medias")
        elif que in ("prueba", "alcanza"):
            abierta = i
        elif que in ("borra", "junta", "olvida"):
            return "no se sigue"
        elif que == "aprende":
            if a <= t < b:
                return guardadas[i]
            abierta = None
    return "no abre otra"


def _ic(d) -> dict:
    return {"n": len(d), "media": float(np.mean(d)), "ic": X.ic(np.asarray(d, float))}


def _cargar(D, a: int, b: int) -> dict:
    return {s: json.loads(f.read_text()) for s in range(a, b) if (f := D / f"s{s}.json").exists()}


def medidas() -> dict:
    C, (a, b), out = X.criterios(), F.criterios()["semillas"]["secuencia"]["primera"], {}
    L = {c: _cargar(X.SALIDA / "secuencia" / c, a, b) for c in ("duerme", "suf_ram", "suf_ram_rec2", "suf_ram_rec2_man")}
    base = {s: alto(r, C, 2)["pasos"] for s, r in L["duerme"].items()}
    for c in list(L)[1:]:
        M = {s: alto(r, C, 2) for s, r in L[c].items()}
        o = out[c] = {k: float(np.mean([m[k] for m in M.values()])) for k in next(iter(M.values()))}
        o["atraso"] = _ic([M[s]["pasos"] - base[s] for s in M])
        o["atraso_sin_los_pasos_quietos"] = _ic([M[s]["pasos"] - M[s]["sin_aprender"] - base[s] for s in M])
        P = {}
        for s, r in L[c].items():
            P.setdefault(origen(r), []).append(s)
        o["origen"] = {k: {"n": len(S), "pasos": float(np.mean([M[s]["pasos"] for s in S])), "atraso": float(np.mean([M[s]["pasos"] - base[s] for s in S]))}
                       for k, S in P.items()}
    print(json.dumps(X._redondo(out), indent=1, ensure_ascii=False))
    return out


def vivir(guion: str, a: str, b: str, conds: str = ",".join(PIEZAS)) -> None:
    C = criterios()
    X.SALIDA = SALIDA
    if guion != "pong":
        return X.correr(guion, conds.split(","), range(int(a), int(b)), C)
    for s in range(int(a), int(b)):
        for c in conds.split(","):
            f = SALIDA / "pong" / c / f"s{s}.json"
            if not f.exists():
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps(F.vida("pong", c, s)))


def piezas() -> dict:
    C, out = criterios(), {"medidas": medidas()}
    for g in ("corta", "corta0"):
        L = {c: _cargar(SALIDA / g / c, 0, 99999) for c in PIEZAS}
        S = sorted(set.intersection(*(set(x) for x in L.values())))
        d = {c: {s: X.hasta_dominar(L[c][s]["fases"][1], C) for s in S} for c in PIEZAS}
        out[g] = {"n": len(S), **{c: float(np.mean(list(d[c].values()))) for c in PIEZAS},
                  **{f"{c} menos default": _ic([d[c][s] - d["default"][s] for s in S]) for c in PIEZAS[1:]}}
    P = {f.name: {s: F.pong(r) for s, r in _cargar(f, 0, 99999).items()} for f in sorted((SALIDA / "pong").iterdir())}
    out["pong"] = {c: {"nivel": float(np.mean([v["nivel"] for v in M.values()])),
                       "contra_duerme": _ic([M[s]["nivel"] - P["duerme"][s]["nivel"] for s in sorted(set(M) & set(P["duerme"]))])} for c, M in P.items() if c != "duerme"}
    (SALIDA.parent / "diag_causa.json").write_text(json.dumps(X._redondo(out), indent=1, ensure_ascii=False))
    print(json.dumps(X._redondo(out), indent=1, ensure_ascii=False))
    return out


if __name__ == "__main__":
    os.environ.setdefault("BIOELASTIC_NUCLEO", "1")
    {"medidas": medidas, "vivir": vivir, "piezas": piezas}[sys.argv[1]](*sys.argv[2:])
