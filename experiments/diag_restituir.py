"""Sondeo de diseño del sueño que restituye la actividad (dendritas/restituir.py; README 6.36). Nada de acá entra en una medición.

  python experiments/diag_restituir.py injerto <forma> 10000 10008    la vida corta de diag_convivencia.py, CartPole, Pong bajo y Pong alto, con
                                                                      esa forma de dormir: acierto en CartPole con la acción vieja sobre la
                                                                      corteza nueva, y pasos hasta dominar lo nuevo
  python experiments/diag_restituir.py ramas <forma> 10000 10005      ramas solo en la acción: cada rama sola al cerrar, y la vuelta
  python experiments/diag_restituir.py banco <forma> 100 103          smnist_mir entero
  python experiments/diag_restituir.py leer
Formas: no, todas, ultima, leidas, y con la sonda que mira la actividad: todas_s, leidas_s; despierta: sin sueño.
"""
from __future__ import annotations

import json
import sys

import diag_convivencia as DC
import exp_desafios as X
import numpy as np

DESTINO = X.SALIDA / "sondeo_restituir"
FORMAS = {"no": {}, "despierta": None, **{f"{m}{s}": {"restituye": m, "sonda_actividad": bool(s)} for m in ("todas", "ultima", "leidas") for s in ("", "_s")}}


def sueno(forma: str) -> dict | None:
    return None if FORMAS[forma] is None else {**DC.SUENO_DEFECTO, **FORMAS[forma]}


def injerto(forma: str, a: int, b: int) -> None:
    DC.DESTINO = DESTINO / forma
    X.CONDICIONES[forma] = dict(sueno=sueno(forma))
    DC.injerto(a, b, forma)


def ramas(forma: str, a: int, b: int) -> None:
    DC.DESTINO = DESTINO / forma
    X.CONDICIONES["suf_acc"] = {**X.CONDICIONES["suf_acc"], "sueno": sueno(forma)}
    DC.ramas(a, b)


def banco(forma: str, a: int, b: int) -> None:
    import examen as EX
    import exp_externo as XE
    for s in range(a, b):
        f = DESTINO / forma / "banco" / f"s{s}.json"
        if not f.exists():
            hp = {"eta": json.loads(EX.CRITERIOS.read_text())["externo"]["eta_default"]["smnist_mir"], "eps": 0.3}
            if FORMAS[forma] is None:
                r = XE.correr("smnist_mir", "h3c_lo_vm", hp, s, "cal")
            else:
                r = XE.correr("smnist_mir", "h3c_lo_vm_se", {**hp, **EX.hp_sueno(), **FORMAS[forma]}, s, "cal")
            DC._guardar(f, {k: r[k] for k in ("A", "F", "A_diag", "en_linea", "sueno", "cpu_s")})
        r = json.loads(f.read_text())
        print(forma, s, {k: round(r[k], 3) for k in ("A", "F", "A_diag", "en_linea")}, r["sueno"] and {k: r["sueno"][k] for k in ("repasos", "bytes_memoria")},
              round(r["cpu_s"]), "s", flush=True)


def leer() -> None:
    V = {f: {int(p.stem[1:]): json.loads(p.read_text())["fases"] for p in sorted((DESTINO / f).glob("injerto_*/*.json"))} for f in FORMAS}
    B = V["no"]
    for f, R in V.items():
        S = sorted(set(R) & set(B))
        if not S:
            continue
        x = np.array([R[s][2]["injerto"]["accion"]["acierto"] for s in S])
        y = np.array([B[s][2]["injerto"]["accion"]["acierto"] for s in S])
        p = lambda M, i: np.array([M[s][i]["pasos"] - 10000.0 for s in S])  # noqa: E731
        print(f, "n", len(S), "acción vieja", round(x.mean(), 3), "contra no", round((x - y).mean(), 3), X.ic(x - y, 0.95) if len(S) > 1 and f != "no" else "",
              "| lectura vieja, tras bajo y tras alto", [{q: round(float(np.mean([R[s][i]["lectura_vieja"][q] for s in S])), 3) for q in ("politica", "actividad")}
                                                         for i in (1, 2)],
              "| dominar bajo y alto", [round(p(R, i).mean()) for i in (1, 2)], "contra", [round(p(B, i).mean()) for i in (1, 2)],
              "| acierto al terminar", [round(float(np.mean([R[s][i]["sabe"][d]["acierto"] for s in S])), 3) for i, d in ((1, "bajo"), (2, "alto"))],
              "| repasos", round(np.mean([sum(z["repasos"] for z in R[s]) for s in S])))


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior("0.3.0")      # medido contra ese default (README 6.37)
    if sys.argv[1] == "leer":
        leer()
    else:
        {"injerto": injerto, "ramas": ramas, "banco": banco}[sys.argv[1]](sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
