"""Guardado y a mano: entre las ramas que se ven igual, ¿probar primero la que más se usa? (experiments/mano_criterios.json; ramas.py, orden).

    python experiments/exp_mano.py correr [mundo]      # lo que falta, por semilla; retoma. Con BIOELASTIC_NUCLEO=1
    python experiments/exp_mano.py leer

Sin preinscribir: el mundo no pasó la prueba de validez (mano_criterios.json).
"""
from __future__ import annotations

import json
import pathlib
import sys

import exp_desafios as X
import exp_forma as F
import numpy as np

CRIT = X.RAIZ / "experiments" / "mano_criterios.json"
SALIDA = X.RAIZ / "results" / "mano"
NACE = 4000        # el período crítico: las ramas cuentan los pasos desde que termina


def criterios() -> tuple[dict, dict]:
    C, K = json.loads(CRIT.read_text()), X.criterios()
    K["guiones"] = {**K["guiones"], **C["guiones"]}
    return C, K


def correr(solo: str | None = None) -> None:
    C, K = criterios()
    X.SALIDA = SALIDA
    for mundo in C["semillas"]:
        if solo in (None, mundo):
            for a, b in F.rango(C, mundo):
                X.correr(mundo, C["condiciones"], range(a, b), K)


def a_prueba(r: dict) -> dict[str, float]:
    """Por visita a un Pong: ramas que probó, pasos que pasó probando, y si la primera que probó fue la que eligió."""
    V = [f for f in r["fases"][3:] if f["nombre"] in ("bajo", "cruce")]
    n, pasos, primera = [], [], []
    for f in V:
        a, b = f["t0"] - NACE, f["t1"] - NACE
        H = [h for h in r["ramas"] if a <= h[0] < b and h[1] in ("prueba", "alcanza", "aprende", "guarda a medias")]
        P = [i for i, h in enumerate(H) if h[1] == "prueba"]
        n.append(len(P))
        # la que sigue a prueba cuando termina la visita no falló: no es en vano
        pasos.append(sum(H[i + 1][0] - H[i][0] for i in P if i + 1 < len(H) and H[i + 1][1] in ("prueba", "aprende")))
        if P:
            primera.append(float(len(P) == 1 and not any(h[1] == "aprende" for h in H[P[0]:])))
    return {"pruebas": float(np.mean(n)), "pasos_a_prueba_en_vano": float(np.mean(pasos)), "primera_buena": float(np.mean(primera)) if primera else float("nan")}


def medidas(L: dict) -> dict[str, tuple]:
    f = lambda g: {s: float(g(r)) for s, r in L.items()}  # noqa: E731
    V = lambda r, x: np.mean([q["acierto"] for q in r["fases"][3:] if q["nombre"] == x])  # noqa: E731
    P = {s: a_prueba(r) for s, r in L.items()}
    return {"visitas_pong": (f(lambda r: np.mean([q["acierto"] for q in r["fases"][3:] if q["nombre"] != "carro"])), 1, True),
            **{f"visitas_{x}": (f(lambda r, x=x: V(r, x)), 1, True) for x in ("carro", "bajo", "cruce")},
            "final_cruce": (f(lambda r: r["sabe_final"]["cruce"]["acierto"]), 1, True),
            "pasos_a_prueba_en_vano": ({s: p["pasos_a_prueba_en_vano"] for s, p in P.items()}, -1, False),
            "primera_buena": ({s: p["primera_buena"] for s, p in P.items()}, 1, False)}


def leer(donde: str | pathlib.Path | None = None) -> dict:
    C, _ = criterios()
    out = {}
    for mundo in C["semillas"]:
        S = [s for a, b in F.rango(C, mundo) for s in range(a, b)]
        M = {}
        for c in C["condiciones"]:
            D = pathlib.Path(donde or SALIDA) / mundo / c
            L = {s: json.loads(f.read_text()) for s in S if (f := D / f"s{s}.json").exists()}
            if len(L) < len(S):
                sys.exit(f"{mundo}, {c}: {len(L)} de {len(S)}. La tanda no está completa, no se mira")
            M[c] = medidas(L)
        for a, b in C["comparaciones"]:
            o = out.setdefault(f"{a} contra {b}", {}).setdefault(mundo, {})
            for k, (x, signo, prop) in M[a].items():
                T = [s for s in S if np.isfinite(x[s]) and np.isfinite(M[b][k][0][s])]
                o[k] = X.comparar([x[s] for s in T], [M[b][k][0][s] for s in T], signo, techo=prop)
    out["refutaciones"] = refutaciones(out)
    if donde is None:
        SALIDA.mkdir(parents=True, exist_ok=True)
        (SALIDA / "informe.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(X._redondo(out), indent=1, ensure_ascii=False))
    return out


def refutaciones(o: dict, c: str = "suf_ram_ver_dir_mano") -> dict[str, bool]:
    """que_la_refuta, tal como está escrito en los criterios."""
    v, a = (o[f"{c} contra suf_ram_ver_dir{x}"]["desigual"] for x in ("", "_azar"))
    return {"no_baja_lo_que_cuesta_encontrar": v["pasos_a_prueba_en_vano"]["estado"] != "gana" or a["pasos_a_prueba_en_vano"]["estado"] != "gana",
            "lo_raro_deja_de_volver": any(z[k]["estado"] == "daña" for z in (v, a) for k in ("visitas_cruce", "final_cruce")),
            "no_se_nota_al_jugar": v["visitas_pong"]["estado"] != "gana"}


if __name__ == "__main__":
    {"correr": correr, "leer": leer}[sys.argv[1]](*sys.argv[2:])
