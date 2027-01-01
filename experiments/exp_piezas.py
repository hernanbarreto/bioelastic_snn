"""Confirmar piezas sobre la versión vigente: los brazos, los mundos y las semillas los dicen los criterios, y acá no se decide nada.

    BIOELASTIC_NUCLEO=1 python experiments/exp_piezas.py criterios.json correr|leer|actua mundo,... [nivel]

En los criterios: salida, la carpeta bajo results/; brazos, por nombre, los argumentos del cerebro ({} es la vigente); compara, los pares [con, contra]; y por mundo
semillas, ampliacion si la hay, y brazos si no van todos. actua: con 10 semillas de diseño, en qué brazos cambia alguna vida; donde no cambia ninguna no hace falta medir.
Una vida por archivo; retoma. Cada mundo se lee solo completo; `leer mundo+` lo lee con su ampliación.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import mundos as M  # noqa: I001  primero: prepara el entorno del núcleo antes de NumPy
import exp_candidato as E
import mundos_e2  # noqa: F401  los mundos propios de las piezas
import numpy as np

SOLO = len(sys.argv) > 1 and sys.argv[1].endswith(".json")                    # si no, lo importó una prueba
CR = json.loads(Path(sys.argv[1]).read_text()) if SOLO else {"brazos": {}, "mundos": {}, "salida": "nada"}
SAL = M.X.RAIZ / "results" / CR["salida"]
NIVEL = float(sys.argv[4]) if SOLO and len(sys.argv) > 4 else CR.get("nivel", 0.975)
M.CONDICIONES.update({b: dict(k) for b, k in CR["brazos"].items()})
DISENO = range(90_200, 90_210)


def pong(c: str, s: int) -> dict:
    """La vida de Pong de siempre y, desde que la dificultad sube, los aciertos por pelota y si termina en deuda honda."""
    from bioelastic.mundo import nucleo
    from bioelastic.mundo.pong import ConfigPong
    T, racha, examen = M.JUEGOS["pong"]
    r = nucleo.vida("pong", s, T, cerebro=M.cerebro(c, "pong"), cfg=replace(ConfigPong(), evolucion_desde=50_000), examen=examen)
    fijo, sube = [e for e in r["eventos"] if e[0] <= 50_000], [e for e in r["eventos"] if e[0] > 50_000]
    sabe = lambda x: float(np.mean([e[1] == 1 for e in r["examen"][x]["eventos"]] or [0.0]))  # noqa: E731
    return {**M.dominio([e[1] == 1 for e in fijo], [e[0] for e in fijo], 50_000, racha), "nivel": float(r["nivel_final"]), "E": float(r["E_final"]),
            "acierto_en_la_rampa": float(np.mean([e[1] == 1 for e in sube])), "sin_deuda_honda": float(r["E_final"] >= -5.0),
            "sabe": sabe("mejor"), "sabe_azar": sabe("azar"), "gasto": M.P_SPK * r["spikes_por_paso"] + M.P_SYN * r["sinapsis_por_paso"]}


if CR.get("pong_con_rampa"):
    M.SUELTOS["pong"] = pong


def brazos(m: str) -> list[str]:
    if pide := os.environ.get("BRAZOS"):                  # para explorar un mundo ya leído: otros brazos, con las mismas semillas
        return pide.split(",")
    return CR["mundos"][m].get("brazos") or list(CR["brazos"])


def semillas(m: str, mas: bool = False) -> list[int]:
    q = CR["mundos"][m]
    return [*range(*q["semillas"]), *(range(*q["ampliacion"]) if mas else ())]


def leer(m: str, mas: bool) -> None:
    S, B = semillas(m, mas), brazos(m)
    R = {b: M.datos(m, b, S, SAL) for b in B}
    if any(len(r) < len(S) for r in R.values()):
        raise SystemExit(f"{m}: falta completar la tanda {({b: len(r) for b, r in R.items()})}")
    Q = {b: M.medidas(m, r) for b, r in R.items()}
    for con, contra in [(b, a) for i, a in enumerate(B) for b in B[i + 1:]] if os.environ.get("BRAZOS") else CR["compara"]:
        if con not in B or contra not in B:
            continue
        print(f"\n== {m}, {con} menos {contra}, {len(S)} pares, {100 * NIVEL:g} %; * lo excluye el 0. D: pérdida demostrada con tamaño de daño (regla 9)")
        for k in Q[con]:
            u, w = (np.array([Q[b][k][0][s] for s in S], float) for b in (contra, con))
            x = w - u
            v = np.isfinite(x)
            if v.sum() < 3 or not x[v].any():
                print(f"   {k:50s} {np.nanmean(u):.5g} igual")
                continue
            a, z = M.X.ic(x[v], NIVEL)
            sube = Q[con][k][1] > 0 and k != "pasos"                     # pasos: los que tardó en dominarlo
            peor = z < 0 if sube else a > 0
            p, q = np.nanmean(u), np.nanmean(w)
            parte = sube and 0 <= min(np.nanmin(u), np.nanmin(w)) and max(np.nanmax(u), np.nanmax(w)) <= 1 and 1 - q >= 1.5 * (1 - p)
            dano = peor and (parte or abs(q - p) >= 0.1 * abs(p))
            d = [np.nanpercentile(y, 10 if sube else 90) for y in (u, w)]
            print(f"   {k:50s} {p:.5g} a {q:.5g}  {x[v].mean():+.4g} [{a:+.4g}, {z:+.4g}]{'*' if a * z > 0 else ''}{' D' if dano else ''}   décimo peor {d[0]:.4g} a {d[1]:.4g}")


def actua(m: str) -> None:
    import verificar_version as V
    base, *otros = brazos(m)
    de = {b: [repr(V.sin_tiempos(V.vida(m, b, s))) for s in DISENO] for b in (base, *otros)}
    for b in otros:
        print(m, b, "cambia", sum(x != y for x, y in zip(de[base], de[b])), "de", len(DISENO), flush=True)


if __name__ == "__main__":
    que, mundos = sys.argv[2], sys.argv[3].split(",")
    if que == "correr":
        E.SAL = SAL
        E.firmar()
    for m_ in mundos:
        m_, mas_ = m_.rstrip("+"), m_.endswith("+")
        if que == "correr":
            M.correr(m_, semillas(m_, mas_), brazos(m_), SAL)
        elif que == "leer":
            leer(m_, mas_)
        else:
            actua(m_)
