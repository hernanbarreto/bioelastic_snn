"""Breakout de MinAtar, MountainCar y CartPole de Gymnasium (registro 6.20): las medidas de una vida, con los umbrales de bateria_criterios.json."""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "experiments"))

from bioelastic.mundo.juegos import media_movil_episodios, paso_hasta  # noqa: E402

CRITERIOS = RAIZ / "experiments" / "bateria_criterios.json"


def _criterios() -> dict:
    return json.loads(CRITERIOS.read_text()) if CRITERIOS.exists() else {}


# ------------------------------------------------------------------ métricas por vida
def compactar(E: list) -> dict:
    """Episodios en forma compacta para el repositorio: fin, retorno y si terminó (1) o se cortó (0)."""
    return {"fin": [int(e[1]) for e in E], "ret": [round(float(e[2]), 3) for e in E],
            "term": [int(bool(e[4])) for e in E]}


def episodios_de(r: dict) -> list:
    """[inicio, fin, retorno, largo, terminó] de cada episodio, desde la forma compacta o la larga."""
    if "episodios" in r:
        return r["episodios"]
    ep = r["ep"]
    out, t0 = [], 0
    for f, x, k in zip(ep["fin"], ep["ret"], ep["term"]):
        out.append([t0, f, x, f - t0, bool(k)])
        t0 = f
    return out


def metricas_vida(juego: str, r: dict, crit: dict) -> dict:
    """Métricas preinscritas de una vida (README 6.20)."""
    E = episodios_de(r)
    c = crit.get(juego, {})
    T = r["pasos"]
    if juego == "breakout":
        mm = media_movil_episodios(E, 100, 2)
        final = float(mm[-1]) if len(mm) else 0.0
        u = c.get("umbral_retorno", 3.0)
        t_u = paso_hasta(E, u, 100, 2, True)
        pub = {}
        for f in c.get("cortes_publicados", []):
            k = [i for i, e in enumerate(E) if e[1] <= f]
            pub[str(f)] = float(mm[k[-1]]) if k else 0.0
        return {"final": final, "llega": t_u is not None, "pasos_hasta": float(t_u if t_u is not None else T),
                "episodios": len(E), "retorno_medio_vida": float(np.mean([e[2] for e in E])) if E else 0.0,
                "en_cortes": pub}
    if juego == "carro":
        mm = media_movil_episodios(E, 100, 2)
        u = c.get("umbral_retorno", 475.0)
        t_u = paso_hasta(E, u, 100, 2, True)
        X = np.array([not e[4] for e in E], bool)
        return {"final": float(mm[-1]) if len(mm) else 0.0, "llega": t_u is not None,
                "pasos_hasta": float(t_u if t_u is not None else T), "episodios": len(E),
                "fraccion_en_pie": float(X.mean()) if len(X) else 0.0,
                "largo_medio": float(np.mean([e[3] for e in E])) if E else 0.0}
    # montaña: retorno = -largo
    L = np.array([e[3] for e in E], float)
    X = np.array([e[4] for e in E], bool)
    mm = media_movil_episodios(E, 100, 2)
    final = float(mm[-1]) if len(mm) else -200.0
    u = c.get("umbral_retorno", -110.0)
    t_u = paso_hasta(E, u, 100, 2, True)
    t1 = next((e[1] for e in E if e[4]), None)
    k1 = next((i + 1 for i, e in enumerate(E) if e[4]), None)
    return {"final": final, "llega": t_u is not None, "pasos_hasta": float(t_u if t_u is not None else T),
            "episodios": len(E), "exitos": int(X.sum()), "fraccion_exitos": float(X.mean()) if len(X) else 0.0,
            "primer_exito": float(t1 if t1 is not None else T), "alguna_cima": t1 is not None,
            "primer_exito_episodio": float(k1 if k1 is not None else len(E) + 1),
            "largo_medio": float(L.mean()) if len(L) else 200.0}


# ------------------------------------------------------------------ elección del RL (semillas piloto)


# ------------------------------------------------------------------ análisis
