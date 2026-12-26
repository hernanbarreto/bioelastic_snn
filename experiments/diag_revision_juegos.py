"""Diagnósticos descriptivos de la batería de juegos pedidos por la revisión externa (README 6.21).

1. Breakout: el seguidor sin aprendizaje contra el interceptor, con y sin acciones pegajosas, junto a
   los planificadores (semillas piloto 100 a 109, 50 000 pasos).
2. CartPole: curvas de DQN, AC(lambda) y el default en la medición (¿colapsan u olvidan?) y DQN con
   épsilon final 0.01 en las semillas piloto 100 a 102.

    python experiments/diag_revision_juegos.py      # escribe results/juegos/diagnosticos_revision.json
"""
from __future__ import annotations

import json
import pathlib
import sys
from dataclasses import replace

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "experiments"))

from bioelastic.mundo import breakout as BK  # noqa: E402
from bioelastic.mundo.juegos import media_movil_episodios, vivir  # noqa: E402


def breakout_controles(semillas=range(100, 110), pasos=50000) -> dict:
    out = {}
    hacer = {"seguidor": lambda m: BK.AgenteSeguidor(), "interceptor": lambda m: BK.AgenteInterceptor(),
             "planificador": lambda m: BK.AgentePlanificador(m),
             "planificador_vector": lambda m: BK.AgentePlanificadorVector()}
    for peg in (0.1, 0.0):
        cfg = replace(BK.ConfigBreakout(), pegajosa=peg)
        for nombre, A in hacer.items():
            F = []
            for s in semillas:
                m = BK.MundoBreakout(cfg, s)
                r = vivir(A(m), m, pasos)
                lad = sum(e[2] for e in r["episodios"]) + m._ep[2]
                F.append((len(r["episodios"]) / pasos * 1e4, lad / pasos))
            F = np.array(F)
            out[f"{nombre}_pegajosa_{peg}"] = {"perdidas_por_10k": round(float(F[:, 0].mean()), 2),
                                               "ladrillos_por_paso": round(float(F[:, 1].mean()), 4)}
    return out


def carro_curvas() -> dict:
    from exp_bateria import episodios_de
    out = {}
    for c in ("default", "h3c_sin_modos", "dqn", "acl"):
        filas = []
        for f in sorted((RAIZ / "results" / "juegos" / "carro" / "medicion" / c).glob("s*.json")):
            E = episodios_de(json.loads(f.read_text()))
            mm = media_movil_episodios(E, 100, 2)
            fins = np.array([e[1] for e in E])
            at = [float(mm[np.searchsorted(fins, t, side="right") - 1]) for t in (10000, 20000, 30000, 40000, 50000)]
            mejor = float(mm[99:].max()) if len(mm) > 99 else float(mm.max())
            filas.append(at + [at[-1] / mejor])
        R = np.array(filas)
        out[c] = {"media_movil_10k_a_50k": R[:, :5].mean(0).round(1).tolist(),
                  "final_sobre_mejor": R[:, 5].round(2).tolist(),
                  "vidas_final_debajo_del_85": int((R[:, 5] < 0.85).sum())}
    return out


def carro_dqn_epsilon(semillas=(100, 101, 102)) -> dict:
    from exp_bateria import _criterios, metricas_vida, una_vida
    cr = _criterios()
    out = {}
    for nombre, kw in (("eps_fin_0.1", {"lr": 0.001, "eps_pasos": 10000, "inicio": 1000}),
                       ("eps_fin_0.01", {"lr": 0.001, "eps_pasos": 10000, "inicio": 1000, "eps_fin": 0.01})):
        F = [metricas_vida("carro", una_vida("carro", "dqn:" + json.dumps(kw), s, 50000), cr)["final"] for s in semillas]
        out[nombre] = {"final": [round(x, 1) for x in F], "media": round(float(np.mean(F)), 1)}
    return out


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior()         # medición cerrada: su «default» es el de entonces, sin sueño (README 6.26)
    res = {"breakout_controles": breakout_controles(), "carro_curvas": carro_curvas(),
           "carro_dqn_epsilon": carro_dqn_epsilon()}
    f = RAIZ / "results" / "juegos" / "diagnosticos_revision.json"
    f.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
