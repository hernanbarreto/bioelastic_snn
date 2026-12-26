"""¿Cuánto rendimiento cuesta la deuda? El default pagando sus spikes y sinapsis, y el mismo default sin pagarlos
(solo el costo basal del mundo), en vidas enteras y semillas piloto. Es el techo de cualquier pieza que ahorre
energía sin cambiar otra cosa: si gratis no rinde más, gastar menos tampoco puede hacer que rinda más.
Descriptivo; causa del modo de bajo consumo.

    python experiments/diag_energia_gratis.py correr 190-199
    python experiments/diag_energia_gratis.py resumen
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

import diag_consolidacion as DC  # noqa: E402
from bioelastic.mundo.juegos import media_movil_episodios  # noqa: E402

SALIDA = RAIZ / "results" / "bajo_consumo" / "gratis"
VIDAS = {"pong_nivel": 150_000, "breakout": 200_000, "carro": 50_000}


def una(mundo: str, s: int, gratis: bool) -> dict:
    ag, m = DC.crear(mundo, s)
    if gratis:
        m.cfg = replace(m.cfg, por_spike=0.0, por_sinapsis=0.0)
    d = [0, 0]

    def gancho(t, ag):
        d[0] += m.E < 0
        d[1] += 1

    DC.correr(ag, m, VIDAS[mundo], gancho)
    out = {"deuda": d[0] / d[1], "E_final": float(m.E)}
    if mundo == "pong_nivel":
        ev = [e for e in m.eventos if 10_000 < e[0] <= 50_000]
        out.update(tasa=float(np.mean([e[1] for e in ev])), nivel=float(m.nivel))
    else:
        out["final"] = float(media_movil_episodios(m.episodios, 100, 2)[-1])
    return out


def correr(semillas):
    SALIDA.mkdir(parents=True, exist_ok=True)
    for s in semillas:
        for mundo in VIDAS:
            f = SALIDA / f"{mundo}_s{s}.json"
            if f.exists():
                continue
            r = {"paga": una(mundo, s, False), "gratis": una(mundo, s, True)}
            f.write_text(json.dumps(r))
            print(mundo, s, r, flush=True)


def resumen():
    out = {}
    for mundo in VIDAS:
        R = [json.loads(f.read_text()) for f in sorted(SALIDA.glob(f"{mundo}_s*.json"))]
        out[mundo] = {"n": len(R)}
        for k in [k for k in R[0]["paga"] if k != "E_final"]:
            a, b = (np.array([r[c][k] for r in R]) for c in ("gratis", "paga"))
            out[mundo][k] = {"gratis": round(float(a.mean()), 3), "paga": round(float(b.mean()), 3), "dif": DC._ic(a - b)}
    (SALIDA / "resumen.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior()         # medición cerrada: su «default» es el de entonces, sin sueño (README 6.26)
    correr(DC._rango(sys.argv[2])) if sys.argv[1] == "correr" else resumen()
