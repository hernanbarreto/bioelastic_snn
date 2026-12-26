"""Diagnóstico pedido por la batería (README 6.25, descriptivo, semillas piloto): en MountainCar con el
premio escaso, ¿la velocidad por modo reduce la exploración? El default (velocidad por modo 0.3, tasa 0.3)
contra la misma red sin modos y con la misma tasa 0.3, y con modos y la tasa 0.1 de las versiones pasadas.
Vidas de 100 000 pasos en el mundo de la batería (bioelastic/mundo/montana.py), semillas piloto 100 a 109.
Caché por semilla en results/velocidad/montana_modos/<cond>/s<semilla>.json.

    python experiments/exp_velocidad_montana.py correr [--semillas 100-109] [--conds a,b,c]
    python experiments/exp_velocidad_montana.py resumen
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from bioelastic.mundo import montana as MC  # noqa: E402
from bioelastic.mundo.juegos import AgenteCerebro, media_movil_episodios, vivir  # noqa: E402
from bioelastic.mundo.pong import VERSIONES  # noqa: E402

DIR = RAIZ / "results" / "velocidad" / "montana_modos"
CONDS = {"default": {}, "sin_modos_tasa03": dict(modos=0.0), "modos_tasa01": dict(eta=0.1),
         "sin_modos_tasa01": dict(modos=0.0, eta=0.1)}
PASOS = 100000


def _rango(s):
    out = []
    for p in s.split(","):
        a, _, b = p.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def correr(conds, semillas):
    for c in conds:
        VERSIONES.setdefault(c, CONDS[c])
        (DIR / c).mkdir(parents=True, exist_ok=True)
    for s in semillas:
        for c in conds:
            f = DIR / c / f"s{s}.json"
            if f.exists():
                continue
            t0 = time.time()
            m = MC.MundoMontana(MC.ConfigMontana(), s)
            ag = AgenteCerebro(MC.Interfaz, s, c)
            r = vivir(ag, m, PASOS, serie=5000)
            E = r["episodios"]
            mm = media_movil_episodios(E, 100, 2)
            ex = [bool(e[4]) for e in E]
            out = {"cond": c, "semilla": s, "segundos": time.time() - t0, "episodios": len(E),
                   "exitos": int(sum(ex)), "alguna_cima": bool(any(ex)),
                   "primer_exito": next((e[1] for e in E if e[4]), None),
                   "final": float(mm[-1]) if len(mm) else -200.0,
                   "spikes_por_paso": r["spikes_por_paso"],
                   "temperatura_media": None}
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(out))
            os.replace(tmp, f)
            print(c, s, f"{out['segundos']:.0f}s exitos {out['exitos']} final {out['final']:.1f}", flush=True)


def resumen():
    out = {}
    for c in CONDS:
        R = [json.loads(f.read_text()) for f in sorted((DIR / c).glob("s*.json"))] if (DIR / c).exists() else []
        if not R:
            continue
        out[c] = {"n": len(R), "vidas_con_alguna_cima": int(sum(r["alguna_cima"] for r in R)),
                  "exitos_medios": float(np.mean([r["exitos"] for r in R])),
                  "final_medio": float(np.mean([r["final"] for r in R])),
                  "semillas": [r["semilla"] for r in R]}
    (DIR / "resumen.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior()         # medición cerrada: su «default» es el de entonces, sin sueño (README 6.26)
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--semillas", default="100-109")
    ap.add_argument("--conds", default="default,sin_modos_tasa03,modos_tasa01")
    a = ap.parse_args()
    if a.cmd == "correr":
        correr(a.conds.split(","), _rango(a.semillas))
    else:
        resumen()
