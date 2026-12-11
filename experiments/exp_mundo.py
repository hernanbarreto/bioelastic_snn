"""Experimentos del mundo digital y los recursos vitales (bioelastic.mundo).

Uso (siempre con nice -n 19 y un hilo):
    python experiments/exp_mundo.py fase1
    python experiments/exp_mundo.py fase3 [--exp saciedad,falsa,gk,curiosidad,retro] [--semillas 0,1,2,3,4]
    python experiments/exp_mundo.py fase4_minima
    python experiments/exp_mundo.py fase4 ...        (corrida larga: NO lanzar sin coordinar el CPU)

Cada experimento de la fase 3 tiene su regla de fracaso escrita en CRITERIOS antes de medir; el
archivo results/mundo/criterios_fase3.json se commitea antes de correr. Los resultados por semilla
se guardan en results/mundo/<exp>_s<semilla>.json apenas terminan (caché reanudable: si el archivo
existe, no se vuelve a correr).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from bioelastic.mundo import Agente, Genoma, Mundo, config  # noqa: E402

SALIDA = RAIZ / "results" / "mundo"


def _guardar(nombre: str, datos: dict):
    SALIDA.mkdir(parents=True, exist_ok=True)
    tmp = SALIDA / (nombre + ".tmp")
    tmp.write_text(json.dumps(datos, indent=1, default=float))
    os.replace(tmp, SALIDA / (nombre + ".json"))


def _hecho(nombre: str):
    f = SALIDA / (nombre + ".json")
    return json.loads(f.read_text()) if f.exists() else None


# ---------------------------------------------------------------- fase 1: presupuesto de energía
def fase1(semillas=(0, 1, 2, 3, 4), pasos=4000):
    filas = []
    for s in semillas:
        m = Mundo(config(), semilla=s)
        ag = Agente(semilla=1000 + s)
        i = m.agregar_agente(ag)
        cfg = m.cfg
        K = cfg.K
        tot = dict(basal=0.0, actos=0.0, memoria=0.0, spikes=0.0, sinapsis=0.0)
        resid = 0.0
        vivio = pasos
        for t in range(pasos):
            if i not in m.agentes:
                vivio = t
                break
            fuente0 = m.agentes[i].fuente
            n_mem = len(m.agentes[i].vit.memoria)
            m.paso()
            resid = max(resid, abs(m.balance()))
            if i not in m.agentes:
                continue
            a = m.agentes[i]
            r = a.registro
            act = a.accion
            tot["basal"] += cfg.basal
            tot["actos"] += (cfg.cambiar if (1 <= act <= K and act - 1 != fuente0) else 0.0) + \
                {K + 1: cfg.apostar, K + 2: cfg.guardar, K + 3: cfg.reorganizar}.get(act, 0.0)
            tot["memoria"] += cfg.por_entrada * n_mem if act != K + 3 else cfg.por_entrada * len(a.vit.memoria)
            tot["spikes"] += cfg.por_spike * r["spikes"]
            tot["sinapsis"] += cfg.por_sinapsis * r["sinapsis"]
        T = sum(tot.values())
        ap = [e for e in m.eventos if e[1] == "apuesta"]
        fila = {"semilla": s, "vivio": vivio, "residuo_balance_max": resid,
                **{f"frac_{k}": v / T for k, v in tot.items()},
                "apuestas": len(ap), "aciertos_real": sum(1 for e in ap if e[3][1] == "real" and e[3][2]),
                "apuestas_real": sum(1 for e in ap if e[3][1] == "real"),
                "ataques": sum(1 for e in m.eventos if e[1] == "ataque")}
        filas.append(fila)
        print(fila, flush=True)
    _guardar("fase1_presupuesto", {"pasos": pasos, "mundo": "digital", "filas": filas})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--exp", default="")
    ap.add_argument("--semillas", default="0,1,2,3,4")
    ap.add_argument("--prefijo", default="f3")
    a = ap.parse_args()
    sem = tuple(int(x) for x in a.semillas.split(","))
    if a.cmd == "fase1":
        fase1(sem)
    else:
        raise SystemExit(f"comando desconocido: {a.cmd}")


if __name__ == "__main__":
    main()
