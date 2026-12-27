"""Qué permite W4, medido con controles que no son la pieza (w4_diagnostico_hipotesis.json, H4 y H5). Sin red: agentes
programados que pagan por paso lo que gasta el default (753 spikes y 1 075 sinapsis). Semillas piloto 200 a 229.

  cosecha    conoce la regla vigente y apuesta siempre que haya una unidad y le quepa: el balance máximo
  viva       aprende la regla en línea de la fuente que atiende, a la velocidad de la red (una transición se cambia tras
             20 observaciones en contra), y apuesta solo con hambre (E < 0.7) y si viene acertando (más de 0.6 en las
             últimas 12 de esa fuente y estación), como el default, que pesa la apuesta por su confianza
  congelada  la viva, que deja de aprender en el paso 15 000
  viva + desviación, solo saciada (E >= 0.7), con probabilidad eps por paso: «azar», uno de los 7 actos; «mirar», ir a la
             otra fuente que paga, que es lo único que en este mundo da información

    python experiments/w4_controles.py            # las de arriba
    python experiments/w4_controles.py rapida     # las dosis otra vez, con una tabla que cambia una transición tras 6
                                                  # observaciones en contra y 60 semillas (200 a 259). Agregado después de ver
                                                  # la primera tanda: la tabla lenta moría en 18 de 30 vidas, mucho más que
                                                  # el default, y sus IC no separaban nada
"""
from __future__ import annotations

import json
import os
import pathlib
import sys

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RAIZ), str(RAIZ / "experiments")]
from bioelastic.mundo.mundo import Mundo, Salida, config  # noqa: E402
from exp_bateria import ic_media  # noqa: E402

D = json.loads((RAIZ / "results" / "mundo" / "criterios_necesidad_cur.json").read_text())["diseno"]
SPK, SYN, FUERZA = 753, 1075, 20
SALIDA = RAIZ / "results" / "progreso" / "w4_controles.json"


class Control:
    def __init__(self, tipo: str, m: Mundo, semilla: int, desvio=None, eps: float = 0.0):
        self.tipo, self.m, self.desvio, self.eps = tipo, m, desvio, eps
        self.rng = np.random.default_rng([semilla, 41])
        self.regla: dict = {}
        self.conf = np.zeros((m.cfg.K, 2))
        self.ant = None
        self.t = self.bien = self.n = self.des = 0

    def paso(self, o) -> Salida:
        self.t += 1
        k, s, p, c = (int(np.argmax(x)) for x in (o.fuente, o.simbolo, o.previo, o.contexto))
        paga, E = o.formato > 0, o.intero.E
        if self.ant is not None and self.ant[0][0] == k and paga[k]:
            clave, pred = self.ant
            self.n += 1
            self.bien += pred == s
            self.conf[k, clave[1]] += (float(pred == s) - self.conf[k, clave[1]]) / 12
            if self.tipo == "viva" or (self.tipo == "congelada" and self.t <= 15000):
                r = self.regla.get(clave)
                if r is None or (r[0] != s and r[1] <= 1):
                    self.regla[clave] = [s, FUERZA // 2]
                else:
                    r[1] = min(FUERZA, r[1] + 1) if r[0] == s else r[1] - 1
        clave = (k, c, p, s)
        if self.tipo == "cosecha":
            pred, sabe = int(self.m.tabla[k, c, p, s]), True
        else:
            r = self.regla.get(clave)
            pred, sabe = (r[0], self.conf[k, c] > 0.6) if r is not None else (0, False)
        self.ant = (clave, pred)
        tope = 0.92 if self.tipo == "cosecha" else 0.7
        otras = [j for j in range(len(paga)) if paga[j] and j != k and o.alarma[j] <= 0]
        a = 0
        if o.alarma[k] > 0.3 and otras:
            a = 1 + otras[0]
        elif E >= tope:
            if self.eps and self.rng.random() < self.eps:
                self.des += 1
                a = int(self.rng.integers(7)) if self.desvio == "azar" else (1 + otras[0] if otras else 0)
            elif not paga[k] and otras:
                a = 1 + otras[0]
        elif paga[k] and o.ofertas[k] > 0:
            a = 4 if sabe else 0
        else:
            con = [j for j in otras if o.ofertas[j] > 0]
            a = 1 + (con or otras or [k])[0] if (con or not paga[k]) else 0
        return Salida(a, pred, SPK, SYN)


def vida(tipo: str, s: int, nuevas: bool = True, desvio=None, eps: float = 0.0) -> dict:
    mk = {k: (tuple(v) if isinstance(v, list) else v) for k, v in D["mundo"].items()}
    if not nuevas:
        mk["p_estacion_nueva"] = 0.0
    m = Mundo(config(**mk), semilla=s)
    ag = Control(tipo, m, s, desvio, eps)
    i = m.agregar_agente(ag)
    Nc, Ec, rm = D["crianza"]["pasos"], D["crianza"]["E_cria"], D["crianza"]["racion_max"]
    F0, t = None, 0
    while t < D["horizonte"] and i in m.agentes:
        if t < Nc:
            r = min(rm, max(0.0, Ec - m.agentes[i].vit.contenido_energia()))
            if r > 0:
                m.pagar(i, r)
        m.paso()
        t += 1
        if t == Nc and i in m.agentes:
            F0 = dict(m.flujos[i])
    F, n = m.flujos[i], max(t - Nc, 1)
    f = {k: (F[k] - (F0 or F)[k]) / n for k in ("ingreso", "gasto", "penalidad", "dolor", "recorte")}
    return {"vida": t, "murio": i not in m.agentes, "acierto": ag.bien / max(ag.n, 1), "desvios": ag.des / t, **f,
            "balance": f["ingreso"] - f["gasto"] - f["penalidad"] - f["dolor"]}


COND = {"cosecha": ("cosecha",), "viva": ("viva",), "viva_sin_nuevas": ("viva", False), "congelada": ("congelada",),
        "congelada_sin_nuevas": ("congelada", False),
        **{f"{d}_{e}": ("viva", True, d, e) for d in ("azar", "mirar") for e in (0.05, 0.2, 0.5)}}

if __name__ == "__main__":
    n_sem = 30
    if sys.argv[1:] == ["rapida"]:
        FUERZA, n_sem = 6, 60
        SALIDA = SALIDA.with_name("w4_controles_rapida.json")
        COND = {c: v for c, v in COND.items() if c != "cosecha"}
    R = json.loads(SALIDA.read_text()) if SALIDA.exists() else {}
    for s in range(200, 200 + n_sem):
        for c, (tipo, *a) in COND.items():
            if str(s) not in R.setdefault(c, {}):
                R[c][str(s)] = vida(tipo, s, *a)
        SALIDA.parent.mkdir(parents=True, exist_ok=True)
        tmp = SALIDA.with_suffix(".tmp")
        tmp.write_text(json.dumps(R))
        os.replace(tmp, SALIDA)
    f = lambda v, d: (lambda i: f"{i['media']:.{d}f} [{i['ic95'][0]:.{d}f}, {i['ic95'][1]:.{d}f}]")(ic_media(v))  # noqa: E731
    for c in COND:
        r, b = list(R[c].values()), list(R["viva"].values())
        print(f"{c:21s} vida {f([x['vida'] for x in r], 0)} mueren {sum(x['murio'] for x in r)}/{len(r)} acierto "
              f"{f([x['acierto'] for x in r], 3)} balance x1000 {f([1000 * x['balance'] for x in r], 3)} | x1000: " +
              " ".join(f"{k} {1000 * np.mean([x[k] for x in r]):.3f}" for k in ("ingreso", "gasto", "penalidad", "dolor", "recorte")))
        if c.startswith(("azar", "mirar")):
            print(f"{'':21s} contra viva: vida {f([x['vida'] - y['vida'] for x, y in zip(r, b)], 0)} acierto "
                  f"{f([x['acierto'] - y['acierto'] for x, y in zip(r, b)], 4)}  pasos desviados {np.mean([x['desvios'] for x in r]):.3f}")
