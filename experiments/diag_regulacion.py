"""Diagnóstico descriptivo de las dos fallas de la maestría de Pong (README 6.19.1), antes de diseñar
(semillas piloto 100+, fuera de toda medición).

Falla A: ¿de dónde salen los errores de una política ya aprendida? Desde el paso T0 de una vida del
default, la misma red sigue T1 pasos en cuatro copias: todo vivo, el actor-crítico congelado, la corteza
congelada y todo congelado. Mismo mundo (copia exacta) en las cuatro.

Falla B: la temperatura de la política, la valencia, la energía y la tasa de golpe por ventana a lo
largo de la vida del default.

    python experiments/diag_regulacion.py fallas 100-103 [T0] [T1]

Causas del fallo de las dos piezas (README 6.24), después de la medición, descriptivo, semillas piloto:

    python experiments/diag_regulacion.py causa_a 100-107    # ¿la compuerta de la acción cierra? ¿y si cerrara?
    python experiments/diag_regulacion.py causa_b 100-107    # ¿la temperatura causa los errores?
"""
from __future__ import annotations

import copy
import json
import pathlib
import sys
import time

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from bioelastic.mundo.pong import AgentePong, ConfigPong, MundoPong  # noqa: E402

SALIDA = pathlib.Path(__import__('os').environ.get('DIAG_SALIDA', RAIZ / 'results' / 'regulacion' / 'diagnostico'))


def correr(ag, m, pasos, serie=2500):
    o = m.observar()
    g = e = 0
    vent = []
    vg = ve = 0
    temps = []
    for t in range(pasos):
        a = ag.paso(o)
        temps.append(ag.emo.temperatura())
        o = m.paso(a, float(ag.spikes), float(ag.sinapsis))
        g += int(o.golpe)
        e += int(o.error)
        vg += int(o.golpe)
        ve += int(o.error)
        if (t + 1) % serie == 0:
            vent.append([m.t, vg, ve, round(float(np.mean(temps)), 3), round(ag.emo.v, 4), round(float(o.E), 3)])
            vg = ve = 0
            temps = []
    return {"golpes": g, "errores": e, "tasa": g / max(g + e, 1), "ventanas": vent}


def fallas(semillas, T0=100_000, T1=30_000):
    SALIDA.mkdir(parents=True, exist_ok=True)
    cfg = ConfigPong()
    for s in semillas:
        f = SALIDA / f"fallas_s{s}.json"
        if f.exists():
            continue
        t0 = time.process_time()
        ag = AgentePong(cfg, s)
        m = MundoPong(cfg, s)
        vida = correr(ag, m, T0)
        out = {"semilla": s, "T0": T0, "T1": T1, "vida": vida}
        for nombre in ("vivo", "actor_congelado", "corteza_congelada", "todo_congelado"):
            a2, m2 = copy.deepcopy(ag), copy.deepcopy(m)
            if nombre in ("actor_congelado", "todo_congelado"):
                a2.red.aprender = lambda delta, ganancia: None
            if nombre in ("corteza_congelada", "todo_congelado"):
                a2.red.capas = []
            out[nombre] = correr(a2, m2, T1)
        out["cpu_s"] = time.process_time() - t0
        f.write_text(json.dumps(out))
        print(s, {k: round(out[k]["tasa"], 4) for k in ("vivo", "actor_congelado", "corteza_congelada", "todo_congelado")},
              "errores", {k: out[k]["errores"] for k in ("vivo", "actor_congelado", "corteza_congelada", "todo_congelado")},
              "cpu %.0f" % out["cpu_s"], flush=True)


G_ = {"umbral": 9.0, "n0": 1000.0, "a": 1e-3, "v": 0.0, "n": 0.0, "G": 1.0}


def _sombra(red, reg):
    """La compuerta de la acción calculada sin aplicarla (G devuelve 1): guarda, por paso, la necesidad de
    información N_inf y la de energía N_E."""
    red.ca = dict(G_)

    def f(delta):
        ca = red.ca
        d2 = delta * delta
        ca["n"] = 0.0 if d2 > ca["umbral"] * ca["v"] else ca["n"] + 1.0
        ca["v"] += ca["a"] * (d2 - ca["v"])
        E = red._E_prev
        reg.append((ca["n0"] / (ca["n0"] + ca["n"]), max(red._hambre(E), red._hambre(E + red.tau * red.balance)),
                    ca["n"] == 0.0, E))
        return 1.0
    red.ganancia_accion = f


def _copia(ag, m):
    """Copia del agente y del mundo sin el gancho de la sombra (los cierres no se copian bien)."""
    f = ag.red.__dict__.pop("ganancia_accion", None)
    a2, m2 = copy.deepcopy(ag), copy.deepcopy(m)
    if f is not None:
        ag.red.ganancia_accion = f
    return a2, m2


def causa_a(semillas, T0=100_000, T1=30_000):
    """Vida del default con la compuerta en sombra; desde T0, la misma red sigue T1 pasos con la ganancia
    del actor y del crítico: 1 (default), la de la pieza, solo la de información, fija en 0.1 y 0."""
    cfg = ConfigPong()
    for s in semillas:
        f = SALIDA / f"causa_a_s{s}.json"
        if f.exists():
            continue
        ag, m = AgentePong(cfg, s), MundoPong(cfg, s)
        ag.red.cuenta.update(ganancia_accion=0.0, sorpresas_accion=0, pasos_accion=0)
        reg = []
        _sombra(ag.red, reg)
        vida = correr(ag, m, T0)
        x = np.array(reg, float)[4000:]
        lleno = x[:, 3] >= 0.35
        out = {"semilla": s, "N_inf": float(x[:, 0].mean()), "N_E": float(x[:, 1].mean()),
               "G": float(np.maximum(x[:, 0], x[:, 1]).mean()), "sorpresas_por_paso": float(x[:, 2].mean()),
               "fraccion_en_deuda": float(1 - lleno.mean()),
               "N_inf_sin_deuda": float(x[lleno, 0].mean()) if lleno.any() else None,
               "G_sin_deuda": float(np.maximum(x[lleno, 0], x[lleno, 1]).mean()) if lleno.any() else None,
               "llegadas_por_paso": (vida["golpes"] + vida["errores"]) / T0, "E_T0": float(m.E), "ramas": {}}
        for nombre in ("default", "pieza", "solo_informacion", "0.1", "0"):
            a2, m2 = _copia(ag, m)
            red = a2.red
            if nombre == "default":
                red.ca = None
            elif nombre == "solo_informacion":
                red._hambre = lambda E: 0.0
            elif nombre in ("0.1", "0"):
                red.ganancia_accion = lambda delta, g=float(nombre): g
            r = correr(a2, m2, T1)
            out["ramas"][nombre] = {"errores": r["errores"], "golpes": r["golpes"]}
        f.write_text(json.dumps(out))
        print(s, {k: v for k, v in out.items() if k != "ramas"}, {k: v["errores"] for k, v in out["ramas"].items()}, flush=True)


def causa_b(semillas, T0=40_000, T1=20_000):
    """¿La temperatura causa los errores? Desde T0, en deuda, la misma red sigue T1 pasos con la temperatura
    del default, la de la pieza (en sombra desde el nacimiento) y fijas en 0.3, 0.5, 0.7, 1.0 y 1.5. Y vidas
    desde el nacimiento, 20 000 pasos, con la temperatura fija."""
    from bioelastic.mundo.senales import Emocion
    cfg = ConfigPong()
    fijas = (0.3, 0.5, 0.7, 1.0, 1.5)
    for s in semillas:
        f = SALIDA / f"causa_b_s{s}.json"
        if f.exists():
            continue
        ag, m = AgentePong(cfg, s), MundoPong(cfg, s)
        som = Emocion(ag.g, tendencia=10_000.0)
        paso0 = ag.emo.paso
        ag.emo.paso = lambda r, x: (paso0(r, x), som.paso(r, x))[0]
        correr(ag, m, T0)
        del ag.emo.paso
        out = {"semilla": s, "E_T0": float(m.E), "T_default": ag.emo.temperatura(), "T_pieza": som.temperatura(),
               "valencia": ag.emo.v, "ramas": {}, "nacimiento": {}}
        for nombre in ("default", "pieza", *fijas):
            a2, m2 = copy.deepcopy(ag), copy.deepcopy(m)
            if nombre == "pieza":
                a2.emo = copy.deepcopy(som)
            elif nombre != "default":
                a2.emo.temperatura = lambda T=float(nombre): T
            E0 = m2.E
            r = correr(a2, m2, T1)
            out["ramas"][str(nombre)] = {"errores": r["errores"], "golpes": r["golpes"],
                                         "dE_por_paso": (m2.E - E0) / T1}
        for T in fijas:
            a2, m2 = AgentePong(cfg, s), MundoPong(cfg, s)
            a2.emo.temperatura = lambda T=float(T): T
            r = correr(a2, m2, 20_000)
            out["nacimiento"][str(T)] = {"errores": r["errores"], "golpes": r["golpes"]}
        f.write_text(json.dumps(out))
        print(s, round(out["E_T0"], 1), round(out["T_default"], 2), round(out["T_pieza"], 2),
              {k: v["errores"] for k, v in out["ramas"].items()},
              {k: round(v["golpes"] / max(v["golpes"] + v["errores"], 1), 3) for k, v in out["nacimiento"].items()}, flush=True)


def _rango(x):
    a, _, b = x.partition("-")
    return list(range(int(a), int(b or a) + 1))


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior()         # medición cerrada: su «default» es el de entonces, sin sueño (README 6.26)
    if sys.argv[1] == "fallas":
        fallas(_rango(sys.argv[2]), *(int(x) for x in sys.argv[3:5]))
    elif sys.argv[1] in ("causa_a", "causa_b"):
        SALIDA.mkdir(parents=True, exist_ok=True)
        {"causa_a": causa_a, "causa_b": causa_b}[sys.argv[1]](_rango(sys.argv[2]), *(int(x) for x in sys.argv[3:5]))
