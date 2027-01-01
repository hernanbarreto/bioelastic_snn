"""Llegar a un problema nuevo con pasados distintos, en Python y en Rust, bit a bit: la referencia de nucleo.cadenas.

Vidas cortas de dos desafíos. El segundo es siempre el mismo mundo, con la misma semilla, para todos los pasados:
  nueva        recién nacida
  pong         aprendió Pong bajo: el mismo tipo de problema, ir adonde va a caer la pelota
  carro        aprendió CartPole: la misma experiencia, sin relación
y el segundo es atrapar, o el espejo: atrapar visto exactamente igual, con izquierda y derecha cambiadas. Al espejo se llega desde Pong y
desde atrapar. Todas las llegadas parten de una copia de la misma red, así que comparten el pasado.
"""
from __future__ import annotations

import copy
import time

import exp_desafios as X
import numpy as np

from bioelastic.mundo import desafios as D

def criterios() -> dict:
    """Con otro ojo, al espejo no se llega: cada juego tiene sus líneas."""
    de = [["nueva", "atrapar"], ["pong", "atrapar"], ["carro", "atrapar"]]
    return {"examen": 3000, "llegadas": {"comun": [*de, ["pong", "espejo"], ["atrapar", "espejo"]], "propio": de}, "desafios": {
        "bajo": dict(juego="pong", nivel=0, racha=60, tope=80000, quedarse=10000), "carro": dict(juego="carro", racha=10, tope=50000, quedarse=10000),
        "atrapar": dict(juego="atrapar", racha=40, tope=40000, quedarse=10000), "espejo": dict(juego="atrapar", espejo=True, racha=40, tope=40000, quedarse=0)}}


def sinapsis(ag) -> float:
    c = ag.red.cuenta
    return float(c["syn_red"] + c["syn_lectura"] + c.get("syn_ramas", 0.0))


def llegar(ag, d: dict, semilla: int, E0: float, ojo: str, C: dict):
    """La red llega a un desafío y vive en él hasta dominarlo (y lo que se queda) o hasta el tope. Devuelve la fase, la red y su energía."""
    out = {"desafio": d["nombre"], "sabe_al_llegar": X.examinar(ag, d, semilla, C["examen"], ojo)["acierto"]}
    m = D.MundoDesafios([d], semilla, ojo, E0)
    o, f = m.observar(), m.fases[0]
    s0, t0 = sinapsis(ag), ag.red.suf.t if ag.red.suf is not None else 0
    sabia = ag.red.sabe
    while not m.fin:
        a = ag.paso(o)
        o = m.paso(a, ag.spikes, ag.sinapsis)
        if "sinapsis" not in out and f["domina"]:
            out["sinapsis"] = sinapsis(ag) - s0
    I = [r for _, r in f["intentos"]]
    out.update(domina=f["domina"], pasos=f["t_domina"] - f["t0"] if f["domina"] else d["tope"], sinapsis=out.get("sinapsis", sinapsis(ag) - s0),
               primeros=I[:40], acierto=float(np.mean(I)), E=o.E)
    if ag.red.suf is not None:          # el juicio: ¿llegó creyendo que le alcanzaba, y cuándo dijo que no?
        out["llega_en_reposo"] = bool(sabia)
        out["dice_que_no"] = next((t - t0 for t, c in ag.red.suf.cambios if t > t0 and not c), None)
        out["sabe_al_salir"] = bool(ag.red.sabe)
    if ag.red.ram is not None:
        out["ramas"] = [(t, q, i) for t, q, i in ag.red.ram.historia if t >= ag.red.ram.t - m.t]
    return out, ag, o.E


def una(cond: str, ojo: str, s: int, C: dict | None = None) -> dict:
    C = C or criterios()
    X.PG.VERSIONES["transferencia: " + cond] = X.CONDICIONES[cond]
    dd = {k: dict(v, nombre=k) for k, v in C["desafios"].items()}
    t0, out = time.time(), {"cond": cond, "ojo": ojo, "semilla": s, "llegadas": {}, "pasado": {}}
    nueva = lambda: (D.agente(s, "transferencia: " + cond, ojo), 0.5)  # noqa: E731
    redes = {"nueva": nueva()}
    for p, x in (("pong", "bajo"), ("carro", "carro")):
        ag, E = nueva()
        r, ag, E = llegar(ag, dd[x], s + 100_000, E, ojo, C)
        out["pasado"][p], redes[p] = r, (ag, E)
    for p, x in C["llegadas"][ojo]:
        ag, E = copy.deepcopy(redes[p])
        r, ag, E = llegar(ag, dd[x], s + 200_000 + (x == "espejo") * 100_000, E, ojo, C)
        out["llegadas"][f"{p}->{x}"] = r
        if p == "nueva":
            redes["atrapar"] = ag, E
    out["segundos"] = round(time.time() - t0, 1)
    return out


def una_nucleo(cond: str, ojo: str, s: int, C: dict | None = None) -> dict:
    """La misma prueba en Rust (README 4.6), bit a bit. nucleo.SinNucleo si la condición tiene una pieza que no está."""
    from bioelastic.mundo import nucleo
    C, t0 = C or criterios(), time.time()
    dd = {k: dict(v, nombre=k) for k, v in C["desafios"].items()}
    pasado = [dict(de="nueva", guarda=p, desafio=dd[x], semilla=s + 100_000) for p, x in (("pong", "bajo"), ("carro", "carro"))]
    sigue = [dict(de=p, guarda="atrapar" if p == "nueva" else None, desafio=dd[x], semilla=s + 200_000 + (x == "espejo") * 100_000)
             for p, x in C["llegadas"][ojo]]
    R = nucleo.cadenas([nucleo.pedido_cadena(pasado + sigue, s, cerebro=X.CONDICIONES[cond], ojo=ojo, examen=C["examen"])])[0]
    return {"cond": cond, "ojo": ojo, "semilla": s, "llegadas": {f"{p}->{x}": r for (p, x), r in zip(C["llegadas"][ojo], R[2:])},
            "pasado": {"pong": R[0], "carro": R[1]}, "motor": "rust", "segundos": round(time.time() - t0, 1)}
