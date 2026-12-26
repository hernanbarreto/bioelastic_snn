"""Consolidación en la sinapsis (dendritas/consolidacion.py): pilotos, control de tasa a igual cambio total y
lectura de la medición. Criterios en experiments/consolidacion_criterios.json. La medición usa el examen
único (experiments/examen.py) con 20 semillas; este archivo hace lo que el examen no hace.

    python experiments/exp_consolidacion.py calibrar      grilla en semillas piloto, con caché por vida
    python experiments/exp_consolidacion.py elegir        aplica la regla preinscrita
    python experiments/exp_consolidacion.py calibrar toda | elegir toda      lo mismo con la cadena en toda la red
    python experiments/exp_consolidacion.py bancos        toda la red en dos bancos, semillas piloto (descriptivo)
    python experiments/exp_consolidacion.py igualar CONF  tasa del control con el mismo cambio total que CONF

Nombres de configuración: «default»; «c<N>_t<tau>» (N variables, solo actor y crítico); «ct<N>_t<tau>» (toda
la red); «r<f>» (una variable y la plasticidad del actor y del crítico por f: el control que solo aprende más
despacio).
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "experiments"))

import examen as EX  # noqa: E402
from bioelastic.mundo.cerebro import CerebroTasas  # noqa: E402
from bioelastic.mundo.pong import VERSIONES  # noqa: E402

CRIT = RAIZ / "experiments" / "consolidacion_criterios.json"
PILOTO = RAIZ / "results" / "consolidacion" / "piloto"
MEDIDAS = ("pong_vida", "pong_mundo", "breakout", "carro")


def cerebro(nombre: str) -> dict:
    if nombre in ("default", "default_m2"):          # _m2: el mismo cerebro, corrido en la segunda máquina
        return {}
    if nombre[0] == "r":
        return {"consolidacion": {"variables": 1, "tasa": float(nombre[1:])}}
    a, b = nombre.split("_t")
    donde = "toda" if a.startswith("ct") else "accion"
    return {"consolidacion": {"variables": int(a.lstrip("ct")), "tau": float(b), "donde": donde}}


def vida(nombre: str, mundo: str, s: int) -> dict:
    """Una vida con las métricas del examen, más la cuenta del cerebro (spikes, sinapsis, cambio total)."""
    f = PILOTO / nombre / mundo / f"s{s}.json"
    if f.exists():
        return json.loads(f.read_text())
    VERSIONES[nombre] = cerebro(nombre)
    redes = []
    ini = CerebroTasas.__init__

    def nuevo(self, *a, **k):
        ini(self, *a, **k)
        redes.append(self)

    CerebroTasas.__init__ = nuevo
    t0 = time.process_time()
    try:
        cr = EX.criterios()
        r = EX._pong(nombre, s, cr) if mundo == "pong" else EX._juego(mundo, nombre, s, cr)
    finally:
        CerebroTasas.__init__ = ini
    red = redes[-1]
    r["cuenta"] = {k: float(v) for k, v in red.cuenta.items()}
    r["E_final"] = float(red._E_prev)
    r["cpu_s"] = time.process_time() - t0
    EX._guardar(f, r)
    print(nombre, mundo, s, {k: round(r[k]["valor"], 3) for k in r if isinstance(r[k], dict) and "valor" in r[k]},
          "E %.1f" % r["E_final"], "cpu %.0f" % r["cpu_s"], flush=True)
    return r


def _valores(nombre: str, semillas, mundos=("pong", "breakout", "carro")) -> dict:
    out: dict = {}
    for s in semillas:
        for m in mundos:
            for k, v in vida(nombre, m, s).items():
                if isinstance(v, dict) and "valor" in v:
                    out.setdefault(k, []).append(v["valor"])
    return {k: np.array(v, float) for k, v in out.items()}


def _grilla(c: dict, donde: str) -> list[str]:
    return [("ct" + n[1:]) if donde == "toda" else n for n in c["grilla"]]


def calibrar(donde: str = "accion"):
    c = json.loads(CRIT.read_text())["calibracion"]
    for s in c["semillas"]:
        for n in ["default", *_grilla(c, donde)]:
            for m in ("pong", "carro", "breakout"):
                vida(n, m, s)


def _base(n: str, m: str, s: int, viejas: set) -> str:
    """El default pareado de una vida de la grilla: el de la misma máquina (enmienda 3)."""
    return "default" if not n.startswith("ct") or f"{n}/{m}/s{s}.json" in viejas else "default_m2"


def elegir(donde: str = "accion") -> dict:
    """Media, sobre las cuatro medidas, de la diferencia pareada con el default en desvíos del default. Cada vida
    se compara con el default de su misma máquina (enmienda 3)."""
    viejas = set(json.loads(CRIT.read_text())["enmienda_3"]["vidas_maquina_1"])
    c = json.loads(CRIT.read_text())["calibracion"]
    ss = c["semillas"]
    B = _valores("default", ss)
    out = {}
    for n in _grilla(c, donde):
        A = _valores(n, ss)
        P = {k: np.array([vida(_base(n, m, s, viejas), m, s)[k]["valor"] for s in ss], float)
             for k, m in zip(MEDIDAS, ("pong", "pong", "breakout", "carro"))}
        z = {k: float((A[k] - P[k]).mean() / B[k].std(ddof=1)) for k in MEDIDAS}
        spk = np.mean([(vida(n, m, s)["cuenta"]["spk_percibir"] + vida(n, m, s)["cuenta"]["spk_aprender"]) /
                       vida(n, m, s)["cuenta"]["pasos"] for m in ("pong", "breakout", "carro") for s in ss])
        out[n] = {"puntaje": float(np.mean(list(z.values()))), "z": z, "spikes_por_paso": float(spk),
                  "medias": {k: float(A[k].mean()) for k in A}}
    out["default"] = {"medias": {k: float(v.mean()) for k, v in B.items()}}
    (PILOTO / ("eleccion.json" if donde == "accion" else f"eleccion_{donde}.json")).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


def bancos() -> dict:
    import exp_externo as XE
    c = json.loads(CRIT.read_text())["calibracion"]
    eta = EX.criterios()["externo"]["eta_default"]
    out = {}
    for banco, ss in (("smnist_mir", range(110, 120)), ("pmnist_agem", (110, 111))):
        R = {}
        # enmienda 2: en el permutado, solo la primera configuración
        for n in ["default", *_grilla(c, "toda")][:2 if banco == "pmnist_agem" else None]:
            hp = {"eta": eta[banco], "eps": 0.3}
            if n != "default":
                co = cerebro(n)["consolidacion"]
                hp.update(variables=co["variables"], tau=co["tau"])
            R[n] = []
            for s in ss:
                f = PILOTO / n / banco / f"s{s}.json"
                if not f.exists():
                    r = XE.correr(banco, "h3c_lo_vm" if n == "default" else "h3c_lo_vm_co", hp, s)
                    EX._guardar(f, {k: r[k] for k in ("en_linea", "A", "F", "cpu_s") if k in r})
                    print(n, banco, s, round(r["en_linea"], 4), round(r["A"], 4), flush=True)
                R[n].append(json.loads(f.read_text()))
        out[banco] = {n: {k: float(np.mean([r[k] for r in v])) for k in ("en_linea", "A", "F")} for n, v in R.items()}
    (PILOTO / "bancos.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


def igualar(nombre: str, factores=(0.25, 0.5), semillas=(100, 101, 102)) -> float:
    """El factor de tasa del control: el que da el mismo cambio total del actor y del crítico (suma de
    |W(t + 1000) - W(t)|) que la cadena, por interpolación en log-log, en Pong y CartPole."""
    def rec(n):
        return float(np.mean([np.log(vida(n, m, s)["cuenta"]["recorrido_accion"]) for m in ("pong", "carro")
                              for s in semillas]))
    y = rec(nombre)
    X, Y = np.log(factores), [rec(f"r{f}") for f in factores]
    b = (Y[1] - Y[0]) / (X[1] - X[0])
    f = float(np.exp(X[0] + (y - Y[0]) / b))
    out = {"conf": nombre, "log_recorrido": y, "factores": dict(zip(map(str, factores), Y)), "factor": f}
    (PILOTO / f"igualar_{nombre}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return f


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior()         # medición cerrada: su «default» es el de entonces, sin sueño (README 6.26)
    {"calibrar": calibrar, "elegir": elegir, "igualar": igualar, "bancos": bancos}[sys.argv[1]](*sys.argv[2:])
