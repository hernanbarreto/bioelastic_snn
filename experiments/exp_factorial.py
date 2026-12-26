"""Factorial 2 × 2 de los dos cambios que entraron juntos al default en README 6.14: la velocidad por modo
(modos 0 o 0.3) y la tasa (eta 0.1 o 0.3), en los juegos, en W4 y en los bancos externos. Todo lo demás,
igual al default. Criterios en `experiments/factorial_criterios.json`.

Celdas: m0_t01 (el default entre 6.12 y 6.14), m0_t03, m3_t01 y m3_t03 (el default vigente).

    python experiments/exp_factorial.py correr JUEGO --semillas 6000-6039 [--celdas m0_t01,m3_t03] [--dir medicion]
    python experiments/exp_factorial.py w4 --semillas 6200-6239
    python experiments/exp_factorial.py externo
    python experiments/exp_factorial.py analizar [--dir medicion]

JUEGO: montana, montana_moldeada, breakout, carro, pong. Una vida por celda y semilla, con las mismas funciones
y métricas de la batería (6.21), de Pong (6.19) y del examen (5.9). Un observador anota además, sin cambiar la
dinámica (test), qué hacen la política y las ocultas: temperatura, entropía, repetición del acto, spikes, saturación,
y cuánto se mueven solos los rasgos y la política sobre 32 percepciones fijas de la propia vida.

Caché por vida en `results/factorial/<dir>/<juego>/<celda>/s<semilla>.json`.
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
sys.path.insert(0, str(RAIZ / "experiments"))

import exp_bateria as XB  # noqa: E402
import exp_pong as XP  # noqa: E402
from bioelastic.mundo.juegos import vivir  # noqa: E402
from bioelastic.mundo.montana import potencial  # noqa: E402
from bioelastic.mundo.pong import VERSIONES  # noqa: E402

CRITERIOS = RAIZ / "experiments" / "factorial_criterios.json"
SALIDA = RAIZ / "results" / "factorial"
CELDAS = {"m0_t01": dict(modos=0.0, eta=0.1), "m0_t03": dict(modos=0.0, eta=0.3),
          "m3_t01": dict(modos=0.3, eta=0.1), "m3_t03": dict(modos=0.3, eta=0.3)}
VERSIONES.update({f"fac_{k}": v for k, v in CELDAS.items()})
VENTANA = 5000
N_SONDAS, CADA_SONDA, CADA_DERIVA = 32, 50, 1000


def _entropia(p) -> float:
    p = np.asarray(p, float)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


class Observado:
    """Envuelve a un agente con cerebro y anota por ventana de VENTANA pasos, sin tocarlo: solo lee su estado y
    propaga percepciones guardadas por `red.red.forward`, que no cambia ni cobra nada."""

    def __init__(self, ag, montana: bool = False):
        self.ag, self.montana = ag, montana
        self.t = 0
        self.ventanas: list[dict] = []
        self._cero()
        self.sx, self.sphi = [], []         # percepciones fijas: entrada de la red y su parte del actor
        self.H = self.P = None
        self.pot_ep = []                    # MountainCar: energía mecánica máxima de cada episodio
        self._pot = 0.0
        self._a = -1

    def __getattr__(self, k):               # todo lo que no es del observador es del agente
        return getattr(self.__dict__["ag"], k)

    def _cero(self):
        self.s = dict.fromkeys(("temperatura", "entropia", "repite", "E", "spikes", "activ_h", "saturadas", "phi2",
                                "V", "V2", "impulso_a_favor", "en_movimiento"), 0.0)
        self.d = {"deriva_rasgos": [], "deriva_politica": [], "entropia_sondas": [], "dispersion_V": []}
        self.pot_ep = []

    def _sondas(self):
        red = self.ag.red
        H = np.stack([np.concatenate(red.red.forward(x)[1:red.red.L]) for x in self.sx]).astype(float)
        F = np.concatenate([np.stack(self.sphi), red.escala_rasgos * H], 1)
        z = F @ red.W_a.w.T / max(self.ag.emo.temperatura(), 1e-3)
        P = np.exp(z - z.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        if self.H is not None:
            self.d["deriva_rasgos"].append(float(np.linalg.norm(H - self.H) / np.linalg.norm(self.H)))
            self.d["deriva_politica"].append(float(0.5 * np.abs(P - self.P).sum(1).mean()))
        self.d["entropia_sondas"].append(float(np.mean([_entropia(p) for p in P])))
        self.d["dispersion_V"].append(float((F @ red.w_c.w[0]).std()))
        self.H, self.P = H, P

    def paso(self, o) -> int:
        ag, s = self.ag, self.s
        if self.montana:
            if o.antes is not None:
                self.pot_ep.append(max(self._pot, potencial(o.antes.x, o.antes.v)))
                self._pot = 0.0
            else:
                self._pot = max(self._pot, potencial(o.x, o.v))
        a = ag.paso(o)
        red = ag.red
        self.t += 1
        s["temperatura"] += ag.emo.temperatura()
        s["entropia"] += _entropia(red.pi)
        s["repite"] += a == self._a
        self._a = a
        s["E"] += o.E
        s["spikes"] += ag.spikes
        s["activ_h"] += float(red.h.sum())
        s["saturadas"] += float((red.h > 0.95).mean())
        s["phi2"] += float(red.phi @ red.phi)
        s["V"] += red.valor
        s["V2"] += red.valor ** 2
        if self.montana and o.v != 0.0 and a != 1:
            s["en_movimiento"] += 1
            s["impulso_a_favor"] += (a == 2) == (o.v > 0)
        if len(self.sx) < N_SONDAS and self.t % CADA_SONDA == 0:
            self.sx.append(red._x_prev.copy())
            self.sphi.append(red.phi[:len(red.phi) - len(red.h)].copy())
        if self.t % CADA_DERIVA == 0 and len(self.sx) == N_SONDAS:
            self._sondas()
        if self.t % VENTANA == 0:
            v = {k: x / VENTANA for k, x in s.items()}
            v["V_desvio"] = float(np.sqrt(max(v.pop("V2") - v["V"] ** 2, 0.0)))
            m = v.pop("en_movimiento")
            v["impulso_a_favor"] = v["impulso_a_favor"] / m if m else None
            v.update({k: float(np.mean(x)) if x else None for k, x in self.d.items()})
            if self.montana:
                v["potencial_max"] = float(np.mean(self.pot_ep)) if self.pot_ep else None
            else:
                v.pop("impulso_a_favor")
            v["t"] = self.t
            self.ventanas.append({k: (round(x, 5) if isinstance(x, float) else x) for k, x in v.items()})
            self._cero()
        return a


def vida_juego(juego: str, celda: str, s: int, pasos: int | None = None, observar: bool = True) -> dict:
    J = XB.JUEGOS[juego]
    pasos = pasos or XB._criterios()[juego.replace("_moldeada", "")]["pasos_vida"]
    t0 = time.time()
    ag = XB.fabrica(juego, f"fac_{celda}", s)
    if observar:
        ag = Observado(ag, juego.startswith("montana"))
    r = vivir(ag, J["mundo"](J["cfg"](), s), pasos)
    return {"juego": juego, "celda": celda, "semilla": s, "pasos": r["pasos"], "segundos": time.time() - t0,
            "codigo": XB.codigo(), "ep": XB.compactar(r["episodios"]), "spikes_por_paso": r["spikes_por_paso"],
            "sinapsis_por_paso": r["sinapsis_por_paso"], "E_final": r["E_final"],
            "cuenta": {k: float(v) for k, v in ag.red.cuenta.items()},
            "observado": ag.ventanas if observar else []}


def vida_pong(celda: str, s: int, pasos: int | None = None, observar: bool = True) -> dict:
    """La vida de Pong del examen: sesión, 50 000 pasos con dificultad fija y el mundo que evoluciona."""
    pc = XP._criterios()
    caja = {}
    original = XP.fabrica

    def fabrica(cond, cfg, semilla, rl=None):
        ag = original(cond, cfg, semilla, rl)
        caja["ag"] = Observado(ag) if observar else ag
        return caja["ag"]

    XP.fabrica = fabrica
    try:
        r = XP.una_vida(f"fac_{celda}", s, pasos or pc["pasos_vida_evolucion"], pc["pasos_sesion"], False,
                        desde=pc["evolucion_desde"], fija=pc["pasos_vida"])
    finally:
        XP.fabrica = original
    r["celda"] = celda
    r["observado"] = caja["ag"].ventanas if observar else []
    return r


def _guardar(f: pathlib.Path, d: dict):
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, default=float))
    os.replace(tmp, f)


def _rango(s: str) -> list[int]:
    return XB._rango(s)


def correr(juego: str, semillas: list[int], celdas, d: str) -> None:
    for s in semillas:
        for c in celdas:
            f = SALIDA / d / juego / c / f"s{s}.json"
            if f.exists():
                continue
            r = vida_pong(c, s) if juego == "pong" else vida_juego(juego, c, s)
            _guardar(f, r)
            print(juego, c, s, f"{r['segundos']:.0f}s", resumen_vida(juego, r), flush=True)


def correr_w4(semillas: list[int], celdas, d: str) -> None:
    import examen as EX
    cr = EX.criterios()
    for s in semillas:
        for c in celdas:
            f = SALIDA / d / "w4" / c / f"s{s}.json"
            if f.exists():
                continue
            r = EX._w4({"nombre": c, "cerebro": CELDAS[c]}, s, cr)
            r["codigo"] = XB.codigo()
            _guardar(f, r)
            print("w4", c, s, f"{r['segundos']:.0f}s", {k: v["valor"] for k, v in r.items() if isinstance(v, dict)},
                  flush=True)


# ------------------------------------------------------------------ medidas por vida (más alto es mejor)
def medidas(juego: str, r: dict) -> dict:
    """{medida: (valor, binario o None)}. Las decisivas y las descriptivas, según los criterios."""
    if juego == "pong":
        pc = XP._criterios()
        ses, vi, ev = r["sesion"]["resto"], r["vida"]["resto"], r["evolucion"]
        ll = XP.llega(r, pc["criterio_tasa"])
        niv = ev.get("nivel_final", 0)
        return {"pong_sesion": (ses["largo_medio"], ses["tasa_golpe"] > pc["azar_tasa_resto_p95"]),
                "pong_vida": (vi["tasa_golpe"], ll), "pong_mundo": (float(niv), niv >= pc["nivel_binario"]),
                "pong_rapidez": (-XP.pasos_hasta_criterio(r, pc["criterio_tasa"]), ll),
                "pong_spikes": (-r["spikes_por_paso"], None)}
    base = juego.replace("_moldeada", "")
    m = XB.metricas_vida(base, r, XB._criterios())
    out = {f"{juego}_final": (m["final"], m["llega"]), f"{juego}_rapidez": (-m["pasos_hasta"], m["llega"]),
           f"{juego}_spikes": (-r["spikes_por_paso"], None)}
    if base == "montana":
        E = XB.episodios_de(r)
        x = np.array([e[4] for e in E], float)
        k = int(np.argmax(x)) if x.any() else None
        out["primera_llegada"] = (-m["primer_exito"], m["alguna_cima"])
        # después de la primera: fracción de los 100 episodios siguientes que llegan (solo si quedan 100)
        if k is not None and len(x) - k - 1 >= 100:
            out["despues_de_llegar"] = (float(x[k + 1:k + 101].mean()), bool(x[k + 1:k + 101].mean() >= 0.5))
    if base == "breakout":
        out["breakout_sigue"] = (float(m["final"] >= 6.0), m["final"] >= 6.0)
    return {k: (float(a), None if b is None else bool(b)) for k, (a, b) in out.items()}


def resumen_vida(juego: str, r: dict) -> str:
    return " ".join(f"{k}={v[0]:.3g}" for k, v in medidas(juego, r).items())


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("correr")
    a.add_argument("juego", choices=["montana", "montana_moldeada", "breakout", "carro", "pong"])
    b = sub.add_parser("w4")
    for p in (a, b):
        p.add_argument("--semillas", required=True)
        p.add_argument("--celdas", default=",".join(CELDAS))
        p.add_argument("--dir", default="medicion")
    args = ap.parse_args()
    if args.cmd == "correr":
        correr(args.juego, _rango(args.semillas), args.celdas.split(","), args.dir)
    else:
        correr_w4(_rango(args.semillas), args.celdas.split(","), args.dir)


if __name__ == "__main__":
    main()
