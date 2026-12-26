"""Pong: prueba de maestría (README 6.19). ¿La red llega al comportamiento ideal si no se le limita el
tiempo? Criterios en `experiments/pong_maestria_criterios.json`, preinscritos antes de correr.

Una vida por semilla, sin reiniciar el cerebro:
  1. juego fijo en el nivel 0 hasta una racha de `racha_ideal` llegadas seguidas sin errar (o hasta
     `tope_fijo` pasos);
  2. desde ahí el mundo evoluciona con la regla del entrenador de 6.19 hasta el nivel 30 (o hasta
     `tope_total` pasos).
Se registra a lo largo de la vida la tasa de golpe, la racha, el nivel, la temperatura de la política,
la entropía y la probabilidad máxima del actor, la energía y los spikes; y, en puntos de control,
una evaluación congelada (sin aprender, en una copia aparte) con la política estocástica y con la
acción de máxima probabilidad, para separar el ruido de la política del aprendizaje.

Diagnóstico de la información (`referencias`): controles que ven solo lo que ve la red (sitio de
lugar ahora y antes, tasa, sitio de la paleta si lo hay): el seguidor codificado y el interceptor
codificado de dos cuadros, en la escalera del mundo que evoluciona.

    python experiments/exp_pong_maestria.py referencias
    python experiments/exp_pong_maestria.py correr VARIANTE --semillas 500-509
    python experiments/exp_pong_maestria.py analizar
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import pathlib
import sys
import time
from dataclasses import asdict, replace

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from bioelastic.mundo.pong import (BAJAR, N_ACTOS, QUIETO, SUBIR, AgenteInterceptor, AgentePong,  # noqa: E402
                                   AgenteSeguidor, AgenteSeguidorCodificado, ConfigPong, MundoPong, ObsPong,
                                   codificar, jugar, llegada, sitio, tasa)

CRITERIOS = RAIZ / "experiments" / "pong_maestria_criterios.json"
SALIDA = RAIZ / "results" / "pong" / "maestria"
VIDEOS = RAIZ / "results" / "pong" / "videos" / "registros"


def _criterios() -> dict:
    return json.loads(CRITERIOS.read_text())


class InterceptorCodificado:
    """Interceptor que ve solo lo que ve la red: el sitio relativo ahora y en el paso anterior, la tasa
    (distancia horizontal) y, si el mundo lo da, el sitio de la paleta. Estima la posición con el
    centro de cada sitio, la velocidad con la diferencia de dos cuadros y la llegada con el método de
    las imágenes."""
    aprende = False

    def __init__(self, cfg: ConfigPong, semilla: int = 0):
        self.cfg = cfg
        self.prev = None
        self.spikes = self.sinapsis = 0

    def paso(self, o: ObsPong) -> int:
        c = self.cfg
        s = sitio(o, c)
        if s < 0:
            self.prev = None
            return QUIETO
        w = c.alto / c.sitios
        rel = (s + 0.5) * w - c.alto / 2
        if c.sitios_paleta:
            k = int(np.clip(np.floor(o.py / c.alto * c.sitios_paleta), 0, c.sitios_paleta - 1))
            pyc = (k + 0.5) * c.alto / c.sitios_paleta
        else:
            pyc = c.alto / 2
        y = pyc + rel
        x = (tasa(o, c) - 0.1) / 0.9 * c.ancho
        a = QUIETO
        if self.prev is not None:
            vx, vy = x - self.prev[0], y - self.prev[1]
            if abs(vx) > 1e-6:
                e = llegada(ObsPong(True, x, y, vx, vy, pyc, False, False, 0.0), c) - pyc
                if abs(e) > w / 2:
                    a = SUBIR if e > 0 else BAJAR
        self.prev = (x, y)
        return a


def referencias(semillas=range(100, 110), pasos=300000) -> dict:
    """Nivel que alcanzan en la escalera los controles con la información de la red y los exactos."""
    out = {}
    for nombre, (S, SP) in {"8": (8, 0), "32_32": (32, 32)}.items():
        cfg = replace(ConfigPong(), sitios=S, sitios_paleta=SP, evolucion_desde=2000)
        fila = {}
        for ref, A in (("seguidor_codificado", AgenteSeguidorCodificado), ("interceptor_codificado", InterceptorCodificado),
                       ("seguidor", AgenteSeguidor), ("interceptor", AgenteInterceptor)):
            nv = [jugar(A(cfg, s), cfg, s, pasos)["nivel_final"] for s in semillas]
            fila[ref] = {"niveles": nv, "mediana": float(np.median(nv))}
            print(nombre, ref, sorted(nv), flush=True)
        out[nombre] = fila
    SALIDA.mkdir(parents=True, exist_ok=True)
    (SALIDA / "referencias.json").write_text(json.dumps(out, indent=1))
    return out


def _evaluar_congelado(agente: AgentePong, cfg: ConfigPong, nivel: int, semilla: int, pasos: int) -> dict:
    """La misma red en una copia, sin aprender, en un mundo fijo en `nivel`: tasa de golpe con la
    política estocástica y con la acción de máxima probabilidad."""
    m0 = MundoPong(cfg, 0)
    v, L = m0.parametros_nivel(nivel)
    cfg_n = replace(cfg, v_pelota=v, paleta=L, evolucion_desde=0)
    out = {}
    for modo in ("estocastica", "codiciosa"):
        ag = copy.deepcopy(agente)
        red = ag.red
        m = MundoPong(cfg_n, semilla)
        o = m.observar()
        prev = np.zeros(cfg.sitios)
        acc = -1
        rng = np.random.default_rng(semilla + 5)
        g = e = 0
        T = ag.emo.temperatura()
        for _ in range(pasos):
            x = codificar(o, cfg_n, prev, acc, 0.0)
            red.percibir(x, None)
            z = red.W_a.w @ red.phi
            if modo == "codiciosa":
                a = int(np.argmax(z))
            else:
                z = z / max(T, 1e-3)
                p = np.exp(z - z.max())
                p /= p.sum()
                a = int(np.searchsorted(np.cumsum(p), rng.random() * (1 - 1e-12)))
            prev = x[:cfg.sitios].copy()
            acc = a
            o = m.paso(a)
            g += int(o.golpe)
            e += int(o.error)
        out[modo] = {"golpes": g, "errores": e, "tasa_golpe": g / max(g + e, 1)}
    return out


def una_vida(variante: str, semilla: int, crit: dict, grabar: bool) -> dict:
    var = crit["variantes"][variante]
    cfg = replace(ConfigPong(), sitios=var["sitios"], sitios_paleta=var["sitios_paleta"])
    ag = AgentePong(cfg, semilla, "default")
    m = MundoPong(cfg, semilla)
    o = m.observar()
    R_ideal, tope_fijo, tope = crit["racha_ideal"], crit["tope_fijo"], crit["tope_total"]
    V = crit["ventana_serie"]
    cada_eval, pasos_eval = crit["evaluacion_cada"], crit["evaluacion_pasos"]
    racha = racha_max = 0
    t_ideal = t_evol = t_nivel_max = None
    serie, evals = [], []
    w = dict(g=0, e=0, temp=0.0, ent=0.0, pmax=0.0, spk=0.0, n=0)
    buf: list = []
    clip_racha = clip_nivel_llegada = None
    nivel_max_visto = 0
    t0 = time.time()
    for t in range(tope):
        a = ag.paso(o)
        pi = ag.red.pi
        w["temp"] += ag.emo.temperatura()
        w["ent"] += float(-(pi * np.log(pi + 1e-12)).sum())
        w["pmax"] += float(pi.max())
        w["spk"] += ag.spikes
        w["n"] += 1
        o = m.paso(a, ag.spikes, ag.sinapsis)
        if o.golpe:
            racha += 1
            w["g"] += 1
        if o.error:
            racha = 0
            w["e"] += 1
        racha_max = max(racha_max, racha)
        if grabar:
            buf.append([t + 1, int(o.bola), round(o.bx, 2), round(o.by, 2), round(o.py, 2), int(o.golpe),
                        int(o.error), round(o.E, 3), m.nivel, round(m.pal, 2), racha])
            if len(buf) > crit["cuadros_video"]:
                buf.pop(0)
        if t_ideal is None and m.nivel == 0 and racha >= R_ideal:
            t_ideal = t + 1
            if grabar:
                clip_racha = buf[:]
        if t_evol is None and (t_ideal is not None or t + 1 >= tope_fijo):
            t_evol = t + 1
            m.cfg = replace(m.cfg, evolucion_desde=t + 2)
        if m.nivel > nivel_max_visto:
            nivel_max_visto = m.nivel
            t_nivel_max = t + 1
            if grabar:
                clip_nivel_llegada = {"t": t + 1, "cuadros": [], "antes": buf[-60:]}
        if grabar and clip_nivel_llegada is not None and len(clip_nivel_llegada["cuadros"]) < crit["cuadros_video"] \
                and clip_nivel_llegada["t"] <= t + 1:
            clip_nivel_llegada["cuadros"].append(buf[-1])
        if (t + 1) % V == 0:
            n = w["n"]
            serie.append([t + 1, w["g"], w["e"], w["temp"] / n, w["ent"] / n, w["pmax"] / n, w["spk"] / n, m.E,
                          m.nivel, racha_max])
            w = dict(g=0, e=0, temp=0.0, ent=0.0, pmax=0.0, spk=0.0, n=0)
        if (t + 1) % cada_eval == 0:
            ev = _evaluar_congelado(ag, cfg, m.nivel, semilla + 1000, pasos_eval)
            evals.append({"t": t + 1, "nivel": m.nivel, **ev})
            print(f"  s{semilla} t={t + 1} nivel {m.nivel} racha_max {racha_max} "
                  f"congelada {ev['estocastica']['tasa_golpe']:.3f} codiciosa {ev['codiciosa']['tasa_golpe']:.3f} "
                  f"{time.time() - t0:.0f}s", flush=True)
        if m.nivel >= m.cfg.nivel_max:
            break
    res = {"variante": variante, "semilla": semilla, "pasos": t + 1, "segundos": time.time() - t0,
           "t_racha_ideal": t_ideal, "racha_max": racha_max, "t_inicio_evolucion": t_evol,
           "nivel_final": m.nivel, "t_nivel_final": t_nivel_max, "cambios": m.cambios,
           "bloques_subida": m.bloques_subida, "serie": serie, "evaluaciones": evals, "cfg": asdict(cfg)}
    if grabar:
        res["video"] = {"racha": clip_racha, "nivel_max_llegada": clip_nivel_llegada,
                        "final": buf[-crit["cuadros_video"]:]}
    return res


def correr(variante: str, semillas: list[int], grabar: set[int]) -> None:
    crit = _criterios()
    d = SALIDA / variante
    d.mkdir(parents=True, exist_ok=True)
    for s in semillas:
        f = d / f"s{s}.json"
        if f.exists():
            continue
        res = una_vida(variante, s, crit, s in grabar)
        v = res.pop("video", None)
        if v is not None:
            VIDEOS.mkdir(parents=True, exist_ok=True)
            (VIDEOS / f"maestria_{variante}_s{s}.json").write_text(json.dumps(
                {"version": "default", "variante": variante, "semilla": s, "tipo_semilla": "medición",
                 "cfg": res["cfg"], "video": v}))
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(res, default=float))
        os.replace(tmp, f)
        print(f"{variante} s{s} {res['segundos']:.0f}s racha_max {res['racha_max']} ideal_fijo {res['t_racha_ideal']} "
              f"nivel {res['nivel_final']} pasos {res['pasos']}", flush=True)


def analizar() -> dict:
    crit = _criterios()
    out = {}
    for variante, var in crit["variantes"].items():
        R = [json.loads(f.read_text()) for f in sorted((SALIDA / variante).glob("s*.json"))]
        if not R:
            continue
        fila = {"n": len(R), "semillas": [r["semilla"] for r in R],
                "ideal_fijo_alcanzado": sum(r["t_racha_ideal"] is not None for r in R),
                "paso_ideal_fijo": [r["t_racha_ideal"] for r in R],
                "racha_max": [r["racha_max"] for r in R],
                "nivel_final": [r["nivel_final"] for r in R],
                "ideal_evolucion_alcanzado": sum(r["nivel_final"] >= 30 for r in R),
                "pasos": [r["pasos"] for r in R]}
        # diagnóstico en el último punto de control del tramo fijo y en el último de la vida
        ult = [r["evaluaciones"][-1] for r in R if r["evaluaciones"]]
        fila["congelada_ultima"] = [{"nivel": e["nivel"], "estocastica": e["estocastica"]["tasa_golpe"],
                                     "codiciosa": e["codiciosa"]["tasa_golpe"]} for e in ult]
        fila["temperatura_inicio_fin"] = [[r["serie"][0][3], r["serie"][-1][3]] for r in R if r["serie"]]
        fila["pmax_inicio_fin"] = [[r["serie"][0][5], r["serie"][-1][5]] for r in R if r["serie"]]
        out[variante] = fila
    (SALIDA / "resumen.json").write_text(json.dumps(out, indent=1, default=float))
    return out


def _rango(s: str) -> list[int]:
    out = []
    for p in s.split(","):
        a, _, b = p.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("referencias")
    a = sub.add_parser("correr")
    a.add_argument("variante")
    a.add_argument("--semillas", required=True)
    a.add_argument("--grabar", default="")
    sub.add_parser("analizar")
    args = ap.parse_args()
    if args.cmd == "referencias":
        referencias()
    elif args.cmd == "correr":
        correr(args.variante, _rango(args.semillas), set(_rango(args.grabar)) if args.grabar else set())
    else:
        print(json.dumps(analizar(), indent=1, default=float))


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior()         # medición cerrada: su «default» es el de entonces, sin sueño (README 6.26)
    main()
