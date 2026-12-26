"""El valor de lo desconocido contra el default y sus controles (README, Curiosidad por progreso). Reusa las vidas,
las métricas y la regla de exp_curiosidad.py (6.28), con sus propios criterios (`progreso_criterios.json`) y su
propia caché (`results/progreso/<mundo>/<dir>/<cond>/s<semilla>.json`; W4 en `results/progreso/w4/`).

Condiciones:
  default    el default vigente, corrido en esta máquina
  des        CerebroTasas(desconocido=w), con el w fijado; des_<w> en la calibración
  des_azar   el mismo delta_u, pero el de otro paso al azar de los últimos 1 000: igual tamaño, sin dirección
  grande     el default con 38 + 38 ocultas en lugar de 32 + 32 (el control de capacidad de 6.28)
  cu         C de 6.28, la novedad como premio, w 9
  cu_tarde   C sin el premio de los primeros 4 000 pasos

    python experiments/exp_progreso.py correr MUNDO COND[,COND] A-B DIR [PASOS]
    python experiments/exp_progreso.py w4 COND[,COND] A-B
    python experiments/exp_progreso.py calibrar          # la regla de calibración y la compuerta, entera
    python experiments/exp_progreso.py medir             # la cola de medición preinscrita
    python experiments/exp_progreso.py veredicto
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
from collections import deque

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RAIZ), str(RAIZ / "experiments")]
os.environ["NECESIDAD"] = "cur"                    # el diseño de W4 de 6.28, sin cambios
os.environ["NECESIDAD_SALIDA"] = str(RAIZ / "results" / "progreso" / "w4")

import exp_curiosidad as C  # noqa: E402
from bioelastic.mundo.cerebro import CerebroTasas  # noqa: E402
from bioelastic.mundo.pong import VERSIONES  # noqa: E402
from exp_bateria import ic_media  # noqa: E402

C.CRITERIOS = RAIZ / "experiments" / "progreso_criterios.json"
C.SALIDA = SALIDA = RAIZ / "results" / "progreso"
_aprender = CerebroTasas.aprender


def preparar(cond: str) -> None:
    """Registra la condición como versión del cerebro e instala, solo en este proceso, lo que cambia."""
    fij = C.criterios().get("fijados") or {}
    VERSIONES["grande"] = dict(ocultas=C.OCULTAS_GRANDE)
    VERSIONES["cu"] = VERSIONES["cu_tarde"] = dict(curiosidad=9.0)
    if cond in ("des", "des_azar"):
        VERSIONES[cond] = dict(desconocido=float(fij["desconocido"]))
    elif cond.startswith("des_"):              # des_<w>, y des_<w>_azar en el diagnóstico
        VERSIONES[cond] = dict(desconocido=float(cond.removesuffix("_azar")[4:]))
    elif cond.startswith("exp_"):              # exp_<w>, y exp_<w>_azar: explorar en la elección
        VERSIONES[cond] = dict(explorar=float(cond.removesuffix("_azar")[4:]))
    azar, cola = np.random.default_rng(77), deque(maxlen=1000)

    def aprender(self, delta, ganancia):
        if cond == "cu_tarde" and self.cuenta["pasos"] < 4000:
            self.novedad = 0.0
        elif cond.endswith("_azar"):
            cola.append(self.delta_u)
            self.delta_u = cola[int(azar.integers(len(cola)))]
        _aprender(self, delta, ganancia)

    CerebroTasas.aprender = aprender if cond == "cu_tarde" or cond.endswith("_azar") else _aprender


def correr(mundo: str, conds, semillas, d: str, pasos: int | None = None) -> None:
    for s in semillas:                          # por semilla: un corte deja pares completos
        for c in conds:
            preparar(c)
            C.correr(mundo, [c], [s], d, pasos)


def w4(conds, semillas) -> None:
    N = C._necesidad()
    for s in semillas:
        for c in conds:
            preparar(c)
            if c != "vm" and c != "cu":
                ex = dict(N.CONDICIONES["vm"][2], **VERSIONES[c])
                N.CONDICIONES[c] = (*N.CONDICIONES["vm"][:2], ex)
            N.correr([c], [s])


def _m(mundo, d, cond, sem):
    return [C.metricas(mundo, json.loads((SALIDA / mundo / d / cond / f"s{s}.json").read_text())) for s in sem]


def danos(cond: str) -> dict:
    """La compuerta: cada medida, más alto es mejor. Daña si el IC de la diferencia es todo negativo o si la media
    baja más de medio desvío entre semillas del default (progreso_criterios.json, calibracion.compuerta)."""
    cal = C.criterios()["calibracion"]
    sem = list(range(*cal["semillas_compuerta"]))
    out = {}
    correr("pong8", ["default", cond], sem, "calibracion", 50000)
    correr("carro", ["default", cond], sem, "calibracion")
    w4(["vm", cond], sem)
    for mundo, k, signo in (("pong8", "sesion_largo", 1), ("pong8", "tasa_final", 1), ("carro", "final", 1),
                            ("carro", "pasos_hasta", -1)):
        a, b = (np.array([signo * float(m[k]) for m in _m(mundo, "calibracion", c, sem)]) for c in (cond, "default"))
        out[f"{mundo}:{k}"] = {**ic_media(a - b), "sd": float(b.std(ddof=1))}
    N = C._necesidad()
    for k in ("vida", "pred_real_acierto"):
        a, b = (np.array([float(N._hecho(f"{N.PREFIJO}_{c}_s{s}")[k]) for s in sem]) for c in (cond, "vm"))
        out[f"w4:{k}"] = {**ic_media(a - b), "sd": float(b.std(ddof=1))}
    for v in out.values():
        v["dana"] = bool(v["ic95"][1] < 0 or v["media"] < -0.5 * v["sd"])
    return out


def calibrar() -> dict:
    cal = C.criterios()["calibracion"]
    sem = list(range(*cal["semillas_montana"]))
    out = {"montana": {}, "compuerta": {}, "elegido": None}
    correr("montana", ["default"] + [f"des_{w:g}" for w in cal["grilla"]], sem, "calibracion")
    for c in ["default"] + [f"des_{w:g}" for w in cal["grilla"]]:
        M = _m("montana", "calibracion", c, sem)
        out["montana"][c] = {"cumplen": sum(bool(m["llega"]) for m in M), "llegan": sum(bool(m["alguna_cima"]) for m in M),
                             "final": float(np.mean([m["final"] for m in M])), "spikes": float(np.mean([m["spikes"] for m in M]))}
        print(c, out["montana"][c], flush=True)
    pasan = [w for w in cal["grilla"] if out["montana"][f"des_{w:g}"]["cumplen"] >= cal["minimo_montana"]]
    for w in sorted(pasan):
        d = danos(f"des_{w:g}")
        out["compuerta"][f"des_{w:g}"] = d
        for k, v in d.items():
            print(f"des_{w:g}", k, round(v["media"], 4), [round(x, 4) for x in v["ic95"]], "DAÑA" if v["dana"] else "", flush=True)
        if not any(v["dana"] for v in d.values()):
            out["elegido"] = w
            break
    C._guardar(SALIDA / "calibracion.json", out)
    print("elegido", out["elegido"], flush=True)
    return out


def medir() -> None:
    crit = C.criterios()
    if (crit.get("fijados") or {}).get("desconocido") is None:
        raise SystemExit("sin w fijado: la compuerta no pasó o no se registró")
    for mundo, conds in crit["medicion"]["cola"]:
        if mundo == "w4":
            w4(conds, range(*crit["medicion"]["semillas_w4"]))
        else:
            correr(mundo, conds, range(*crit["mundos"][mundo]["semillas_medicion"]), "medicion")


def veredicto() -> dict:
    crit = C.criterios()
    res = {}
    for mundo in crit["mundos"]:
        sem = range(*crit["mundos"][mundo]["semillas_medicion"])
        R = {}
        for d in sorted((SALIDA / mundo / "medicion").glob("*")):
            if d.is_dir():
                x = {s: json.loads((d / f"s{s}.json").read_text()) for s in sem if (d / f"s{s}.json").exists()}
                R[d.name] = {s: C.metricas(mundo, r) for s, r in x.items()}
        for nombre, niveles in C.pruebas(mundo).items():
            for b in R:
                if "des" in R and b != "des":
                    res[f"{nombre}:des_vs_{b}"] = C._prioridad(R["des"], R[b], niveles)
    comp = {k.split(":")[0]: v for k, v in res.items() if k.endswith("_vs_default")}
    w = None
    try:
        w = C.veredicto_w4("des", semillas=list(range(*crit["medicion"]["semillas_w4"])))
    except (KeyError, FileNotFoundError):
        pass
    out = {"juicio": C.juzgar(comp, w), "w4": w, "comparaciones": res}
    C._guardar(SALIDA / "veredicto.json", out)
    for k, v in res.items():
        print(k, v["veredicto"], v["decide"], [(n["metrica"], round(n["media"], 3), [round(x, 3) for x in n["ic95"]],
                                               n["mcnemar_solo_a"], n["mcnemar_solo_b"]) for n in v["niveles"]])
    print(json.dumps({"juicio": out["juicio"], "w4": w and {k: w[k] for k in w if k != "flujos_por_paso"}}, indent=1,
                     ensure_ascii=False, default=float))
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "correr":
        correr(a[1], a[2].split(","), C._rango(a[3]), a[4], int(a[5]) if len(a) > 5 else None)
    elif a[0] == "w4":
        w4(a[1].split(","), C._rango(a[2]))
    else:
        {"calibrar": calibrar, "medir": medir, "veredicto": veredicto}[a[0]]()
