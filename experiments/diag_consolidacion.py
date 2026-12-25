"""Diagnóstico previo a la consolidación en la sinapsis (descriptivo, semillas piloto 100 y siguientes,
fuera de toda medición; no cambia la red).

Pregunta: ¿hay algo que una variable lenta pueda filtrar? La consolidación guarda el promedio de la
variable rápida y la atrae hacia él. Sirve solo si los pesos del actor y del crítico oscilan alrededor de
un valor útil: entonces el promedio juega mejor que el valor instantáneo. Si los pesos derivan sin volver,
el promedio es una política vieja y juega peor.

Desde el paso T0 de una vida del default, la misma red sigue T1 pasos en copias con el mismo mundo:

  vivo         el default
  lento        el actor y el crítico con la décima parte de la plasticidad
  congelado    el actor y el crítico quietos en su valor instantáneo
  prom3k       quietos en la media móvil de sus pesos, con tau 3 000 pasos
  prom30k      quietos en la media móvil de sus pesos, con tau 30 000 pasos

La corteza sigue aprendiendo en las cinco. Además, la función de estructura de los pesos del actor y del
crítico en los últimos 32 000 pasos antes de T0, D(tau) = media |W(t + tau) - W(t)|^2: crece como tau si los
pesos caminan al azar, como tau^2 si derivan en una dirección, y se aplana si oscilan alrededor de un valor.

Mundos: pong (nivel 0 fijo), pong_nivel (el mundo evoluciona hasta T0 y después queda en el nivel
alcanzado), breakout y carro.

    python experiments/diag_consolidacion.py correr 100-109
    python experiments/diag_consolidacion.py resumen
"""
from __future__ import annotations

import copy
import json
import os
import pathlib
import sys
import time
from dataclasses import replace

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "experiments"))

from bioelastic.mundo.pong import AgentePong, ConfigPong, MundoPong  # noqa: E402

SALIDA = RAIZ / "results" / "consolidacion" / "diagnostico"
MUNDOS = {"pong": (100_000, 20_000), "pong_nivel": (150_000, 20_000), "breakout": (100_000, 20_000),
          "carro": (40_000, 15_000)}
RAMAS = ("vivo", "lento", "congelado", "prom3k", "prom30k")
TAUS = {"prom3k": 3_000.0, "prom30k": 30_000.0}
CADA, VENTANA = 500, 32_000


def crear(mundo: str, s: int):
    if mundo.startswith("pong"):
        cfg = replace(ConfigPong(), evolucion_desde=50_000) if mundo == "pong_nivel" else ConfigPong()
        return AgentePong(cfg, s), MundoPong(cfg, s)
    import exp_bateria as XB
    J = XB.JUEGOS[mundo]
    return XB.fabrica(mundo, "default", s), J["mundo"](J["cfg"](), s)


def _marca(mundo: str, m) -> tuple[float, float]:
    """(logros, fallas) acumulados: golpes y errores; ladrillos y pelotas perdidas; pasos y caídas."""
    if mundo.startswith("pong"):
        g = sum(e[1] for e in m.eventos)
        return float(g), float(len(m.eventos) - g)
    ter = [e for e in m.episodios if e[4]]
    if mundo == "breakout":
        return float(sum(e[2] for e in m.episodios)), float(len(ter))
    return float(m.t), float(len(ter))


def correr(ag, m, pasos: int, gancho=None):
    o = m.observar()
    for t in range(pasos):
        a = ag.paso(o)
        o = m.paso(a, float(ag.spikes), float(ag.sinapsis))
        if gancho is not None:
            gancho(t, ag)


def estructura(H: np.ndarray) -> dict:
    """D(tau) relativa a la norma media al cuadrado, para tau = CADA 2^k."""
    n2 = float((H ** 2).sum(1).mean()) + 1e-12
    return {str(k * CADA): float(((H[k:] - H[:-k]) ** 2).sum(1).mean() / n2)
            for k in (1, 2, 4, 8, 16, 32) if k < len(H)}


def una(mundo: str, s: int) -> dict:
    T0, T1 = MUNDOS[mundo]
    ag, m = crear(mundo, s)
    prom = {n: [np.zeros_like(ag.red.W_a.w), np.zeros_like(ag.red.w_c.w)] for n in TAUS}
    hist = {"actor": [], "critico": []}
    dif = np.zeros(4)                 # potencia de los logits: total, parte rápida (tau 3k y 30k), pasos

    def gancho(t, ag):
        r = ag.red
        for n, tau in TAUS.items():
            a = max(1.0 / tau, 1.0 / (t + 1))
            prom[n][0] += a * (r.W_a.w - prom[n][0])
            prom[n][1] += a * (r.w_c.w - prom[n][1])
        if t >= T0 - VENTANA:
            z = r.W_a.w @ r.phi
            dif[0] += float(((z - z.mean()) ** 2).sum())
            for i, n in enumerate(TAUS):
                q = z - prom[n][0] @ r.phi
                dif[1 + i] += float(((q - q.mean()) ** 2).sum())
            dif[3] += 1
            if t % CADA == 0:
                hist["actor"].append(r.W_a.w.ravel().copy())
                hist["critico"].append(r.w_c.w.ravel().copy())

    correr(ag, m, T0, gancho)
    out = {"mundo": mundo, "semilla": s, "T0": T0, "T1": T1, "E_T0": float(m.E), "nivel": getattr(m, "nivel", None),
           "logits_rapidos": {"prom3k": dif[1] / dif[0], "prom30k": dif[2] / dif[0]},
           "estructura": {k: estructura(np.array(v)) for k, v in hist.items()}, "ramas": {}}
    for nombre in RAMAS:
        a2, m2 = copy.deepcopy(ag), copy.deepcopy(m)
        if mundo == "pong_nivel":
            m2.cfg = replace(m2.cfg, evolucion_desde=0)
        r = a2.red
        if nombre in TAUS:
            r.W_a.w[:], r.w_c.w[:] = prom[nombre][0], prom[nombre][1]
        if nombre == "lento":
            f = r.aprender
            r.aprender = lambda d, g, f=f: f(d, 0.1 * g)
        elif nombre != "vivo":
            r.aprender = lambda d, g: None
        l0, f0 = _marca(mundo, m2)
        E0 = m2.E
        correr(a2, m2, T1)
        l1, f1 = _marca(mundo, m2)
        out["ramas"][nombre] = {"logros": l1 - l0, "fallas": f1 - f0, "dE_por_paso": (m2.E - E0) / T1}
    return out


def tasa(mundo: str, r: dict) -> float:
    """Rendimiento de una rama: tasa de golpe; ladrillos por pelota; pasos por caída (tope 500)."""
    if mundo.startswith("pong"):
        return r["logros"] / max(r["logros"] + r["fallas"], 1)
    if mundo == "breakout":
        return r["logros"] / max(r["fallas"], 1)
    return min(500.0, r["logros"] / max(r["fallas"], 1))


def _rango(x: str) -> list[int]:
    a, _, b = x.partition("-")
    return list(range(int(a), int(b or a) + 1))


def todo(semillas, mundos=tuple(MUNDOS)):
    SALIDA.mkdir(parents=True, exist_ok=True)
    for s in semillas:
        for mundo in mundos:
            f = SALIDA / f"{mundo}_s{s}.json"
            if f.exists():
                continue
            t0 = time.process_time()
            r = una(mundo, s)
            r["cpu_s"] = time.process_time() - t0
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(r))
            os.replace(tmp, f)
            print(mundo, s, {k: (round(tasa(mundo, v), 3), int(v["fallas"])) for k, v in r["ramas"].items()},
                  {k: round(v, 3) for k, v in r["logits_rapidos"].items()}, "cpu %.0f" % r["cpu_s"], flush=True)


def _ic(x):
    from scipy import stats
    x = np.asarray(x, float)
    h = float(stats.t.ppf(0.975, len(x) - 1)) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float("nan")
    return [round(float(x.mean()), 4), round(float(x.mean() - h), 4), round(float(x.mean() + h), 4)]


def resumen() -> dict:
    out = {}
    for mundo in MUNDOS:
        R = [json.loads(f.read_text()) for f in sorted(SALIDA.glob(f"{mundo}_s*.json"))]
        if len(R) < 2:
            continue
        T = {k: [tasa(mundo, r["ramas"][k]) for r in R] for k in RAMAS}
        out[mundo] = {"n": len(R), "tasa": {k: round(float(np.mean(v)), 4) for k, v in T.items()},
                      "fallas": {k: int(sum(r["ramas"][k]["fallas"] for r in R)) for k in RAMAS},
                      "menos_vivo": {k: _ic(np.array(T[k]) - np.array(T["vivo"])) for k in RAMAS if k != "vivo"},
                      "logits_rapidos": {k: round(float(np.mean([r["logits_rapidos"][k] for r in R])), 4) for k in TAUS},
                      "estructura": {q: {t: round(float(np.mean([r["estructura"][q][t] for r in R])), 4)
                                         for t in R[0]["estructura"][q]} for q in ("actor", "critico")}}
    (SALIDA / "resumen.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    if sys.argv[1] == "correr":
        todo(_rango(sys.argv[2]), tuple(sys.argv[3].split(",")) if len(sys.argv) > 3 else tuple(MUNDOS))
    else:
        resumen()
