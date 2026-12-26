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

Causa del resultado de la calibración (descriptivo, mismas semillas): desde el paso 100 000 de Pong con
dificultad fija, tres copias siguen 20 000 pasos con el nivel fijo y 50 000 con el mundo que evoluciona: la
viva; «dos_vias», con la cadena encendida recién ahí, la variable lenta en el promedio de 30 000 pasos y 30 veces
más ancha que la rápida (tau 1 000); y «tasa31», la plasticidad del actor y del crítico dividida por 31, la que
esa cadena deja a la larga.

    python experiments/diag_consolidacion.py causa 100-109
    python experiments/diag_consolidacion.py resumen_causa

¿Se distingue en la sinapsis lo que se repite de lo que es ruido? A lo largo de vidas del default, el cociente
R = |media de los cambios|^2 / media de |cambio|^2 del actor y del crítico (medias móviles, tau 2 000), contra el
mismo cociente con el signo sorteado por tramos de 25 pasos, que conserva la correlación corta de la traza.

    python experiments/diag_consolidacion.py consistencia 100-105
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


def causa(semillas):
    from bioelastic.dendritas.consolidacion import Cadena
    d = SALIDA / "causa"
    d.mkdir(parents=True, exist_ok=True)
    for s in semillas:
        f = d / f"s{s}.json"
        if f.exists():
            continue
        ag, m = crear("pong", s)
        red = ag.red
        prom = [np.zeros_like(red.W_a.w), np.zeros_like(red.w_c.w)]

        def gancho(t, ag):
            a = max(1.0 / 30_000, 1.0 / (t + 1))
            prom[0] += a * (red.W_a.w - prom[0])
            prom[1] += a * (red.w_c.w - prom[1])

        correr(ag, m, 100_000, gancho)
        l0, f0 = _marca("pong", m)
        out = {"semilla": s, "tasa_T0": l0 / max(l0 + f0, 1), "ramas": {}}
        for nombre in ("vivo", "dos_vias", "tasa31"):
            for tramo, T1 in (("fijo", 20_000), ("evoluciona", 50_000)):
                a2, m2 = copy.deepcopy(ag), copy.deepcopy(m)
                r = a2.red
                if tramo == "evoluciona":
                    m2.cfg = replace(m2.cfg, evolucion_desde=100_000)
                if nombre == "dos_vias":
                    r.cuenta.update(syn_consolidar=0.0, recorrido_accion=0.0)
                    r._ancla = [r.W_a.w.copy(), r.w_c.w.copy()]
                    r.cadenas = []
                    for w, u in ((r.W_a.w, prom[0]), (r.w_c.w, prom[1])):
                        c = Cadena(w, variables=2, tau=1000.0, razon=30.0)
                        c.u[0][:] = u
                        c.t = int(c.habilita[0])
                        r.cadenas.append((w, c))
                elif nombre == "tasa31":
                    g = r.aprender
                    r.aprender = lambda dl, gan, g=g: g(dl, gan / 31.0)
                l0, f0 = _marca("pong", m2)
                correr(a2, m2, T1)
                l1, f1 = _marca("pong", m2)
                out["ramas"][f"{nombre}_{tramo}"] = {"logros": l1 - l0, "fallas": f1 - f0, "nivel": m2.nivel}
        f.write_text(json.dumps(out))
        print(s, {k: (int(v["fallas"]), v["nivel"]) for k, v in out["ramas"].items()}, flush=True)


def resumen_causa() -> dict:
    R = [json.loads(f.read_text()) for f in sorted((SALIDA / "causa").glob("s*.json"))]
    out = {"n": len(R)}
    x = {k: np.array([[r["ramas"][k]["fallas"], r["ramas"][k]["nivel"]] for r in R], float) for k in R[0]["ramas"]}
    for k, v in x.items():
        out[k] = {"errores": int(v[:, 0].sum()), "nivel": round(float(v[:, 1].mean()), 2)}
        b = x["vivo_" + k.split("_")[-1]]
        if not k.startswith("vivo"):
            out[k]["menos_vivo"] = _ic(v[:, 0] - b[:, 0]) if k.endswith("fijo") else _ic(v[:, 1] - b[:, 1])
    (SALIDA / "causa" / "resumen.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


def consistencia(semillas, tau: float = 2000.0, tramo: int = 25):
    d = SALIDA / "consistencia"
    d.mkdir(parents=True, exist_ok=True)
    for s in semillas:
        for mundo, T in (("pong_nivel", 150_000), ("breakout", 100_000), ("carro", 50_000)):
            f = d / f"{mundo}_s{s}.json"
            if f.exists():
                continue
            ag, m = crear(mundo, s)
            red = ag.red
            rng = np.random.default_rng(s + 77)
            est = {k: {"m": np.zeros_like(M.w), "z": np.zeros_like(M.w), "v": np.zeros_like(M.w), "w": M.w.copy()}
                   for k, M in (("actor", red.W_a), ("critico", red.w_c))}
            signo = [1.0]
            serie = []

            def gancho(t, ag):
                if t % tramo == 0:
                    signo[0] = 1.0 if rng.random() < 0.5 else -1.0
                for k, M in (("actor", red.W_a), ("critico", red.w_c)):
                    e = est[k]
                    g = M.w - e["w"]
                    e["w"][:] = M.w
                    e["m"] += (g - e["m"]) / tau
                    e["z"] += (signo[0] * g - e["z"]) / tau
                    e["v"] += (g * g - e["v"]) / tau
                if (t + 1) % 2500 == 0:
                    l, q = _marca(mundo, m)
                    fila = [t + 1, l, q, getattr(m, "nivel", 0)]
                    for k in ("actor", "critico"):
                        e = est[k]
                        n = float(e["v"].sum()) + 1e-30
                        fila += [float((e["m"] ** 2).sum()) / n, float((e["z"] ** 2).sum()) / n]
                    serie.append(fila)

            correr(ag, m, T, gancho)
            f.write_text(json.dumps({"mundo": mundo, "semilla": s, "serie": serie,
                                     "columnas": ["t", "logros", "fallas", "nivel", "R_actor", "R0_actor", "R_critico", "R0_critico"]}))
            print("consistencia", mundo, s, [[x[0], *(round(v, 4) for v in x[4:])] for x in serie[1::max(1, len(serie) // 5)]], flush=True)


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior()         # medición cerrada: su «default» es el de entonces, sin sueño (README 6.26)
    if sys.argv[1] == "causa":
        causa(_rango(sys.argv[2]))
    elif sys.argv[1] == "resumen_causa":
        resumen_causa()
    elif sys.argv[1] == "consistencia":
        consistencia(_rango(sys.argv[2]))
    elif sys.argv[1] == "correr":
        todo(_rango(sys.argv[2]), tuple(sys.argv[3].split(",")) if len(sys.argv) > 3 else tuple(MUNDOS))
    else:
        resumen()
