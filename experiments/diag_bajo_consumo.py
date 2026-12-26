"""Diagnóstico previo al modo de bajo consumo (descriptivo, semillas piloto, fuera de toda medición; no cambia la
red). Tres preguntas:

  1. ¿Cuánto del gasto es de las ocultas, y cuánto de unidades tónicas, que disparan casi constante y no
     informan? Por unidad, media y desvío de su tasa en los últimos 20 000 pasos antes de T0.
  2. ¿La red vive en deuda? Fracción de pasos con la necesidad de energía de g3 mayor que 0 y con E < 0.
  3. Si las ocultas gastaran menos, ¿sube la energía y se sostiene la conducta? Desde T0, la misma red sigue
     T1 pasos en copias, con el mismo mundo:

       vivo          el default
       umbral0.5/1   el umbral de cada oculta sube 0.5 o 1 en la entrada de su sigmoide; la red sigue aprendiendo
       tonicas       se callan las ocultas tónicas (media > 0.5 y desvío < 0.1) y su efecto medio pasa a los
                     sesgos de la capa siguiente y de las lecturas
       sin_aprender  la corteza no aprende, y no gasta en aprender

    python experiments/diag_bajo_consumo.py correr 100-105
    python experiments/diag_bajo_consumo.py resumen
"""
from __future__ import annotations

import copy
import json
import os
import pathlib
import sys
import time

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "experiments"))

import diag_consolidacion as DC  # noqa: E402

SALIDA = RAIZ / "results" / "bajo_consumo" / "diagnostico"
MUNDOS = {"pong": (100_000, 20_000), "breakout": (100_000, 20_000), "carro": (40_000, 10_000),
          "montana": (50_000, 20_000)}
RAMAS = ("vivo", "umbral0.5", "umbral1", "tonicas", "sin_aprender")
V = 20_000


def _forward_con_umbral(red, k: float):
    """red.forward con el umbral de las ocultas k más alto, en unidades de la entrada de la sigmoide."""
    def f(x):
        e = [np.asarray(x, red.W[1].dtype)]
        for l in range(1, red.L + 1):
            z = red.gain * (red.W[l] @ e[-1] + red.b[l]) - 2.0 - (k if l < red.L else 0.0)
            e.append((1.0 / (1.0 + np.exp(-z))).astype(red.W[l].dtype))
        return e
    return f


def _callar(red, brain, mu: list[np.ndarray], mascara: list[np.ndarray]):
    """Calla las ocultas de `mascara` y pasa su efecto medio a los sesgos que leen de ellas."""
    base = red.forward

    def f(x):
        e = [np.asarray(x, red.W[1].dtype)]
        for l in range(1, red.L + 1):
            z = red.gain * (red.W[l] @ e[-1] + red.b[l]) - 2.0
            y = (1.0 / (1.0 + np.exp(-z))).astype(red.W[l].dtype)
            if l < red.L:
                y = np.where(mascara[l - 1], 0.0, y).astype(y.dtype)
            e.append(y)
        return e
    del base
    for l in range(1, red.L):
        red.b[l + 1] += (red.W[l + 1] @ (mu[l - 1] * mascara[l - 1])).astype(red.b[l + 1].dtype)
    red.forward = f
    # las lecturas: la entrada constante del agente (la última de x) lleva el efecto medio en los logits
    n_in = brain.n_entrada
    h = np.concatenate([m * q for m, q in zip(mu, mascara)])
    c = 3.0 / np.sqrt(3.0)                      # valor aproximado de esa entrada, normalizada, en phi
    for M in (brain.W_a, brain.w_c):
        M.w[:, n_in - 1] += (M.w[:, n_in:] @ h) / c


def una(mundo: str, s: int) -> dict:
    T0, T1 = MUNDOS[mundo]
    ag, m = DC.crear(mundo, s)
    red = ag.red
    n = red.h.size
    s1, s2 = np.zeros(n), np.zeros(n)
    deuda = np.zeros(3)
    c0 = {}

    def gancho(t, ag):
        nonlocal s1, s2
        E = red._E_prev
        deuda[0] += max(red._hambre(E), red._hambre(E + red.tau * red.balance)) > 0
        deuda[1] += E < 0
        deuda[2] += 1
        if t == T0 - V:
            c0.update({k: v for k, v in red.cuenta.items() if isinstance(v, (int, float))})
        if t >= T0 - V:
            s1 += red.h
            s2 += red.h ** 2

    DC.correr(ag, m, T0, gancho)
    mu, sd = s1 / V, np.sqrt(np.maximum(s2 / V - (s1 / V) ** 2, 0))
    ton = (mu > 0.5) & (sd < 0.1)
    c = {k: (red.cuenta[k] - c0[k]) / V for k in ("spk_percibir", "spk_aprender", "spk_lateral", "eventos", "syn_red",
                                                  "syn_lectura", "syn_lateral")}
    out = {"mundo": mundo, "semilla": s, "T0": T0, "T1": T1, "E_T0": float(m.E),
           "fraccion_necesidad": deuda[0] / deuda[2], "fraccion_deuda": deuda[1] / deuda[2], "gasto": c,
           "ocultas_por_paso": float(red.k_spk * mu.sum()), "tonicas": int(ton.sum()),
           "tonicas_por_paso": float(red.k_spk * mu[ton].sum()), "media": mu.round(4).tolist(),
           "desvio": sd.round(4).tolist(), "ramas": {}}
    tam = red.red.sizes[1:-1]
    cortes = np.cumsum(tam)[:-1]
    for nombre in RAMAS:
        a2, m2 = copy.deepcopy(ag), copy.deepcopy(m)
        r = a2.red
        if nombre.startswith("umbral"):
            r.red.forward = _forward_con_umbral(r.red, float(nombre[6:]))
        elif nombre == "tonicas":
            _callar(r.red, r, np.split(mu, cortes), np.split(ton, cortes))
        elif nombre == "sin_aprender":
            r.capas = []
        l0, f0 = DC._marca(mundo, m2)
        E0, g0 = m2.E, m2.gasto
        DC.correr(a2, m2, T1)
        l1, f1 = DC._marca(mundo, m2)
        out["ramas"][nombre] = {"logros": l1 - l0, "fallas": f1 - f0, "dE_por_paso": (m2.E - E0) / T1,
                                "gasto_por_paso": (m2.gasto - g0) / T1}
    return out


def todo(semillas):
    SALIDA.mkdir(parents=True, exist_ok=True)
    for s in semillas:
        for mundo in MUNDOS:
            f = SALIDA / f"{mundo}_s{s}.json"
            if f.exists():
                continue
            t0 = time.process_time()
            r = una(mundo, s)
            r["cpu_s"] = time.process_time() - t0
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(r, default=float))
            os.replace(tmp, f)
            print(mundo, s, "deuda %.2f ocultas %.0f tónicas %d (%.0f)" % (r["fraccion_deuda"], r["ocultas_por_paso"],
                  r["tonicas"], r["tonicas_por_paso"]),
                  {k: (round(DC.tasa(mundo, v), 3), round(v["gasto_por_paso"] * 1e4, 1)) for k, v in r["ramas"].items()},
                  "cpu %.0f" % r["cpu_s"], flush=True)


def resumen() -> dict:
    out = {}
    for mundo in MUNDOS:
        R = [json.loads(f.read_text()) for f in sorted(SALIDA.glob(f"{mundo}_s*.json"))]
        if len(R) < 2:
            continue
        media = lambda f: round(float(np.mean([f(r) for r in R])), 4)
        out[mundo] = {"n": len(R), "fraccion_necesidad": media(lambda r: r["fraccion_necesidad"]),
                      "fraccion_deuda": media(lambda r: r["fraccion_deuda"]),
                      "gasto": {k: media(lambda r: r["gasto"][k]) for k in R[0]["gasto"]},
                      "ocultas_por_paso": media(lambda r: r["ocultas_por_paso"]),
                      "tonicas": media(lambda r: r["tonicas"]), "tonicas_por_paso": media(lambda r: r["tonicas_por_paso"]),
                      "ramas": {}}
        v = [DC.tasa(mundo, r["ramas"]["vivo"]) for r in R]
        for k in RAMAS:
            x = [DC.tasa(mundo, r["ramas"][k]) for r in R]
            out[mundo]["ramas"][k] = {
                "tasa": round(float(np.mean(x)), 4), "menos_vivo": DC._ic(np.array(x) - np.array(v)),
                "gasto_por_paso": media(lambda r: r["ramas"][k]["gasto_por_paso"] * 1e4),
                "dE_menos_vivo": DC._ic([(r["ramas"][k]["dE_por_paso"] - r["ramas"]["vivo"]["dE_por_paso"]) * 1e4 for r in R])}
    (SALIDA / "resumen.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior()         # medición cerrada: su «default» es el de entonces, sin sueño (README 6.26)
    todo(DC._rango(sys.argv[2])) if sys.argv[1] == "correr" else resumen()
