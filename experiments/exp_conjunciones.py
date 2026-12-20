"""Banco de conjunciones de orden 2 (etapa 4, diagnóstico de necesidad 2), fuera del mundo.

Datos fijos: los ciclos de orden 2 del mundo W2 de necesidad 2 (ConfigMundo.ciclo_orden2 = 12,
ciclo_max_orden1 = 0.34; dos fuentes reales y una de ruido), generados por mundo.tabla_ciclo con la
semilla del banco. Cada paso, las dos fuentes reales avanzan un símbolo, como en el mundo; la
atención se queda en una fuente y cambia con probabilidad 0.05 por paso. La entrada es la misma
corriente sensorial que recibió el cerebro de necesidad 2 (17 líneas: fuente, símbolo actual,
símbolo anterior, recuerdo vacío y contexto), es decir, con el símbolo anterior y el actual
presentes a la vez: es el «oráculo» de memoria. El objetivo es el próximo símbolo de la fuente
atendida. Hay 24 contextos (2 fuentes x 12 pares del ciclo).

Aprendices (mismo tamaño: ocultas 32 y 32, salida de 4 clases):
  S      red de dos compartimentos en spikes, núcleo Rust por defecto (T 20), aprende siempre
  Sr     la misma, reservorio (sólo aprende la salida)
  burst  la misma regla en tasas (rate.RateNet, valor esperado)
  fa     alineamiento de feedback en tasas (límite lineal de la regla)
  bp     retropropagación en tasas (control positivo)
  fixed  reservorio en tasas

Medida: acierto en línea (predicción antes de aprender) por ventanas de 2 400 presentaciones (100
por contexto), hasta 48 000 (2 000 por contexto); presentaciones hasta la primera ventana >= 0.9.

Uso: python experiments/exp_conjunciones.py calibrar | medir | veredicto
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

from bioelastic.dendritas.net import DendriticNet, Params  # noqa: E402
from bioelastic.dendritas.rate import RateNet  # noqa: E402
from bioelastic.mundo import Mundo, config  # noqa: E402

SALIDA = RAIZ / "results" / "mundo" / "banco_conjunciones"
CRITERIOS = SALIDA / "criterios.json"
MUNDO_W2 = dict(capacidad=0, fuentes=("real", "real", "ruido"), firmas=(0, 3, -1), ciclo_orden2=12,
                ciclo_max_orden1=0.34)
N_PRES = 48_000
VENTANA = 2_400
APRENDICES = ("S", "Sr", "burst", "fa", "bp", "fixed")
GRILLA = {"S": [2e-3, 6e-3, 2e-2], "Sr": [2e-3, 6e-3, 2e-2], "burst": [0.01, 0.03, 0.1, 0.3],
          "fa": [0.01, 0.03, 0.1, 0.3], "bp": [0.01, 0.03, 0.1, 0.3], "fixed": [0.01, 0.03, 0.1, 0.3]}


def flujo(semilla: int, n: int = N_PRES):
    """(x, objetivo) de la fuente atendida; x con la disposición sensorial del cerebro (17 líneas)."""
    m = Mundo(config(**MUNDO_W2), semilla=semilla)
    rng = np.random.default_rng(semilla + 31)
    T = [m.tabla[0, 0], m.tabla[1, 0]]
    prev = [int(rng.integers(4)), int(rng.integers(4))]
    cur = [int(rng.integers(4)), int(rng.integers(4))]
    for _ in range(30):                       # entrar al ciclo
        for k in (0, 1):
            prev[k], cur[k] = cur[k], int(T[k][prev[k], cur[k]])
    k = 0
    X = np.zeros((n, 17), np.float32)
    Y = np.zeros(n, np.int64)
    for t in range(n):
        if rng.random() < 0.05:
            k = 1 - k
        X[t, k] = 1.0
        X[t, 3 + cur[k]] = 1.0
        X[t, 7 + prev[k]] = 1.0
        X[t, 15] = 1.0                        # contexto 0
        Y[t] = int(T[k][prev[k], cur[k]])
        for j in (0, 1):
            prev[j], cur[j] = cur[j], int(T[j][prev[j], cur[j]])
    return X, Y


def correr(aprendiz: str, semilla: int, eta: float, n: int = N_PRES) -> dict:
    X, Y = flujo(semilla, n)
    ok = np.zeros(n, np.int8)
    t0 = time.process_time()
    spikes = 0.0
    if aprendiz in ("S", "Sr"):
        net = DendriticNet([17, 32, 32, 16], 4, Params(T=20, eta=eta, eta_out=eta), seed=20_000 + semilla,
                           reservoir=(aprendiz == "Sr"))
        for t in range(n):
            c = net.step(X[t], -1, learn=False)
            spikes += net.spikes()
            ok[t] = int(np.argmax(c + 1e-6 * np.arange(4)[::-1]) == Y[t]) if c.sum() > 0 else 0
            net.step(X[t], int(Y[t]), learn=True)
            spikes += net.spikes()
    else:
        net = RateNet([17, 32, 32, 4], mode=aprendiz, eta=eta, seed=20_000 + semilla)
        tgt = np.eye(4, dtype=np.float32)
        for t in range(n):
            e = net.step(X[t], tgt[Y[t]])
            ok[t] = int(np.argmax(e[-1]) == Y[t])
    ventanas = ok[: n - n % VENTANA].reshape(-1, VENTANA).mean(1)
    llega = np.flatnonzero(ventanas >= 0.9)
    return {"aprendiz": aprendiz, "semilla": semilla, "eta": eta, "ventanas": ventanas.round(4).tolist(),
            "acierto_final": float(ventanas[-2:].mean()),
            "presentaciones_hasta_0.9": int((llega[0] + 1) * VENTANA) if len(llega) else None,
            "spikes_por_presentacion": spikes / (2 * n) if spikes else None,
            "cpu_s": time.process_time() - t0}


def _archivo(nombre):
    return SALIDA / f"{nombre}.json"


def _hecho(nombre):
    f = _archivo(nombre)
    return json.loads(f.read_text()) if f.exists() else None


def _guardar(nombre, d):
    SALIDA.mkdir(parents=True, exist_ok=True)
    tmp = SALIDA / f"{nombre}.tmp"
    tmp.write_text(json.dumps(d, indent=1))
    os.replace(tmp, _archivo(nombre))


def calibrar(semillas=(100, 101)):
    """Por aprendiz, la tasa de la grilla con mayor acierto final medio en las semillas piloto."""
    elegidas = {}
    for a in APRENDICES:
        mejores = []
        for eta in GRILLA[a]:
            R = []
            for s in semillas:
                nom = f"cal_{a}_{eta:g}_s{s}"
                r = _hecho(nom)
                if r is None:
                    r = correr(a, s, eta)
                    _guardar(nom, r)
                    print(nom, "final %.3f" % r["acierto_final"], "llega", r["presentaciones_hasta_0.9"],
                          "cpu %.0f" % r["cpu_s"], flush=True)
                R.append(r["acierto_final"])
            mejores.append((float(np.mean(R)), eta))
        elegidas[a] = max(mejores)[1]
    _guardar("calibracion", {"semillas": list(semillas), "elegidas": elegidas})
    return elegidas


def medir():
    crit = json.loads(CRITERIOS.read_text())
    etas = crit["etas"]
    for s in crit["semillas_medicion"]:
        for a in APRENDICES:
            nom = f"med_{a}_s{s}"
            if _hecho(nom) is None:
                r = correr(a, s, etas[a])
                _guardar(nom, r)
                print(nom, "final %.3f" % r["acierto_final"], "llega", r["presentaciones_hasta_0.9"], flush=True)


def veredicto():
    from scipy import stats
    crit = json.loads(CRITERIOS.read_text())
    S = crit["semillas_medicion"]
    R = {a: [_hecho(f"med_{a}_s{s}") for s in S] for a in APRENDICES}
    out = {"por_aprendiz": {}, "contra_reservorio": {}}
    for a, L in R.items():
        f = np.array([r["acierto_final"] for r in L])
        llega = [r["presentaciones_hasta_0.9"] for r in L]
        out["por_aprendiz"][a] = {"acierto_final_media": float(f.mean()), "min": float(f.min()), "max": float(f.max()),
                                  "llegan_a_0.9_antes_de_48000": int(sum(x is not None for x in llega)),
                                  "presentaciones_hasta_0.9": llega}
    for a, base in (("S", "Sr"), ("burst", "fixed"), ("fa", "fixed"), ("bp", "fixed")):
        d = np.array([x["acierto_final"] - y["acierto_final"] for x, y in zip(R[a], R[base])])
        h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
        out["contra_reservorio"][f"{a}-{base}"] = {"media": float(d.mean()), "ic95": [float(d.mean() - h), float(d.mean() + h)]}
    pasa = lambda a: out["por_aprendiz"][a]["llegan_a_0.9_antes_de_48000"] >= crit["minimo_semillas"]
    out["oraculo_S_cumple"] = pasa("S")
    out["cumplen"] = {a: pasa(a) for a in APRENDICES}
    _guardar("veredicto", out)
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "calibrar":
        print(calibrar())
    elif cmd == "medir":
        medir()
    elif cmd == "veredicto":
        veredicto()
    else:
        raise SystemExit(__doc__)
