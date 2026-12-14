"""Etapa 3: búsqueda evolutiva de reglas locales en el sustituto de tasas con ráfagas muestreadas
(criterios en results/dendritas/criterios_etapa3_evolucion.json).

  python experiments/exp_evolucion.py validez          # el sustituto reproduce la brecha
  python experiments/exp_evolucion.py buscar           # estrategia evolutiva (2 procesos)
  python experiments/exp_evolucion.py reevaluar        # las 5 mejores, semillas 300-302
  python experiments/exp_evolucion.py resumen
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
from exp_dendritas import cached, ridge_dense  # noqa: E402

OUT = ROOT / "results" / "dendritas"
SPECS = [(7, 3, 16), (3, 2, 32), (3, 1, 128)]          # 28 x 28: 1 024, 288 y 128 neuronas
TAREAS = ("fashion", "mnist")                           # CIFAR gris local queda reservada
N_IMG, PASADAS, N_SONDA = 5000, 5, 2000
LIM = dict(th_b=(-2, 2), th_u=(-2, 2), th_h=(-2, 2), th_thr=(0, 1), lam=(-0.2, 0.2), pb=(0.05, 0.95),
           alpha=(0.1, 4), log10_eta=(-3.5, -1))
LAMBDA, MU, GENERACIONES, SEMILLA_BUSQUEDA = 10, 4, 25, 200


def datos(tarea):
    from bioelastic.datasets import load_fashion, load_mnist
    X, y, _, _ = load_fashion() if tarea == "fashion" else load_mnist()
    X = X.astype(np.float32) / 255.0
    n = len(X) - 5000
    return X[:n], y[:n], X[n:], y[n:]


def sonda(net, X, y, Xv, yv, capa=-1):
    tr = np.arange(N_SONDA)
    Z = np.array([net.forward(X[i])[capa] for i in tr]); Zv = np.array([net.forward(x)[capa] for x in Xv[:N_SONDA]])
    return ridge_dense(Z, y[tr], Zv, yv[:N_SONDA]), float(np.mean((Zv > 0.95) | (Zv < 0.05)))


def evaluar(modelo, genoma, tarea, prof, semilla):
    """modelo: genoma (sustituto) | fa (tasas, sin muestreo) | res (al azar). Sonda de la capa de arriba."""
    from bioelastic.dendritas.evolucion import SurrogateNet
    from bioelastic.dendritas.local import LocalNet
    X, y, Xv, yv = datos(tarea)
    specs = SPECS[:prof]
    if modelo == "genoma":
        net = SurrogateNet((28, 28), specs, genoma=genoma, seed=semilla)
    else:
        net = LocalNet((28, 28), specs, mode="fa" if modelo == "fa" else "fixed", seed=semilla)
    eye = np.eye(10, dtype=np.float32)
    rng = np.random.default_rng(semilla)
    t0 = time.time()
    if modelo != "res":
        for _ in range(PASADAS):
            for i in rng.permutation(N_IMG):
                net.step_sup(X[i], eye[y[i]])
    p, sat = sonda(net, X, y, Xv, yv)
    return dict(probe=p, saturacion=sat, segundos=round(time.time() - t0, 1))


def clave(g):
    return hashlib.sha1(json.dumps({k: round(float(g[k]), 6) for k in sorted(g)}).encode()).hexdigest()[:12]


def aptitud(g, semilla):
    """Media sobre las tareas de (3 capas - 1 capa) + 0.5 (3 capas - reservorio de 3 capas), en
    puntos de sonda; -10 si alguna capa satura en más del 90 %."""
    f, det = [], {}
    for t in TAREAS:
        r = {d: cached(f"evo_{t}_{clave(g)}_d{d}_s{semilla}", lambda: evaluar("genoma", g, t, d, semilla)) for d in (1, 3)}
        res = cached(f"evo_{t}_res_d3_s{semilla}", lambda: evaluar("res", None, t, 3, semilla))
        p1, p3, pr = r[1]["probe"] * 100, r[3]["probe"] * 100, res["probe"] * 100
        pen = -10.0 if max(r[1]["saturacion"], r[3]["saturacion"]) > 0.9 else 0.0
        f.append((p3 - p1) + 0.5 * (p3 - pr) + pen)
        det[t] = dict(d1=p1, d3=p3, res3=pr)
    return float(np.mean(f)), det


def _eval_par(args):
    g, s = args
    return aptitud(g, s)


def buscar():
    """(mu, lambda) con élite: media inicial = default; desvío 0.25 del rango por gen, x0.93 por
    generación. Las aptitudes se guardan en la caché y la búsqueda se reanuda desde ella."""
    from multiprocessing import Pool
    from bioelastic.dendritas.evolucion import DEFAULT, GENOMA
    rng = np.random.default_rng(12345)
    lo = np.array([LIM[k][0] for k in GENOMA]); hi = np.array([LIM[k][1] for k in GENOMA])
    media = np.array([DEFAULT[k] for k in GENOMA]); sig = 0.25 * (hi - lo)
    hist, elite = [], []
    with Pool(2) as pool:
        for gen in range(GENERACIONES):
            pob = [media.copy()] if gen == 0 else [e[1] for e in elite[:1]]
            while len(pob) < LAMBDA:
                pob.append(np.clip(media + sig * rng.standard_normal(len(GENOMA)), lo, hi))
            gs = [dict(zip(GENOMA, map(float, v))) for v in pob]
            res = pool.map(_eval_par, [(g, SEMILLA_BUSQUEDA) for g in gs])
            evals = sorted([(r[0], v, g, r[1]) for r, v, g in zip(res, pob, gs)], key=lambda e: -e[0])
            elite = sorted(elite + [(e[0], e[1]) for e in evals], key=lambda e: -e[0])[:MU]
            w = np.log(MU + 0.5) - np.log(np.arange(1, MU + 1)); w /= w.sum()
            media = np.sum([wi * e[1] for wi, e in zip(w, elite)], 0); sig *= 0.93
            hist.append(dict(gen=gen, mejor=evals[0][0], genoma=evals[0][2], detalle=evals[0][3],
                             media_aptitud=float(np.mean([e[0] for e in evals]))))
            (OUT / "evo_historia.json").write_text(json.dumps(hist, indent=1, ensure_ascii=False))
    return hist


def validez():
    """El sustituto con la regla default reproduce que la profundidad no paga, y fa en el mismo
    flujo sí paga: semillas 100 y 101."""
    from bioelastic.dendritas.evolucion import DEFAULT
    out = {}
    for s in (100, 101):
        for t in TAREAS:
            r = {f"{m}_d{d}": cached(f"evo_{t}_{m if m != 'genoma' else clave(DEFAULT)}_d{d}_s{s}",
                                     lambda: evaluar(m, DEFAULT if m == "genoma" else None, t, d, s))["probe"] * 100
                 for m in ("genoma", "fa") for d in (1, 3)}
            r["res_d3"] = cached(f"evo_{t}_res_d3_s{s}", lambda: evaluar("res", None, t, 3, s))["probe"] * 100
            out[f"{t}_s{s}"] = r
    bd = np.mean([v["genoma_d3"] - v["genoma_d1"] for v in out.values()])
    bf = np.mean([v["fa_d3"] - v["fa_d1"] for v in out.values()])
    out["brecha_default"], out["brecha_fa"] = float(bd), float(bf)
    out["valido"] = bool(bf - bd >= 1.0)
    (OUT / "resumen_evo_validez.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def reevaluar():
    from bioelastic.dendritas.evolucion import DEFAULT
    hist = json.loads((OUT / "evo_historia.json").read_text())
    vistos, top = set(), []
    for h in sorted(hist, key=lambda h: -h["mejor"]):
        k = clave(h["genoma"])
        if k not in vistos:
            vistos.add(k); top.append(h["genoma"])
        if len(top) == 5:
            break
    out = []
    for g in [DEFAULT] + top:
        f = [aptitud(g, s) for s in (300, 301, 302)]
        out.append(dict(genoma=g, aptitud=[x[0] for x in f], detalle=[x[1] for x in f]))
    (OUT / "resumen_evo_reevaluacion.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


if __name__ == "__main__":
    {"validez": validez, "buscar": buscar, "reevaluar": reevaluar}[sys.argv[1]]()
