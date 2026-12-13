"""Prototipo de piramidales de dos compartimentos (paquete bioelastic.dendritas).

Protocolo común (el de diag_depth.py): Fashion-MNIST, una sola pasada online sobre las
primeras 55 000 de entrenamiento en el orden de la semilla; se mide sobre la validación
(últimas 5 000 de entrenamiento). El test no se toca. Sonda lineal: ridge sobre 5 000 códigos
de imágenes ya vistas (congelado), medida en la validación.

  fase1   la red actual (FeatureArea V1, V2, V3) por profundidad
  fase3   red dendrítica por profundidad, reservorio, backprop, XOR / paridad
  fase4   señal autosupervisada en lugar de etiquetas

Resultados en caché reanudable: results/dendritas/<fase>_<config>_s<semilla>.json

  python experiments/exp_dendritas.py fase1 --seeds 0,1,2,3,4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
OUT = ROOT / "results" / "dendritas"

N_TRAIN, N_PROBE = 55_000, 5_000
SIN_MESETA = dict(graded=0, gnorm=0, direct=0)   # default histórico de Params (antes de la etapa 2; direct, antes de H-a): los protocolos
                                       # registrados se miden con él salvo que el kw diga otra cosa


def cached(name: str, fn):
    """Ejecuta fn() salvo que results/dendritas/<name>.json ya exista (reanudable)."""
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{name}.json"
    if p.exists():
        return json.loads(p.read_text())
    t0 = time.time()
    res = fn()
    res["seconds"] = round(time.time() - t0, 1)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1))
    tmp.replace(p)
    print(name, json.dumps(res), flush=True)
    return res


def fashion_split(seed: int):
    from bioelastic.datasets import load_fashion
    Xtr, ytr, _, _ = load_fashion()
    order = np.random.default_rng(seed).permutation(N_TRAIN)
    return Xtr[order], ytr[order], Xtr[N_TRAIN:], ytr[N_TRAIN:]


def ridge_dense(Ztr, ytr, Zva, yva, C=10, lams=(1e-2, 1e-1, 1.0, 10.0, 100.0)):
    """Sonda lineal: mínimos cuadrados regularizados con sesgo; el mejor lambda en validación
    (cota optimista e igual para todos los modelos)."""
    Ztr = np.asarray(Ztr, np.float64); Zva = np.asarray(Zva, np.float64)
    mu, sd = Ztr.mean(0), Ztr.std(0) + 1e-6
    A = np.hstack([(Ztr - mu) / sd, np.ones((len(Ztr), 1))])
    B = np.hstack([(Zva - mu) / sd, np.ones((len(Zva), 1))])
    Y = np.eye(C)[ytr]
    best = 0.0
    if A.shape[1] <= A.shape[0]:
        G = A.T @ A; R = A.T @ Y
        for lam in lams:
            W = np.linalg.solve(G + lam * len(A) / 100 * np.eye(len(G)), R)
            best = max(best, float(np.mean((B @ W).argmax(1) == yva)))
    else:
        K = A @ A.T; Kb = B @ A.T
        for lam in lams:
            al = np.linalg.solve(K + lam * len(A) / 100 * np.eye(len(K)), Y)
            best = max(best, float(np.mean((Kb @ al).argmax(1) == yva)))
    return best


# --------------------------------------------------------------------------------------------
# Fase 1: la red actual (áreas FeatureArea de diag_depth.py), sonda por profundidad
# --------------------------------------------------------------------------------------------

def fase1_seed(seed: int):
    from scipy import sparse
    from diag_depth import V1, V2, encoder, online_readout, ridge, unit_sparse
    from bioelastic import FeatureArea
    E = encoder()
    Xtr, ytr, Xva, yva = fashion_split(seed)
    specs = [V1, V2, V2]                       # V3 = mismas constantes que V2, sobre V2
    areas, shape = [], (28, 28, 1)
    for s in specs:
        a = FeatureArea(shape, **s); areas.append(a); shape = a.out_shape
    t0 = time.time()
    for x in Xtr:                              # una sola pasada online, de abajo hacia arriba
        X = E(x)
        for a in areas:
            X = a.encode(X); a.learn()
    t_train = time.time() - t0
    for a in areas:
        a.plastic = False

    def codes(Xs):
        out = [[] for _ in areas]
        for x in Xs:
            X = E(x)
            for i, a in enumerate(areas):
                X = a.encode(X); out[i].append(sparse.csr_matrix(X.reshape(1, -1)))
        return [unit_sparse(sparse.vstack(o).tocsr()) for o in out]

    tr = codes(Xtr[N_TRAIN - N_PROBE:])        # imágenes ya vistas, red congelada
    va = codes(Xva)
    ytp = ytr[N_TRAIN - N_PROBE:]
    res = dict(seed=seed, n_train=N_TRAIN, train_seconds=round(t_train, 1), levels={})
    for i, name in enumerate(("V1", "V2", "V3")):
        res["levels"][name] = dict(
            dims=int(tr[i].shape[1]),
            density=float(va[i].nnz / np.prod(va[i].shape)),
            alive=int(areas[i].alive.sum()),
            ridge=ridge(tr[i], ytp, va[i], yva),
            online=online_readout(tr[i], ytp, va[i], yva))
    return res


def fase1(seeds):
    rows = [cached(f"fase1_s{s}", lambda s=s: fase1_seed(s)) for s in seeds]
    for lv in ("V1", "V2", "V3"):
        r = np.array([x["levels"][lv]["ridge"] for x in rows])
        o = np.array([x["levels"][lv]["online"] for x in rows])
        print(f"{lv}: ridge {100 * r.mean():.2f} ± {100 * r.std():.2f}  "
              f"online {100 * o.mean():.2f} ± {100 * o.std():.2f}  ({len(rows)} semillas)")


# --------------------------------------------------------------------------------------------
# Fase 3: red dendrítica por profundidad y comparaciones al mismo tamaño
# --------------------------------------------------------------------------------------------

H_FASHION = 300          # neuronas por capa oculta
OUT_PER_CLASS = 10       # neuronas de salida por clase (spikes)


def _kw(spec: str):
    """'eta=1e-3,T=100' -> dict (para barridos)."""
    out = {}
    for a in filter(None, spec.split(",")):
        k, v = a.split("=")
        out[k] = int(v) if k in ("T", "pop", "stp", "graded", "gnorm") else (v if k in ("gate", "fb") else float(v))
    return out


def tag_of(model, depth, kw, H):
    extra = "_".join(f"{k}{v}" for k, v in sorted(kw.items()))
    return f"f3_{model}_d{depth}_H{H}" + (f"_{extra}" if extra else "")


def build(model, depth, H, seed, kw, n_in=784, classes=10):
    """depth = capas ocultas. Modelos:
       spk      red de spikes dendrítica          spk_res   la misma, ocultas fijas al azar
       spk_wide reservorio de spikes de 1 capa con depth*H neuronas
       rate     versión de tasas (regla de ráfagas) rate_res  tasas, ocultas fijas
       bp       la misma arquitectura de tasas con retropropagación (techo)"""
    from bioelastic.dendritas import DendriticNet, Params
    from bioelastic.dendritas.rate import RateNet
    if model.startswith("spk"):
        p = Params(**dict(SIN_MESETA, **kw))
        hid = [H * depth] if model == "spk_wide" else [H] * depth
        return DendriticNet([n_in] + hid + [classes * OUT_PER_CLASS], classes, p, seed=seed,
                            reservoir=model != "spk")
    mode = {"rate": "burst", "rate_res": "fixed", "bp": "bp", "rate_kp": "burst", "fa": "fa"}[model]
    if model == "rate_kp":
        kw = dict(dict(fb="kp", decay=1e-3), **kw)
    return RateNet([n_in] + [H] * depth + [classes], mode=mode, seed=seed, **kw)


def fashion_run(model, depth, seed, kw, H=H_FASHION, n_train=N_TRAIN):
    from bioelastic.datasets import load_fashion
    Xall, yall, _, _ = load_fashion()
    Xall = Xall.reshape(len(Xall), -1).astype(np.float32) / 255.0
    order = np.random.default_rng(seed).permutation(N_TRAIN)[:n_train]
    va = np.arange(N_TRAIN, N_TRAIN + 5000)
    net = build(model, depth, H, seed, kw)
    spk = model.startswith("spk")
    W0 = [None if w is None else w.copy() for w in net.W]
    t0 = time.time()
    align = []
    for n, i in enumerate(order):                      # una sola pasada, ejemplo por ejemplo
        if spk:
            net.step(Xall[i], int(yall[i]))
        else:
            tgt = np.eye(10, dtype=np.float32)[yall[i]]
            if depth > 0 and n % 200 == 0 and model != "bp":   # diagnóstico, no aprende
                align.append(net.alignment(Xall[i], tgt))
            net.step(Xall[i], tgt)
    t_train = time.time() - t0

    def codes(idx):
        Z = [[] for _ in range(depth if model != "spk_wide" else 1)]
        pred, spikes = [], []
        for i in idx:
            if spk:
                out = net.step(Xall[i], -1, learn=False)
                pred.append(int(np.argmax(out + 1e-3 * np.random.default_rng(int(i)).random(10))))
                spikes.append(net.spikes())
                cs = [net.unit_counts(l)[0] for l in range(1, net.L)]
            else:
                e = net.forward(Xall[i]); pred.append(int(np.argmax(e[-1]))); cs = e[1:-1]
            for z, c in zip(Z, cs):
                z.append(c)
        return [np.array(z) for z in Z], np.array(pred), np.array(spikes)

    Ztr, _, _ = codes(order[-N_PROBE:])
    Zva, pva, sva = codes(va)
    yva, ytr = yall[va], yall[order[-N_PROBE:]]
    res = dict(model=model, depth=depth, seed=seed, H=H, kw=kw, n_train=int(n_train),
               train_seconds=round(t_train, 1), val_acc=float(np.mean(pva == yva)),
               probe=[ridge_dense(a, ytr, b, yva) for a, b in zip(Ztr, Zva)],
               dW_rel=[float(np.linalg.norm(w - w0) / np.linalg.norm(w0))
                       for w, w0 in zip(net.W[1:], W0[1:])])
    def _pr(Z):
        Z = np.asarray(Z, float); Z = Z - Z.mean(0); ev = np.clip(np.linalg.eigvalsh(np.cov(Z.T)), 0, None)
        return float(ev.sum() ** 2 / (np.sum(ev ** 2) + 1e-12))
    res["dim"] = [_pr(z) for z in Zva]
    if spk and model == "spk":
        idx = order[:300]
        res["credit_corr"] = credit_signal(net, Xall[idx], yall[idx])
    if align:
        A = np.array(align); h = len(A) // 2
        res["align_bp_first_half"] = A[:h].mean(0).round(4).tolist()
        res["align_bp_second_half"] = A[h:].mean(0).round(4).tolist()
    if spk:
        res["spikes_per_inference"] = float(sva.mean())
        res["rate_per_layer"] = [float(z.mean()) for z in Zva]
        res["silent_frac"] = [float(np.mean(z.sum(0) == 0)) for z in Zva]
        res["near_max_frac"] = [float(np.mean(np.asarray(z).mean(0) > 0.5 * net.p.T / max(net.p.refr_ms, 1))) for z in Zva]
    return res


def credit_signal(net, xs, ys):
    """Correlación, por capa oculta, entre la desviación de ráfagas medida (B - pb E, por
    presentación) y la señal de crédito ideal que manda la regla en valor esperado:
      ideal_L = E_L (objetivo - tasa)       ideal_l = E_l h_l (Y_l ideal_{l+1})
    Mide cuánto del error de arriba llega, por los apicales, a cada capa (diagnóstico)."""
    p = net.p; L = net.L
    D = [[] for _ in range(L + 1)]; I = [[] for _ in range(L + 1)]
    per = net.units[-1] // net.classes
    for x, y in zip(xs, ys):
        net.step(x, int(y), learn=False)
        E = [None]; B = [None]
        for l in range(1, L + 1):
            e, b = net.unit_counts(l); m = net.m[l]
            E.append(e / m); B.append(b / m)        # por neurona del ensamble
        tgt = np.where(np.arange(net.units[-1]) // per == y, p.r_hi, p.r_lo) * p.T
        ideal = ideal_L = E[L] * (tgt - E[L])
        D[L].append(B[L] - p.pb * E[L]); I[L].append(ideal)
        for l in range(L - 1, 0, -1):
            h = np.clip(1 - E[l] / p.T / p.e_max, 0, 1) if p.e_max > 0 else 1.0
            ideal = E[l] * h * (net.Y[l].T @ (ideal_L if getattr(p, "direct", 0) else ideal))
            D[l].append(B[l] - p.pb * E[l]); I[l].append(ideal)
    out = []
    for l in range(1, L + 1):
        a, b = np.ravel(D[l]), np.ravel(I[l])
        out.append(float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else 0.0)
    return out


def fase3_fashion(models, depths, seeds, kw, H, n_train):
    for m in models:
        for d in depths:
            for s in seeds:
                name = tag_of(m, d, kw, H) + (f"_n{n_train}" if n_train != N_TRAIN else "") + f"_s{s}"
                cached(name, lambda: fashion_run(m, d, s, kw, H, n_train))


def parity_run(model, nb, depth, H, seed, n_it, kw):
    """Paridad de nb bits (nb = 2: XOR). Cada bit entra por dos líneas (1 y 0), así el
    silencio no es ambiguo. Flujo online de ejemplos al azar; enseñanza sólo en la salida."""
    from bioelastic.dendritas import DendriticNet, Params
    rng = np.random.default_rng(seed)
    bits = np.array([[(i >> k) & 1 for k in range(nb)] for i in range(2 ** nb)], np.float32)
    X = np.hstack([bits, 1 - bits]); y = bits.sum(1).astype(int) % 2
    curve = []
    if model.startswith("spk"):
        kw = dict(dict(rate_in=0.3, T=100), **kw)
        p = Params(**dict(SIN_MESETA, **kw))
        hid = [H * depth] if model == "spk_wide" else [H] * depth
        net = DendriticNet([2 * nb] + hid + [2 * OUT_PER_CLASS], 2, p, seed=seed,
                           reservoir=model != "spk")
        def acc():
            out = np.array([[net.step(x, -1, learn=False) for _ in range(10)] for x in X]).mean(1)
            return float(np.mean(out.argmax(1) == y))
        learn = lambda i: net.step(X[i], int(y[i]))
    else:
        net = build(model, depth, H, seed, kw, n_in=2 * nb, classes=2)
        acc = lambda: float(np.mean([net.predict(x) == t for x, t in zip(X, y)]))
        learn = lambda i: net.step(X[i], np.eye(2, dtype=np.float32)[y[i]])
    for it in range(n_it):
        i = rng.integers(len(X)); learn(i)
        if (it + 1) % (n_it // 5) == 0:
            curve.append(acc())
    return dict(model=model, nb=nb, depth=depth, H=H, seed=seed, n_it=n_it, kw=kw,
                acc=curve[-1], curve=curve)


def fase3_parity(models, nbs, depths, seeds, H, n_it, kw):
    for nb in nbs:
        for m in models:
            for d in depths:
                for s in seeds:
                    extra = "_".join(f"{k}{v}" for k, v in sorted(kw.items()))
                    name = f"f3par_{m}_nb{nb}_d{d}_H{H}_it{n_it}" + (f"_{extra}" if extra else "") + f"_s{s}"
                    cached(name, lambda: parity_run(m, nb, d, H, s, n_it, kw))


# --------------------------------------------------------------------------------------------
# Fase 3b: tareas donde la profundidad tiene que ganar (verificado antes con bp)
# --------------------------------------------------------------------------------------------

_PROTO = np.random.default_rng(99).random((8, 2, 10)).round().astype(np.float32)


def task_sample(task, rng):
    """par<N>: paridad de N bits, cada bit por dos líneas (1 y 0).
    jer<N>: árbol de XOR (XOR de XOR...) sobre N bits latentes; cada bit llega como un patrón
    binario de 10 líneas (uno por valor) con ruido gaussiano 0.3, recortado a [0, 1]. La primera
    capa tiene que extraer los bits, la segunda los XOR de pares, y así."""
    if task.startswith("par"):
        b = rng.integers(0, 2, int(task[3:])).astype(np.float32)
        return np.concatenate([b, 1 - b]), int(b.sum()) % 2
    nl = int(task[3:]) if len(task) > 3 else 8
    b = rng.integers(0, 2, nl)
    x = np.clip(_PROTO[np.arange(nl), b].ravel() + rng.normal(0, 0.3, 10 * nl), 0, 1)
    return x.astype(np.float32), int(b.sum()) % 2


def task_run(task, model, depth, H, seed, n_it, kw, n_eval=1000):
    from bioelastic.dendritas import DendriticNet, Params
    rng = np.random.default_rng(seed)
    n_in = len(task_sample(task, np.random.default_rng(0))[0])
    if model.startswith("spk"):
        kw = dict(dict(rate_in=0.3), **kw)
        p = Params(**dict(SIN_MESETA, **kw))
        hid = [H * depth] if model == "spk_wide" else [H] * depth
        net = DendriticNet([n_in] + hid + [2 * OUT_PER_CLASS], 2, p, seed=seed,
                           reservoir=model != "spk")
        learn = lambda x, t: net.step(x, t)
        pred = lambda x: int(np.argmax(net.step(x, -1, learn=False) + 1e-3 * rng.random(2)))
    else:
        net = build(model, depth, H, seed, kw, n_in=n_in, classes=2)
        learn = lambda x, t: net.step(x, np.eye(2, dtype=np.float32)[t])
        pred = net.predict
    def acc():
        te = np.random.default_rng(10_000 + seed)
        return float(np.mean([pred(x) == t for x, t in (task_sample(task, te) for _ in range(n_eval))]))
    curve = []
    t0 = time.time()
    for it in range(n_it):
        learn(*task_sample(task, rng))
        if (it + 1) % (n_it // 5) == 0:
            curve.append(acc())
    res = dict(task=task, model=model, depth=depth, H=H, seed=seed, n_it=n_it, kw=kw,
               acc=curve[-1], curve=curve, seconds_train=round(time.time() - t0, 1))
    if model == "spk":
        xs, ys = zip(*(task_sample(task, np.random.default_rng(20_000 + seed)) for _ in range(300)))
        res["credit_corr"] = credit_signal(net, np.array(xs), np.array(ys))
    return res


def fase3b(tasks, models, depths, seeds, H, n_it, kw):
    for task in tasks:
        for m in models:
            for d in depths:
                for s in seeds:
                    extra = "_".join(f"{k}{v}" for k, v in sorted(kw.items()))
                    name = f"f3b_{task}_{m}_d{d}_H{H}_it{n_it}" + (f"_{extra}" if extra else "") + f"_s{s}"
                    cached(name, lambda: task_run(task, m, d, H, s, n_it, kw))


# Cola preinscrita de la fase 3 (constantes fijadas antes de medir; ver el informe):
#   spikes: eta = eta_out = 5e-4 (elegido en la semilla 0, validación, entre 2e-3 y 5e-4)
#   tasas:  eta = 0.01 (elegido en la semilla 0 entre 0.05 y 0.01)
SPK = "eta=5e-4,eta_out=5e-4"
RATE = "eta=0.01"


def cola():
    import subprocess
    py = [sys.executable, str(Path(__file__).resolve())]
    def run(*a):
        subprocess.run(py + list(a), check=False)
    def fashion_seed(s):
        run("fashion", "--models", "spk,spk_res", "--depths", "1,3", "--seeds", s, "--kw", SPK)
        run("fashion", "--models", "fa,rate,bp,rate_res", "--depths", "1,2,3", "--seeds", s, "--kw", RATE)
        run("fashion", "--models", "spk,spk_res", "--depths", "2", "--seeds", s, "--kw", SPK)
        run("fashion", "--models", "spk_wide", "--depths", "3", "--seeds", s, "--kw", SPK)
    fashion_seed("0")
    # paridad: XOR (1 y 3 capas), 4 y 6 bits (1, 2 y 3 capas); spikes y tasas
    for nb, H, deps in ((2, 4, "1,3"), (4, 8, "1,2,3"), (6, 12, "1,2,3")):
        run("parity", "--models", "spk,spk_res,spk_wide", "--nb", str(nb), "--H", str(H),
            "--depths", deps, "--it", "50000", "--kw", "eta=2e-3,eta_out=2e-3")
        run("parity", "--models", "bp,fa,rate,rate_res", "--nb", str(nb), "--H", str(H),
            "--depths", deps, "--it", "50000", "--kw", "eta=0.1")
    for s in "1234":
        fashion_seed(s)
    # barrido chico de constantes (1 contra 3 capas, semillas 0-2)
    for kw in ("eta=2.5e-4,eta_out=2.5e-4", "eta=1e-3,eta_out=1e-3",
               SPK + ",alpha=0.5", SPK + ",alpha=2.0", SPK + ",T=200"):
        run("fashion", "--models", "spk", "--depths", "1,3", "--seeds", "0,1,2", "--kw", kw)


def snr_run(seed, n_train=10_000, Ts=(50, 100, 200, 400, 800)):
    """Causa medida: cuánto del error llega a cada capa en función del tiempo de integración.
    Red de spikes de 3 capas ocultas entrenada n_train ejemplos; después, con los mismos pesos,
    la correlación entre la desviación de ráfagas medida y la ideal por capa, para cada T."""
    from bioelastic.datasets import load_fashion
    Xall, yall, _, _ = load_fashion()
    Xall = Xall.reshape(len(Xall), -1).astype(np.float32) / 255.0
    order = np.random.default_rng(seed).permutation(N_TRAIN)
    net = build("spk", 3, H_FASHION, seed, _kw(SPK))
    for i in order[:n_train]:
        net.step(Xall[i], int(yall[i]))
    out = {}
    idx = order[n_train:n_train + 300]
    for T in Ts:
        net.p.T = T; net._s.T = T
        out[str(T)] = credit_signal(net, Xall[idx], yall[idx])
    return dict(seed=seed, n_train=n_train, credit_corr_by_T=out)


def credito_run(seed, pop, stp, H=100, n_train=5000, Ts=(100, 400), extra=None):
    """Señal de crédito por capa (3 ocultas) según tamaño de ensamble, demultiplexado por
    plasticidad de corto plazo (stp) y tiempo de integración T. Fashion, H unidades por capa."""
    from bioelastic.datasets import load_fashion
    Xall, yall, _, _ = load_fashion()
    Xall = Xall.reshape(len(Xall), -1).astype(np.float32) / 255.0
    order = np.random.default_rng(seed).permutation(N_TRAIN)
    kw = dict(_kw(SPK), pop=pop, stp=stp, noise=0.05 if pop > 1 else 0.0, **(extra or {}))
    net = build("spk", 3, H, seed, kw)
    t0 = time.time()
    for i in order[:n_train]:
        net.step(Xall[i], int(yall[i]))
    out = {}
    idx = order[n_train:n_train + 300]
    spikes = {}
    for T in Ts:
        net.p.T = T; net._s.T = T
        out[str(T)] = credit_signal(net, Xall[idx], yall[idx])
        sp = []
        for i in idx[:100]:
            net.step(Xall[i], -1, learn=False); sp.append(net.spikes())
        spikes[str(T)] = float(np.mean(sp))
    return dict(seed=seed, pop=pop, stp=stp, H=H, n_train=n_train, extra=extra or {},
                credit_corr_by_T=out, spikes_per_inference_by_T=spikes,
                train_seconds=round(time.time() - t0, 1))


HIPOTESIS = {           # criterios en results/dendritas/criterios_hipotesis.json
    "base": {}, "grad4": dict(graded=4), "grad16": dict(graded=16), "gnorm": dict(gnorm=1),
    "grad16_gnorm": dict(graded=16, gnorm=1),
}


def hipotesis():
    for name, ex in HIPOTESIS.items():
        cached(f"hip_credito_{name}_s0", lambda: credito_run(0, 1, 1, extra=ex))
    for name, ex in HIPOTESIS.items():
        kw = dict(dict(eta=2e-3, eta_out=2e-3, T=100), **ex)
        for d in (1, 3):
            for s_ in range(5):
                cached(f"hip_xor_{name}_d{d}_s{s_}", lambda: task_run("par2", "spk", d, 4, s_, 50_000, kw))


def hipotesis_t400():
    """XOR con 3 capas con meseta graduada K 16 + ganancia normalizada y T 400 ms (crédito
    medido en Fashion: 0.30 / 0.61 / 0.82). Dosis-respuesta contra el umbral de umbral()."""
    kw = dict(eta=2e-3, eta_out=2e-3, T=400, graded=16, gnorm=1)
    for d in (1, 3):
        for s_ in range(5):
            cached(f"hip_xor_grad16_gnorm_T400_d{d}_s{s_}", lambda: task_run("par2", "spk", d, 4, s_, 50_000, kw))


def umbral_corr(net, task, n=300, seed=0):
    """Correlación por capa entre la señal de crédito con ruido y la misma sin ruido."""
    rng = np.random.default_rng(30_000 + seed)
    a = [[] for _ in range(net.L + 1)]; b = [[] for _ in range(net.L + 1)]
    sigma = net.credit_noise
    for _ in range(n):
        x, t = task_sample(task, rng)
        e = net.forward(x); tgt = np.eye(2, dtype=np.float32)[t]
        net.credit_noise = 0.0; clean = net.deltas(e, tgt)
        net.credit_noise = sigma; noisy = net.deltas(e, tgt)
        for l in range(1, net.L + 1):
            a[l].append(clean[l]); b[l].append(noisy[l])
    return [float(np.corrcoef(np.ravel(a[l]), np.ravel(b[l]))[0, 1]) for l in range(1, net.L + 1)]


def umbral():
    """Cuánta correlación de crédito por capa necesita la regla (en tasas) para XOR con 3 capas
    de 4 unidades: se inyecta ruido controlado en la señal de cada capa (incluida la salida)."""
    for sigma in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0):
        for s_ in range(5):
            def f():
                r = task_run("par2", "rate", 3, 4, s_, 50_000, dict(eta=0.1, credit_noise=sigma))
                net = build("rate", 3, 4, s_, dict(eta=0.1, credit_noise=sigma), n_in=4, classes=2)
                r["credit_corr_vs_clean"] = umbral_corr(net, "par2", seed=s_)
                return r
            cached(f"umbral_xor_rate_d3_sigma{sigma}_s{s_}", f)


def _load(pattern):
    out = {}
    for f in sorted(OUT.glob(pattern)):
        r = json.loads(f.read_text())
        out.setdefault(f.name.rsplit("_s", 1)[0], {})[r["seed"]] = r
    return out


def regla(d1, d3, res3, metric):
    """Regla de éxito preinscrita (ver la docstring del módulo y el informe de la fase 3)."""
    seeds = sorted(set(d1) & set(d3) & set(res3))
    if len(seeds) < 5:
        return dict(ok=None, motivo=f"{len(seeds)} semillas")
    m = lambda R: np.array([R[s][metric] if metric != "probe" else R[s]["probe"][-1] for s in seeds])
    a, b, r = m(d1), m(d3), m(res3)
    sd = max(a.std(), b.std())
    gana_prof = bool(np.all(b > a) and (b - a).mean() > sd)
    gana_res = bool(np.all(b > r))
    return dict(ok=gana_prof and gana_res, d3_menos_d1=round(float((b - a).mean()) * 100, 2),
                desvio=round(float(sd) * 100, 2), d3_mayor_d1_en=int(np.sum(b > a)),
                d3_mayor_res_en=int(np.sum(b > r)))


def resumen():
    R = _load("f3_*_s*.json")
    rows = []
    for name, by in sorted(R.items()):
        v = np.array([r["val_acc"] for r in by.values()])
        pr = np.array([r["probe"] for r in by.values()])
        extra = ""
        r0 = next(iter(by.values()))
        if "spikes_per_inference" in r0:
            extra += f"  spikes/inf {np.mean([r['spikes_per_inference'] for r in by.values()]):.0f}"
        if "credit_corr" in r0:
            extra += f"  crédito {np.round(np.mean([r['credit_corr'] for r in by.values()], 0), 3).tolist()}"
        if "align_bp_second_half" in r0:
            extra += f"  cos(bp) {np.round(np.mean([r['align_bp_second_half'] for r in by.values()], 0), 3).tolist()}"
        print(f"{name:<52} n={len(v)}  acc {100 * v.mean():.2f}±{100 * v.std():.2f}  sonda "
              + " ".join(f"{100 * m:.2f}±{100 * s:.2f}" for m, s in zip(pr.mean(0), pr.std(0))) + extra)
        rows.append(dict(name=name, seeds=sorted(by), acc=v.tolist(), probe=pr.tolist()))
    verdict = {}
    for fam, tag in (("spk", f"H{H_FASHION}_eta0.0005_eta_out0.0005"), ("rate", f"H{H_FASHION}_eta0.01"),
                     ("fa", f"H{H_FASHION}_eta0.01"), ("bp", f"H{H_FASHION}_eta0.01")):
        res = "spk_res" if fam == "spk" else "rate_res"
        d1, d3 = R.get(f"f3_{fam}_d1_{tag}", {}), R.get(f"f3_{fam}_d3_{tag}", {})
        r3 = R.get(f"f3_{res}_d3_{tag}", {})
        for metric in ("probe", "val_acc"):
            verdict[f"{fam}:{metric}"] = regla(d1, d3, r3, metric)
    for k, v in verdict.items():
        print("regla", k, v)
    P = _load("f3par_*_s*.json")
    for name, by in sorted(P.items()):
        a = np.array([r["acc"] for r in by.values()])
        print(f"{name:<52} n={len(a)}  acc {100 * a.mean():.1f}±{100 * a.std():.1f}  "
              f"resueltas {int(np.sum(a == 1.0))}/{len(a)}")
    B = _load("f3b_*_s*.json")
    b3 = {}
    for name, by in sorted(B.items()):
        a = np.array([r["acc"] for r in by.values()])
        cc = [r["credit_corr"] for r in by.values() if "credit_corr" in r]
        b3[name] = a.tolist()
        print(f"{name:<70} n={len(a)}  acc {100 * a.mean():.1f}±{100 * a.std():.1f}  "
              f"resueltas(>0.9) {int(np.sum(a > 0.9))}/{len(a)}"
              + (f"  crédito {np.round(np.mean(cc, 0), 3).tolist()}" if cc else ""))
    Hh = _load("hip_*_s*.json")
    for name, by in sorted(Hh.items()):
        r0 = next(iter(by.values()))
        if "credit_corr_by_T" in r0:
            print(name, {T: np.round(v, 3).tolist() for T, v in r0["credit_corr_by_T"].items()},
                  "spikes/inf", r0.get("spikes_per_inference_by_T"))
        else:
            a = np.array([r["acc"] for r in by.values()])
            print(f"{name:<40} n={len(a)} acc {100 * a.mean():.1f}  resueltas(>0.9) {int(np.sum(a > 0.9))}/{len(a)}")
    (OUT / "resumen_fase3.json").write_text(json.dumps(dict(rows=rows, regla=verdict), indent=1))


def cola3b():
    """Cola de la fase 3b (criterios en results/dendritas/criterios_fase3b.json)."""
    import subprocess
    py = [sys.executable, str(Path(__file__).resolve())]
    def run(*a):
        subprocess.run(py + list(a), check=False)
    run("credito", "--seeds", "0")
    common = ["--tasks", "par8", "--H", "8", "--it", "200000", "--depths", "1,3", "--seeds", "0,1,2,3,4"]
    run("tareas", "--models", "rate,fa,rate_res", "--kw", "eta=0.1", *common)
    run("tareas", "--models", "spk,spk_res,spk_wide", "--kw", "eta=2e-3,eta_out=2e-3,T=100", *common)
    p16 = "eta=2e-3,eta_out=2e-3,T=100,pop=16,noise=0.05"
    run("tareas", "--models", "spk,spk_res,spk_wide", "--kw", p16, *common)
    for k in ("1e-3", "4e-3"):
        run("tareas", "--models", "spk", "--kw", p16.replace("2e-3", k), *common)
    run("credito", "--seeds", "1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fase")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--models", default="spk,spk_res")
    ap.add_argument("--depths", default="1,2,3")
    ap.add_argument("--kw", default="")
    ap.add_argument("--H", type=int, default=0)
    ap.add_argument("--n", type=int, default=N_TRAIN)
    ap.add_argument("--nb", default="2,4,6")
    ap.add_argument("--it", type=int, default=100_000)
    ap.add_argument("--tasks", default="par8")
    args, rest = ap.parse_known_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    models = args.models.split(","); depths = [int(d) for d in args.depths.split(",")]
    if args.fase == "fase1":
        fase1(seeds)
    elif args.fase == "fashion":
        fase3_fashion(models, depths, seeds, _kw(args.kw), args.H or H_FASHION, args.n)
    elif args.fase == "snr":
        for s_ in seeds:
            cached(f"snr_s{s_}", lambda: snr_run(s_))
    elif args.fase == "tareas":
        fase3b(args.tasks.split(","), models, depths, seeds, args.H or 8, args.it, _kw(args.kw))
    elif args.fase == "credito":
        for pop in (1, 4, 16):
            for stp in (1, 0):
                for s_ in seeds:
                    cached(f"credito_pop{pop}_stp{stp}_s{s_}", lambda: credito_run(s_, pop, stp))
    elif args.fase == "hipotesis":
        hipotesis()
    elif args.fase == "hipotesis_t400":
        hipotesis_t400()
    elif args.fase == "umbral":
        umbral()
    elif args.fase == "resumen":
        resumen()
    elif args.fase == "cola3b":
        cola3b()
    elif args.fase == "cola":
        cola()
    elif args.fase == "parity":
        fase3_parity(models, [int(b) for b in args.nb.split(",")], depths, seeds,
                     args.H or 16, args.it, _kw(args.kw))
    else:
        raise SystemExit(f"fase desconocida: {args.fase}")


if __name__ == "__main__":
    main()
