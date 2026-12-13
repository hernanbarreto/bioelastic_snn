"""Dendritas, fase 4: aprendizaje local y predictivo por capa en un flujo online con repetición.

Condición (ver el README): muestra por muestra, sin lotes, pero los datos se repiten (P pasadas
sobre N imágenes, cada pasada en otro orden). Cada imagen llega como dos vistas consecutivas
(desplazamiento de hasta 2 px y espejo horizontal al azar): la segunda vista es lo que la capa
tiene que predecir a partir de la primera.

Protocolo de medición: validación = imágenes que no están en el flujo (Fashion: últimas 5 000
de entrenamiento; CIFAR-10 en grises: últimas 5 000 de entrenamiento). El test no se toca.
Sonda lineal: ridge sobre 5 000 imágenes del flujo, sin aumento, con la red congelada.

  cal      calibración con bp (supervisado) por profundidad: ¿la tarea discrimina?
  costo    segundos de CPU por pasada de la red de spikes (motor Rust)

Resultados en caché reanudable: results/dendritas/f4_<...>.json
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
from exp_dendritas import cached, ridge_dense  # noqa: E402

N_PROBE = 5_000


def load(task):
    """(X en [0,1] con forma (n, h, w), y, Xva, yva). Las últimas 5 000 de entrenamiento son la
    validación; las primeras forman el flujo."""
    from bioelastic.datasets import load_cifar10, load_fashion
    if task == "fashion":
        X, y, _, _ = load_fashion()
        X = X.astype(np.float32) / 255.0
    elif task == "cifar_gris":
        X, y, _, _ = load_cifar10()
        X = X.astype(np.float32).mean(3) / 255.0
    else:
        raise ValueError(task)
    n = len(X) - 5000
    return X[:n], y[:n], X[n:], y[n:]


def view(img, rng, shift=2):
    """Una vista: desplazamiento entero de hasta `shift` px (relleno con 0) y espejo al azar."""
    dy, dx = rng.integers(-shift, shift + 1, 2)
    out = np.zeros_like(img)
    h, w = img.shape
    ys, yd = (slice(dy, h), slice(0, h - dy)) if dy >= 0 else (slice(0, h + dy), slice(-dy, h))
    xs, xd = (slice(dx, w), slice(0, w - dx)) if dx >= 0 else (slice(0, w + dx), slice(-dx, w))
    out[ys, xs] = img[yd, xd]
    if rng.random() < 0.5:
        out = out[:, ::-1]
    return out.ravel()


def stream(X, n_img, passes, rng):
    """Flujo online: P pasadas sobre las primeras n_img imágenes, en otro orden cada vez; cada
    imagen da dos vistas consecutivas. Devuelve (índice, vista 1, vista 2)."""
    for _ in range(passes):
        for i in rng.permutation(n_img):
            yield i, view(X[i], rng), view(X[i], rng)


def evaluate(net, X, y, Xva, yva, n_img, depth):
    """Precisión de la salida en validación y sonda ridge por capa oculta."""
    tr = np.arange(min(N_PROBE, n_img))
    def codes(Xs):
        E = [net.forward(x.ravel()) for x in Xs]
        return [np.array([e[l] for e in E]) for l in range(1, depth + 1)], np.array([int(np.argmax(e[-1])) for e in E])
    Ztr, _ = codes(X[tr]); Zva, pva = codes(Xva)
    return dict(val_acc=float(np.mean(pva == yva)),
                probe=[ridge_dense(a, y[tr], b, yva) for a, b in zip(Ztr, Zva)])


def cal_run(task, depth, seed, H, n_img, passes, eta):
    """bp supervisado, la misma arquitectura de tasas, con las dos vistas como ejemplos."""
    from bioelastic.dendritas.rate import RateNet
    X, y, Xva, yva = load(task)
    rng = np.random.default_rng(seed)
    net = RateNet([X[0].size] + [H] * depth + [10], mode="bp", eta=eta, seed=seed)
    eye = np.eye(10, dtype=np.float32)
    t0 = time.time(); curve = []
    for k, (i, v1, v2) in enumerate(stream(X, n_img, passes, rng)):
        net.step(v1, eye[y[i]]); net.step(v2, eye[y[i]])
        if (k + 1) % n_img == 0 and (k + 1) // n_img in (1, max(1, passes // 2)):
            curve.append(evaluate(net, X, y, Xva, yva, n_img, depth))
    res = evaluate(net, X, y, Xva, yva, n_img, depth)
    res.update(task=task, depth=depth, seed=seed, H=H, n_img=n_img, passes=passes, eta=eta,
               curve=curve, train_seconds=round(time.time() - t0, 1))
    return res


def part_ratio(Z):
    """Dimensionalidad efectiva (razón de participación) de los códigos de una capa."""
    Z = Z - Z.mean(0)
    ev = np.clip(np.linalg.eigvalsh(np.cov(Z.T)), 0, None)
    return float(ev.sum() ** 2 / (np.sum(ev ** 2) + 1e-12))


def lpl_run(task, depth, seed, H, n_img, passes, kw, model="lpl"):
    """LPL en tasas sin etiqueta. model: lpl (aprende) | res (fija al azar, misma arquitectura) |
    wide (fija al azar, una capa de depth*H). Se mide la sonda por capa y la dimensionalidad."""
    from bioelastic.dendritas.rate import LPLNet
    X, y, Xva, yva = load(task)
    rng = np.random.default_rng(seed)
    sizes = [X[0].size] + ([H * depth] if model == "wide" else [H] * depth)
    kw = dict(kw)
    if "terms" in kw:
        kw["terms"] = tuple(kw["terms"].split("+"))
    net = LPLNet(sizes, seed=seed, **kw)
    t0 = time.time()
    if model == "lpl":
        for i, v1, v2 in stream(X, n_img, passes, rng):
            net.pair_step(v1, v2)
    tr = np.arange(min(N_PROBE, n_img))
    Ztr = [np.array(z) for z in zip(*[net.codes(x.ravel()) for x in X[tr]])]
    Zva = [np.array(z) for z in zip(*[net.codes(x.ravel()) for x in Xva])]
    # invarianza: distancia entre dos vistas de la misma imagen sobre la varianza entre imágenes
    vr = np.random.default_rng(99)
    inv = []
    for l in range(len(Zva)):
        d = []
        for x in Xva[:500]:
            a = net.codes(view(x, vr))[l]; b = net.codes(view(x, vr))[l]
            d.append(np.sum((a - b) ** 2))
        inv.append(float(np.mean(d) / (np.sum(Zva[l].var(0)) * 2 + 1e-12)))
    return dict(task=task, model=model, depth=depth, seed=seed, H=H, n_img=n_img, passes=passes,
                kw={k: (list(v) if isinstance(v, tuple) else v) for k, v in kw.items()},
                invariance_ratio=inv,
                probe=[ridge_dense(a, y[tr], b, yva) for a, b in zip(Ztr, Zva)],
                dim=[part_ratio(z) for z in Zva], mean_rate=[float(z.mean()) for z in Zva],
                train_seconds=round(time.time() - t0, 1))


# Arquitectura local (CIFAR-10 en grises, 32 x 32): (parche, paso, neuronas por posición)
LOCAL_SPECS = [(8, 4, 16), (3, 2, 64), (3, 1, 256)]        # 784, 576 y 256 neuronas
LOCAL_WIDE_C = 33                                          # una capa de 7 x 7 x 33 = 1 617


def local_specs(depth, model):
    if model == "wide":
        return [(8, 4, LOCAL_WIDE_C)]
    return LOCAL_SPECS[:depth]


def local_run(task, depth, seed, n_img, passes, kw, model, views=2):
    """model: bp (con etiqueta) | lpl (sin etiqueta) | res (al azar) | wide (al azar, 1 capa ancha).
    Sonda ridge por capa, precisión de la lectura online, dimensionalidad e invarianza."""
    from bioelastic.dendritas.local import LocalNet
    X, y, Xva, yva = load(task)
    rng = np.random.default_rng(seed)
    kw = dict(kw)
    if "terms" in kw:
        kw["terms"] = tuple(kw["terms"].split("+"))
    mode = {"bp": "bp", "lpl": "lpl", "res": "fixed", "wide": "fixed", "burst": "burst", "fa": "fa",
            "burst_lin": "burst_lin", "burst_plat": "burst_plat", "burst_sym": "burst_sym"}[model]
    net = LocalNet(X[0].shape, local_specs(depth, model), mode=mode, seed=seed, **kw)
    eye = np.eye(10, dtype=np.float32)
    t0 = time.time()
    for i, v1, v2 in stream(X, n_img, passes, rng):
        if model == "lpl":
            net.pair_step(v1, v2)
        elif model in ("burst", "fa", "burst_lin", "burst_plat", "burst_sym"):
            net.step_sup(v1, eye[y[i]])
            if views == 2:
                net.step_sup(v2, eye[y[i]])
        else:
            net.step_bp(v1, eye[y[i]]); net.step_bp(v2, eye[y[i]])
    t_train = time.time() - t0
    if model == "lpl":                 # lectura online sobre la capa de arriba, una pasada
        for i in rng.permutation(n_img):
            net.step_bp(X[i], eye[y[i]])
    tr = np.arange(min(N_PROBE, n_img))
    Ztr = [np.array(z) for z in zip(*[net.codes(x) for x in X[tr]])]
    Zva = [np.array(z) for z in zip(*[net.codes(x) for x in Xva])]
    vr = np.random.default_rng(99)
    inv = []
    for l in range(len(Zva)):
        d = [np.sum((net.codes(view(x, vr))[l] - net.codes(view(x, vr))[l]) ** 2) for x in Xva[:300]]
        inv.append(float(np.mean(d) / (np.sum(Zva[l].var(0)) * 2 + 1e-12)))
    cos = {}
    if model in ("burst", "fa", "burst_lin", "burst_plat", "burst_sym"):
        ar = np.random.default_rng(77)
        js = ar.integers(0, n_img, 200)
        cos["recorte_salida_y_capas"] = np.mean([net.clipping(X[j], eye[y[j]]) for j in js], 0).round(4).tolist()
        cos["bp"] = np.mean([net.alignment(X[j], eye[y[j]], "bp") for j in js], 0).round(4).tolist()
        cos["fa"] = np.mean([net.alignment(X[j], eye[y[j]], "fa") for j in js], 0).round(4).tolist()
    return dict(task=task, model=model, depth=depth, seed=seed, n_img=n_img, passes=passes,
                kw={k: (list(v) if isinstance(v, tuple) else v) for k, v in kw.items()},
                coseno_final=cos,
                specs=local_specs(depth, model), neurons=net.n[1:], synapses=net.synapses(),
                val_acc=float(np.mean([(net.predict_out(x) if model in ("burst", "fa", "burst_lin", "burst_plat", "burst_sym") else net.predict(x)) == t
                                       for x, t in zip(Xva, yva)])),
                saturation=[float(np.mean((z > 0.95) | (z < 0.05))) for z in Zva],
                probe=[ridge_dense(a, y[tr], b, yva) for a, b in zip(Ztr, Zva)],
                dim=[part_ratio(z) for z in Zva], invariance_ratio=inv,
                mean_rate=[float(z.mean()) for z in Zva], train_seconds=round(t_train, 1))


def align_run(task, model, n_img, passes, seed=0):
    """Alineamiento por capa de la regla (burst o fa) con el gradiente exacto, a lo largo del
    aprendizaje, en la red local de 3 capas."""
    from bioelastic.dendritas.local import LocalNet
    X, y, _, _ = load(task)
    rng = np.random.default_rng(seed)
    net = LocalNet(X[0].shape, LOCAL_SPECS, mode=model, seed=seed, eta=0.01)
    eye = np.eye(10, dtype=np.float32)
    curve = []
    for k, (i, v1, v2) in enumerate(stream(X, n_img, passes, rng)):
        if k % 500 == 0:
            curve.append(np.mean([net.alignment(X[j], eye[y[j]]) for j in rng.integers(0, n_img, 20)], 0).tolist())
        net.step_sup(v1, eye[y[i]]); net.step_sup(v2, eye[y[i]])
    return dict(task=task, model=model, n_img=n_img, passes=passes, every=500, cos_bp_by_layer=curve)


def costo_run(task, depth, H, n_img, T, pop=1, extra=None):
    """Segundos de CPU de la red de spikes por imagen (dos vistas, con aprendizaje)."""
    from bioelastic.dendritas import DendriticNet, Params
    X, y, _, _ = load(task)
    p = Params(**dict(dict(graded=0, gnorm=0, direct=0, T=T, pop=pop, eta=5e-4, eta_out=5e-4), **(extra or {})))
    net = DendriticNet([X[0].size] + [H] * depth + [100], 10, p, seed=0)
    rng = np.random.default_rng(0)
    t0 = time.process_time(); k = 0
    for i, v1, v2 in stream(X, n_img, 1, rng):
        net.step(v1, int(y[i])); net.step(v2, int(y[i])); k += 1
    s = (time.process_time() - t0) / k
    return dict(task=task, depth=depth, H=H, T=T, pop=pop, cpu_s_per_image=s, n=k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fase")
    ap.add_argument("--task", default="fashion")
    ap.add_argument("--depths", default="1,2,3")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--H", type=int, default=256)
    ap.add_argument("--n_img", type=int, default=20_000)
    ap.add_argument("--passes", type=int, default=10)
    ap.add_argument("--eta", type=float, default=0.01)
    ap.add_argument("--T", type=int, default=100)
    ap.add_argument("--kw", default="")
    ap.add_argument("--models", default="lpl")
    a = ap.parse_args()
    depths = [int(d) for d in a.depths.split(",")]
    seeds = [int(s) for s in a.seeds.split(",")]
    if a.fase == "cal":
        for d in depths:
            for s in seeds:
                cached(f"f4cal_{a.task}_bp_d{d}_H{a.H}_n{a.n_img}_p{a.passes}_eta{a.eta}_s{s}",
                       lambda: cal_run(a.task, d, s, a.H, a.n_img, a.passes, a.eta))
    elif a.fase == "lpl":
        kw = {}
        for it in filter(None, a.kw.split(",")):
            k, v = it.split("="); kw[k] = v if k == "terms" else float(v)
        tag = "_".join(f"{k}{v}" for k, v in sorted(kw.items()))
        for m in a.models.split(","):
            for d in depths:
                for s in seeds:
                    cached(f"f4lpl_{a.task}_{m}_d{d}_H{a.H}_n{a.n_img}_p{a.passes}" + (f"_{tag}" if tag else "") + f"_s{s}",
                           lambda: lpl_run(a.task, d, s, a.H, a.n_img, a.passes, kw, m))
    elif a.fase == "local":
        kw = {}
        for it in filter(None, a.kw.split(",")):
            k, v = it.split("="); kw[k] = v if k == "terms" else float(v)
        if "adapt" in kw:
            kw["adapt"] = bool(kw["adapt"])
        views = int(kw.pop("views", 2))
        tag = "_".join(f"{k}{v}" for k, v in sorted(kw.items())) + ("_v1" if views == 1 else "")
        for m in a.models.split(","):
            for d in depths:
                for s in seeds:
                    cached(f"f4loc_{a.task}_{m}_d{d}_n{a.n_img}_p{a.passes}" + (f"_{tag}" if tag else "") + f"_s{s}",
                           lambda: local_run(a.task, d, s, a.n_img, a.passes, kw, m, views))
    elif a.fase == "alineamiento":
        for m in a.models.split(","):
            cached(f"f4align_{a.task}_{m}_d3_n{a.n_img}_p{a.passes}_s0", lambda: align_run(a.task, m, a.n_img, a.passes))
    elif a.fase == "costo":
        for d in depths:
            cached(f"f4costo_{a.task}_d{d}_H{a.H}_T{a.T}",
                   lambda: costo_run(a.task, d, a.H, 300, a.T))
    else:
        raise SystemExit(a.fase)


if __name__ == "__main__":
    main()
