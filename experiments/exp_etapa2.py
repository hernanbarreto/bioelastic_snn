"""Etapa 2: una capa en spikes contra controles del mismo tamaño.

Hipótesis: una capa de piramidales de dos compartimentos, con crédito local por el apical
(regla de ráfagas con meseta graduada y ganancia apical normalizada), aprende representaciones
mejores que un reservorio del mismo número de neuronas y sinapsis, y que Hebb convencional con
k-WTA, con costo en spikes acotado.

Protocolo: una pasada online sobre las primeras 55 000 imágenes de entrenamiento en el orden de
la semilla; validación = últimas 5 000; sonda ridge sobre 5 000 imágenes ya vistas, red congelada.
Criterios en results/dendritas/criterios_etapa2.json (fijados antes de medir).

Modelos (300 neuronas ocultas, 784 x 300 sinapsis):
  spk      regla completa (meseta graduada K y gnorm según kw)
  spk_res  la misma red con la capa oculta fija al azar (sólo aprende la salida)
  hebb     Hebb convencional con k-WTA (instar sobre las k ganadoras), en tasas

Métricas: sonda (y en entrada con ruido gaussiano 0.2), precisión de la salida, dimensión
efectiva, deriva de la tasa media entre el primer y el último 10 % del flujo, spikes por
inferencia.

  python experiments/exp_etapa2.py --data fashion --models spk,spk_res,hebb --seeds 0-9 --kw ...
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
from exp_dendritas import N_PROBE, N_TRAIN, SIN_MESETA, _kw, cached, ridge_dense  # noqa: E402

H = 300


def load(name):
    from bioelastic.datasets import load_cifar10, load_fashion, load_mnist
    if name == "cifar_local":
        X, y, _, _ = load_cifar10()
        return X.astype(np.float32).mean(3).reshape(len(X), -1) / 255.0, y
    X, y, _, _ = load_mnist() if name == "mnist" else load_fashion()
    return X.reshape(len(X), -1).astype(np.float32) / 255.0, y


def local_mask(C=16, patch=8, stride=4):
    """CIFAR en grises 32 x 32: 7 x 7 posiciones x C neuronas, cada una con su parche de 8 x 8
    y sus propios pesos (conectividad local, sin compartir). Máscara 1024 x (49 C)."""
    from bioelastic.dendritas.local import grid_layer
    idx, _ = grid_layer((32, 32), 1, patch, stride, C)
    mk = np.zeros((1024, len(idx)), bool)
    for v, row in enumerate(idx):
        mk[row, v] = True
    return mk


def part_ratio(Z):
    Z = np.asarray(Z, float); Z = Z - Z.mean(0)
    ev = np.clip(np.linalg.eigvalsh(np.cov(Z.T)), 0, None)
    return float(ev.sum() ** 2 / (np.sum(ev ** 2) + 1e-12))


class HebbKWTA:
    """Hebb convencional con k-WTA: las k neuronas con mayor activación mueven sus pesos hacia la
    entrada (instar, W_i += eta (x - W_i)); el código es la activación de las ganadoras."""

    def __init__(self, n_in, n, k=15, eta=0.02, seed=0):
        rng = np.random.default_rng(seed)
        self.W = rng.random((n, n_in)).astype(np.float32)
        self.W /= np.linalg.norm(self.W, axis=1, keepdims=True)
        self.k, self.eta = k, eta

    def code(self, x):
        a = self.W @ x
        out = np.zeros_like(a); top = np.argpartition(a, -self.k)[-self.k:]
        out[top] = a[top]
        return out, top

    def learn(self, x):
        _, top = self.code(x)
        xn = x / (np.linalg.norm(x) + 1e-6)
        self.W[top] += self.eta * (xn - self.W[top])
        if getattr(self, "mask", None) is not None:
            self.W[top] *= self.mask[top]


def run(data, model, seed, kw):
    from bioelastic.dendritas import DendriticNet, Params
    X, y = load(data)
    n_tr = len(X) - 5000
    order = np.random.default_rng(seed).permutation(n_tr)
    va = np.arange(n_tr, n_tr + 5000)
    n_in = X.shape[1]
    mask = local_mask() if data == "cifar_local" else None
    Hn = mask.shape[1] if mask is not None else H
    noise = np.random.default_rng(1000 + seed)
    Xn = np.clip(X[va] + noise.normal(0, 0.2, X[va].shape).astype(np.float32), 0, 1)
    t0 = time.time()
    rates = []
    if model == "hebb":
        net = HebbKWTA(n_in, Hn, seed=seed, **{k: v for k, v in kw.items() if k in ("k", "eta")})
        if mask is not None:
            net.W *= mask.T
            net.W /= np.linalg.norm(net.W, axis=1, keepdims=True)
            net.mask = mask.T
        for i in order:
            net.learn(X[i])
        enc = lambda x: net.code(x)[0]
        acc, spikes = None, None
    else:
        p = Params(**dict(SIN_MESETA, **kw))
        net = DendriticNet([n_in, Hn, 100], 10, p, seed=seed, reservoir=(model == "spk_res"),
                           conn=None if mask is None else [mask, None])
        for n, i in enumerate(order):
            net.step(X[i], int(y[i]))
            if n < 5500 or n >= n_tr - 5500:
                rates.append(float(net.cnt_e[1].mean()))
        def enc(x):
            net.step(x, -1, learn=False)
            return net.unit_counts(1)[0]
        preds, sp = [], []
        for i in va:
            out = net.step(X[i], -1, learn=False)
            preds.append(int(np.argmax(out + 1e-3 * np.random.default_rng(int(i)).random(10))))
            sp.append(net.spikes())
        acc, spikes = float(np.mean(np.array(preds) == y[va])), float(np.mean(sp))
    t_train = time.time() - t0
    tr = order[-N_PROBE:]
    Ztr = np.array([enc(X[i]) for i in tr]); Zva = np.array([enc(X[i]) for i in va])
    Zn = np.array([enc(x) for x in Xn])
    res = dict(data=data, model=model, seed=seed, kw=kw, H=Hn,
               synapses=int(mask.sum()) if mask is not None else n_in * Hn,
               probe=ridge_dense(Ztr, y[tr], Zva, y[va]),
               probe_noise=ridge_dense(Ztr, y[tr], Zn, y[va]),
               val_acc=acc, dim=part_ratio(Zva), spikes_per_inference=spikes,
               rate_drift=(float(np.mean(rates[-5500:]) / max(np.mean(rates[:5500]), 1e-9)) if rates else None),
               seconds=round(t_train, 1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="fashion")
    ap.add_argument("--models", default="spk,spk_res,hebb")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--kw", default="")
    ap.add_argument("--deriva", action="store_true")
    ap.add_argument("--xor", action="store_true")
    ap.add_argument("--latencia", action="store_true")
    ap.add_argument("--par", default="", help="nb,H,iteraciones")
    ap.add_argument("--superficie", default="", help="0 o 1 (mitad de los puntos)")
    ap.add_argument("--etapa3", default="", help="profundidades, p. ej. 1,3 (modelos spk|res|wide; wide con 1)")
    ap.add_argument("--vistas", type=int, default=2)
    ap.add_argument("--n_img", type=int, default=10_000)
    ap.add_argument("--adelante", default="", help="modelo:profundidad:semilla, separados por coma")
    a = ap.parse_args()
    lo, hi = (a.seeds.split("-") + [None])[:2]
    seeds = list(range(int(lo), int(hi) + 1)) if hi else [int(s) for s in a.seeds.split(",")]
    kw = _kw(a.kw)
    tag = "_".join(f"{k}{v}" for k, v in sorted(kw.items()))
    if a.adelante:
        for item in a.adelante.split(","):
            m, d, s = item.split(":"); d, s = int(d), int(s)
            for T, pop, nz in ADELANTE:
                cached(f"e3fw_{m}_d{d}_T{T}_pop{pop}_noise{nz}_s{s}", lambda: adelante_run(m, d, s, T, pop, nz))
        return
    if a.etapa3:
        for d in (int(v) for v in a.etapa3.split(",")):
            for m in a.models.split(","):
                # default vigente (H3d); las corridas de H3c quedan en caché. evo=k: regla evolutiva (e3_evo)
                k_ = dict(T=100, **kw) if "evo" in kw else dict(E3_BASE, **kw)
                t_ = "_".join(f"{k}{v}" for k, v in sorted(k_.items())) + ("_v2" if a.vistas == 2 else "")
                t_ += f"_n{a.n_img}" if a.n_img != 10_000 else ""
                for s in seeds:
                    cached(f"e3spk_{m}_d{d}_{t_}_s{s}",
                           lambda: etapa3_run(m, d, s, k_, n_img=a.n_img, views=a.vistas))
        return
    if a.latencia:
        for s in seeds:
            cached(f"e2lat_{a.data}_{tag}_s{s}", lambda: latencia_run(a.data, s, kw))
        return
    if a.superficie:
        pts = superficie_puntos()
        mitad = int(a.superficie)                   # 0 o 1: reparte los puntos entre dos procesos
        for idx, (kw, ss, m) in enumerate(pts):
            for s in ss:
                if (idx + s) % 2 != mitad:
                    continue
                kw_ = dict(kw)
                if kw_.get("eta") == 5e-4 and list(kw_) == list(SUP_DEFAULT):
                    pass
                t = "_".join(f"{k}{v}" for k, v in sorted(_kw(",".join(f"{k}={v}" for k, v in kw_.items())).items()))
                cached(f"e2_fashion_{m}_{t}_s{s}", lambda: run("fashion", m, s, _kw(",".join(f"{k}={v}" for k, v in kw_.items()))))
        return
    if a.par:
        nb, Hp, it = (int(v) for v in a.par.split(","))
        for m in a.models.split(","):
            for s in seeds:
                cached(f"e2par_nb{nb}_H{Hp}_it{it}_{m}_{tag}_s{s}", lambda: par_run(m, s, kw, nb, Hp, it))
        return
    if a.xor:
        for m in a.models.split(","):
            for s in seeds:
                cached(f"e2xor_{m}_{tag}_s{s}", lambda: xor_run(m, s, kw))
        return
    if a.deriva:
        for s in seeds:
            cached(f"e2deriva_{a.data}_{tag}_s{s}", lambda: deriva_run(a.data, s, kw))
        return
    for m in a.models.split(","):
        k = {} if m == "hebb" else kw
        t = "" if m == "hebb" else tag
        for s in seeds:
            cached(f"e2_{a.data}_{m}" + (f"_{t}" if t else "") + f"_s{s}", lambda: run(a.data, m, s, k))



def latencia_run(data, seed, kw, every=5000, n_rec=50):
    """Diagnóstico de la variable que regula la homeostasis: cada `every` ejemplos, sobre n_rec
    presentaciones sin aprendizaje, eventos por presentación, tiempo medio de los eventos dentro
    de la presentación y promedio temporal de la tasa propia (la traza que ve la homeostasis)."""
    from bioelastic.dendritas import DendriticNet, Params
    X, y = load(data)
    order = np.random.default_rng(seed).permutation(len(X) - 5000)
    p = Params(**dict(SIN_MESETA, **kw))
    net = DendriticNet([X.shape[1], H, 100], 10, p, seed=seed)
    de = np.exp(-1.0 / p.tau_e)
    out = []
    for n, i in enumerate(order):
        net.step(X[i], int(y[i]))
        if (n + 1) % every == 0 or n == 0:
            net.record(True)
            cnt, tm, tr = [], [], []
            for j in order[:n_rec]:
                net.step(X[j], int(y[j]), learn=False)
                e = net.rec["e"][1]                       # (T, n)
                tt = np.arange(p.T)[:, None]
                cnt.append(e.sum(0).mean())
                tm.append(float((e * tt).sum() / max(e.sum(), 1)))
                trace = np.zeros(e.shape[1]); acc = 0.0
                for t in range(p.T):
                    trace = trace * de + e[t] * (1 - de); acc += trace.mean()
                tr.append(acc / p.T)
            net.record(False)
            out.append(dict(n=n + 1, eventos=float(np.mean(cnt)), t_medio=float(np.mean(tm)),
                            traza_media=float(np.mean(tr)), rho=float(net.rho[1])))
    return dict(data=data, seed=seed, kw=kw, traza=out)


def xor_run(model, seed, kw, H_xor=4, n_it=50_000, reps=20):
    """XOR con dos evaluaciones: la de criterios_etapa2.json (1 000 ejemplos, una presentación
    cada uno) y la preinscrita en criterios_etapa2_xor.json (cada uno de los 4 patrones presentado
    20 veces; se suman los eventos de salida por clase)."""
    from bioelastic.dendritas import DendriticNet, Params
    from exp_dendritas import OUT_PER_CLASS, task_sample
    rng = np.random.default_rng(seed)
    p = Params(**dict(dict(SIN_MESETA, rate_in=0.3), **kw))
    net = DendriticNet([4, H_xor, 2 * OUT_PER_CLASS], 2, p, seed=seed, reservoir=(model == "spk_res"))
    for _ in range(n_it):
        x, t = task_sample("par2", rng); net.step(x, t)
    te = np.random.default_rng(10_000 + seed)
    acc1 = float(np.mean([int(np.argmax(net.step(x, -1, learn=False) + 1e-3 * rng.random(2))) == t
                          for x, t in (task_sample("par2", te) for _ in range(1000))]))
    pats = [np.array([a, b, 1 - a, 1 - b], np.float32) for a in (0, 1) for b in (0, 1)]
    ok = []
    for x in pats:
        tot = sum(net.step(x, -1, learn=False) for _ in range(reps))
        ok.append(int(np.argmax(tot)) == int(x[0] + x[1]) % 2)
    # diagnóstico de la meseta: distribución del tamaño de ráfaga en la oculta con enseñanza
    net.record(True)
    bs, ev = [], []
    for _ in range(100):
        x, t = task_sample("par2", te)
        net.step(x, t, learn=False)
        e, b = net.rec["e"][1], net.rec["b"][1]
        bs.append(b[e > 0]); ev.append(e.sum(0))
    net.record(False)
    bs = np.concatenate(bs) if bs else np.zeros(0)
    ev = np.array(ev)
    return dict(model=model, seed=seed, kw=kw, H=H_xor, n_it=n_it, acc_1presentacion=acc1,
                acc_20presentaciones=float(np.mean(ok)), resuelto_20=bool(all(ok)),
                rafaga_media=float(bs.mean()) if bs.size else None,
                rafaga_frac_llena=float(np.mean(bs >= 0.999)) if bs.size else None,
                rafaga_frac_cero=float(np.mean(bs <= 1e-6)) if bs.size else None,
                eventos_por_oculta=ev.mean(0).round(3).tolist(),
                ocultas_mudas=int(np.sum(ev.mean(0) < 0.05)))


def par_run(model, seed, kw, nb=3, H_par=4, n_it=50_000, reps=20):
    """Paridad de nb bits con H_par unidades: evaluación con cada uno de los 2^nb patrones
    presentado `reps` veces (se suman los eventos de salida por clase)."""
    from bioelastic.dendritas import DendriticNet, Params
    from exp_dendritas import OUT_PER_CLASS, task_sample
    rng = np.random.default_rng(seed)
    p = Params(**dict(dict(SIN_MESETA, rate_in=0.3), **kw))
    net = DendriticNet([2 * nb, H_par, 2 * OUT_PER_CLASS], 2, p, seed=seed, reservoir=(model == "spk_res"))
    task = f"par{nb}"
    for _ in range(n_it):
        x, t = task_sample(task, rng); net.step(x, t)
    bits = np.array([[(i >> k) & 1 for k in range(nb)] for i in range(2 ** nb)], np.float32)
    ok = []
    for b in bits:
        x = np.concatenate([b, 1 - b])
        tot = sum(net.step(x, -1, learn=False) for _ in range(reps))
        ok.append(int(np.argmax(tot)) == int(b.sum()) % 2)
    return dict(model=model, seed=seed, kw=kw, nb=nb, H=H_par, n_it=n_it, reps=reps,
                acc=float(np.mean(ok)), resuelto=bool(all(ok)))


# Superficie de sensibilidad de la etapa 1 (criterios en criterios_etapa1_superficie.json)
SUP_DEFAULT = dict(eta=5e-4, eta_out=5e-4, T=100, graded=3, gnorm=1, eta_ip=1e-3, eta_pv=0.1)


def superficie_puntos():
    """(kw, semillas, modelo) de cada punto. Los puntos x0.5 y x2 de cada parámetro van con 5
    semillas; el resto, con 3."""
    pts = []
    def add(kw, n, model="spk"):
        pts.append((dict(SUP_DEFAULT, **kw), list(range(n)), model))
    for eta in (1.25e-4, 2.5e-4, 5e-4, 1e-3, 2e-3):
        for alpha in (0.5, 1.0, 2.0):
            borde = (alpha == 1.0 and eta in (2.5e-4, 1e-3)) or (eta == 5e-4 and alpha in (0.5, 2.0))
            if eta == 5e-4 and alpha == 1.0:
                add({}, 5)
            else:
                kw = {"eta": eta}
                if alpha != 1.0:
                    kw["alpha"] = alpha
                add(kw, 5 if borde else 3)
    for T in (50, 200):
        add({"T": T}, 5); add({"T": T}, 5, "spk_res")
    for k, base in (("eta_s", 1e-3), ("eta_a", 1e-3), ("eta_ip", 1e-3), ("eta_pv", 0.1)):
        lejos = (0.1, 10.0) if k in ("eta_s", "eta_a") else (0.25, 4.0)
        for f in (0.5, 2.0):
            add({k: float(f"{base * f:.6g}")}, 5)
        for f in lejos:
            add({k: float(f"{base * f:.6g}")}, 3)
    return pts


def resumen(data, kw_spk, kw_base):
    """Regla preinscrita de la etapa 2 para un conjunto de datos (results/dendritas/e2_*)."""
    import glob
    import json
    from exp_dendritas import OUT
    tag = lambda kw: "_".join(f"{k}{v}" for k, v in sorted(_kw(kw).items()))
    def L(m, t):
        R = {}
        for f in glob.glob(str(OUT / (f"e2_{data}_{m}" + (f"_{t}" if t else "") + "_s*.json"))):
            r = json.loads(Path(f).read_text()); R[r["seed"]] = r
        return R
    spk, res, base, hebb = L("spk", tag(kw_spk)), L("spk_res", tag(kw_spk)), L("spk", tag(kw_base)), L("hebb", "")
    seeds = sorted(set(spk) & set(res) & set(hebb) & set(base))
    def arr(R, k):
        return np.array([R[s][k] for s in seeds], float)
    def ci(d):
        from scipy import stats
        m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
        h = se * stats.t.ppf(0.975, len(d) - 1)
        return [float(m - h), float(m + h)]
    out = dict(data=data, seeds=seeds)
    for name, R in (("spk", spk), ("spk_res", res), ("spk_base", base), ("hebb", hebb)):
        out[name] = {k: [float(np.mean(arr(R, k))), float(np.std(arr(R, k), ddof=1))]
                     for k in ("probe", "probe_noise", "dim") }
        if name != "hebb":
            for k in ("val_acc", "spikes_per_inference", "rate_drift"):
                out[name][k] = [float(np.mean(arr(R, k))), float(np.std(arr(R, k), ddof=1))]
    d_res = arr(spk, "probe") - arr(res, "probe"); d_hebb = arr(spk, "probe") - arr(hebb, "probe")
    d_base = arr(spk, "probe") - arr(base, "probe")
    cost = float(np.mean(arr(spk, "spikes_per_inference")) / np.mean(arr(base, "spikes_per_inference")))
    out["dif_vs_res"] = dict(media=float(d_res.mean()), ic95=ci(d_res), gana_en=int((d_res > 0).sum()))
    out["dif_vs_hebb"] = dict(media=float(d_hebb.mean()), ic95=ci(d_hebb), gana_en=int((d_hebb > 0).sum()))
    out["dif_vs_base"] = dict(media=float(d_base.mean()), ic95=ci(d_base), gana_en=int((d_base > 0).sum()))
    out["costo_vs_base"] = cost
    out["cumple"] = bool(len(seeds) == 10 and (d_res > 0).all() and ci(d_res)[0] > 0 and (d_hebb > 0).all() and cost <= 2.0)
    (OUT / f"resumen_etapa2_{data}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def deriva_run(data, seed, kw, every=5000):
    """Diagnóstico de la deriva de tasa: cada `every` ejemplos, tasa media de la oculta, fracción
    de ráfagas, media de W, sesgo intrínseco, peso PV y SST tónica."""
    from bioelastic.dendritas import DendriticNet, Params
    X, y = load(data)
    order = np.random.default_rng(seed).permutation(len(X) - 5000)
    net = DendriticNet([X.shape[1], H, 100], 10, Params(**dict(SIN_MESETA, **kw)), seed=seed)
    tr, E, B = [], [], []
    for n, i in enumerate(order):
        net.step(X[i], int(y[i]))
        E.append(net.cnt_e[1].mean()); B.append(net.cnt_b[1].sum() / max(net.cnt_e[1].sum(), 1))
        if (n + 1) % every == 0:
            tr.append(dict(n=n + 1, rate=float(np.mean(E[-every:])), burst_frac=float(np.mean(B[-every:])),
                           W_mean=float(net.W[1].mean()), W_rms=float(np.sqrt((net.W[1] ** 2).mean())),
                           bias=float(net.bias[1].mean()), wpv=float(net.wpv[1].mean()),
                           abias=float(net.abias[1].mean()), avar=float(net.avar[1].mean())))
    return dict(data=data, seed=seed, kw=kw, traza=tr)



def superficie_resumen():
    """Tabla de la superficie de la etapa 1 y veredicto del criterio de salida."""
    import json
    from scipy import stats
    from exp_dendritas import OUT
    tag = lambda kw: "_".join(f"{k}{v}" for k, v in sorted(_kw(",".join(f"{k}={v}" for k, v in kw.items())).items()))
    def load_(m, kw, seeds):
        out = {}
        for s in seeds:
            f = OUT / f"e2_fashion_{m}_{tag(kw)}_s{s}.json"
            if f.exists():
                out[s] = json.loads(f.read_text())
        return out
    rows = []
    for kw, ss, m in superficie_puntos():
        if m != "spk":
            continue
        a = load_("spk", kw, ss)
        res_kw = dict(SUP_DEFAULT, T=kw["T"])
        r = load_("spk_res", res_kw, ss)
        S = sorted(set(a) & set(r))
        if len(S) < 2:
            rows.append(dict(kw={k: v for k, v in kw.items() if SUP_DEFAULT.get(k) != v}, n=len(S))); continue
        d = np.array([a[s]["probe"] - r[s]["probe"] for s in S])
        h = d.std(ddof=1) / np.sqrt(len(S)) * stats.t.ppf(0.975, len(S) - 1)
        dr = [a[s]["rate_drift"] for s in S]
        ok = bool((d > 0).all() and d.mean() - h > 0 and all(0.9 <= x <= 1.1 for x in dr))
        rows.append(dict(kw={k: v for k, v in kw.items() if SUP_DEFAULT.get(k) != v}, n=len(S),
                         sonda=float(np.mean([a[s]["probe"] for s in S])), dif=float(d.mean()),
                         ic95=[float(d.mean() - h), float(d.mean() + h)], gana=int((d > 0).sum()),
                         razon=[float(min(dr)), float(max(dr))],
                         spikes=float(np.mean([a[s]["spikes_per_inference"] for s in S])), cumple=ok))
    # criterio de salida: x0.5 y x2 de cada parámetro
    borde = {"eta": (2.5e-4, 1e-3), "alpha": (0.5, 2.0), "T": (50, 200), "eta_s": (5e-4, 2e-3),
             "eta_a": (5e-4, 2e-3), "eta_ip": (5e-4, 2e-3), "eta_pv": (0.05, 0.2)}
    veredicto = {}
    for k, vals in borde.items():
        sel = [r_ for r_ in rows if set(r_["kw"]) == {k} and r_["kw"][k] in vals]
        veredicto[k] = dict(puntos=len(sel), cumplen=sum(bool(r_.get("cumple")) for r_ in sel))
    salida = all(v["puntos"] == 2 and v["cumplen"] == 2 for v in veredicto.values())
    out = dict(filas=rows, borde=veredicto, cumple_salida=salida)
    (OUT / "resumen_etapa1_superficie.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


E3_BASE = dict(eta=5e-4, eta_out=5e-4, T=100)              # default de H3d (meseta 3, gnorm, x10)
E3_HIST = dict(direct=0)          # H3d y antes: relevo capa por capa (fuera del nombre de la caché); H-a: --kw direct=1
E3_H3C = dict(E3_BASE, plin=1, pb=0.5, alpha=0.25)         # H3c (plin borrado del núcleo al fallar: sólo nombra la caché)


def e3_evo(k):
    """Regla de la búsqueda evolutiva traducida al núcleo de spikes (criterios_etapa3_evo_spikes.json).
    La regla falló (resumen_etapa3_evo_spikes.json) y th_b, th_u, th_h, th_thr, ltd y sst_g se borraron
    del núcleo: esta función sólo documenta la traducción y nombra la caché de las corridas registradas.
    el genoma elegido en veredicto_evo_reevaluacion.json, con eta relativo al default de cada modelo
    (eta_spk = 5e-4 x 10^(log10_eta + 2)). k es el punto de la grilla de calibración: 1 traducción;
    2 eta del default de spikes; 3 pb del default de spikes; 4 ambos. 5 a 8: los mismos con la SST
    de las ocultas regulando g (sst_g 1; enmienda de los criterios). 9 a 11: ablaciones
    descriptivas con eta y pb traducidos: 9 sin hebbiano ni LTD; 10 sin apical; 11 sólo los
    parámetros globales con la regla de ráfagas."""
    import json
    from exp_dendritas import OUT
    v = json.loads((OUT / "veredicto_evo_reevaluacion.json").read_text())
    g = next(f for f in v["filas"] if f["id"] == v["elegida"])["genoma"]
    j = (k - 1) % 4 + 1 if k <= 8 else 1
    eta = 5e-4 * 10 ** (g["log10_eta"] + 2) if j in (1, 3) else 5e-4
    pb = g["pb"] if j in (1, 2) else 0.3
    d = dict(th_b=g["th_b"], th_u=g["th_u"], th_h=g["th_h"], th_thr=g["th_thr"], ltd=g["lam"],
             alpha=g["alpha"], pb=pb, eta=eta, eta_out=eta, T=100)
    if k > 4:
        d["sst_g"] = 1
    if k == 9:                              # ablaciones descriptivas (calibración fallida)
        d.update(th_h=0.0, ltd=0.0)
    elif k == 10:
        d.update(th_u=0.0)
    elif k == 11:
        d.update(th_b=1.0, th_u=0.0, th_h=0.0, ltd=0.0)
    return d


def local_masks(depth, wide=False):
    """Máscaras de la red local de 3 capas de la etapa 3 (las mismas capas que LOCAL_SPECS de
    exp_dendritas4: 784, 576 y 256 neuronas), en el orden posición x canal de grid_layer.
    wide: una capa de 7 x 7 x 33 = 1 617 neuronas (las mismas neuronas que las 3 capas)."""
    from bioelastic.dendritas.local import grid_layer
    from exp_dendritas4 import LOCAL_SPECS, LOCAL_WIDE_C
    out, hw, c = [], (32, 32), 1
    for patch, stride, C in ([(8, 4, LOCAL_WIDE_C)] if wide else LOCAL_SPECS[:depth]):
        idx, hw2 = grid_layer(hw, c, patch, stride, C)
        mk = np.zeros((hw[0] * hw[1] * c, len(idx)), bool)
        for v, row in enumerate(idx):
            mk[row, v] = True
        out.append(mk); hw, c = hw2, C
    return out


ADELANTE = [(100, 1, 0.0), (200, 1, 0.0), (400, 1, 0.0), (100, 1, 0.02), (100, 4, 0.02)]   # (T, pop, ruido)
ESTADO = ("W", "Y", "S", "bias", "wpv", "abias", "avar")
PESOS = ROOT / "results" / "dendritas" / "pesos"      # fuera de git (binarios)


def guardar_estado(net, path):
    """Pesos (por unidad) y estado homeostático (por neurona) de una DendriticNet."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{f"{k}_{l}": a for k in ESTADO for l, a in enumerate(getattr(net, k)) if a is not None})


def adelante_run(model, depth, seed, T, pop, noise):
    """Diagnóstico del código hacia adelante: la red guardada al final del aprendizaje de H3d
    (pesos por unidad; estado por neurona repetido en cada neurona del ensamble), evaluada sin
    plasticidad con otra duración T, otro ensamble y otro ruido de membrana. Sonda ridge por capa
    (N_PROBE del flujo, 5 000 de validación) y spikes por inferencia."""
    from bioelastic.dendritas import DendriticNet, Params
    from exp_dendritas4 import load as load4
    X, y, Xva, yva = load4("cifar_gris")
    f = PESOS / f"e3d_{model}_d{depth}_s{seed}.npz"
    if not f.exists():
        etapa3_run(model, depth, seed, dict(E3_BASE), views=2, solo_entrenar=True)
    z = np.load(f)
    masks = local_masks(depth, wide=(model == "wide"))
    sizes = [1024] + [m.shape[1] for m in masks] + [100]
    net = DendriticNet(sizes, 10, Params(**dict(E3_HIST, **dict(E3_BASE, T=T, pop=pop, noise=noise))), seed=seed,
                       reservoir=True, conn=masks + [None])
    for k in ESTADO:
        for l, a in enumerate(getattr(net, k)):
            if a is None or f"{k}_{l}" not in z:
                continue
            v = z[f"{k}_{l}"]
            a[...] = v if v.shape == a.shape else np.repeat(v, a.size // v.size)
    def codes(x):
        net.step(x.ravel(), -1, learn=False)
        return [net.unit_counts(l)[0] for l in range(1, depth + 1)], net.spikes()
    tr = np.arange(N_PROBE)
    Ztr = [np.array(c) for c in zip(*[codes(X[i])[0] for i in tr])]
    Zv, sp = [], []
    for x in Xva:
        c, s_ = codes(x); Zv.append(c); sp.append(s_)
    Zva = [np.array(c) for c in zip(*Zv)]
    return dict(model=model, depth=depth, seed=seed, T=T, pop=pop, noise=noise,
                probe=[ridge_dense(a, y[tr], b, yva) for a, b in zip(Ztr, Zva)],
                spikes_per_inference=float(np.mean(sp)), dim=[part_ratio(c) for c in Zva])


def ruido_rafagas(net, xs, reps=10):
    """Ruido de muestreo de las ráfagas por capa oculta: cada imagen se presenta `reps` veces sin
    aprendizaje. Por neurona (promedio del ensamble) y presentación, d = (B - pb E) / T.
    var_muestreo: varianza de d entre repeticiones de la misma imagen (ruido de muestreo);
    var_entre_imagenes: varianza entre imágenes de la media de d por imagen; fraccion: B / E media."""
    p, L = net.p, net.L
    D = [[] for _ in range(L + 1)]; FB = [[0.0, 0.0] for _ in range(L + 1)]
    for x in xs:
        R_ = [[] for _ in range(L + 1)]
        for _ in range(reps):
            net.step(x, -1, learn=False)
            for l in range(1, L):
                e, b = net.unit_counts(l); m = net.m[l]
                R_[l].append((b / m - p.pb * e / m) / p.T)
                FB[l][0] += float(b.sum()); FB[l][1] += float(e.sum())
        for l in range(1, L):
            D[l].append(np.array(R_[l]))                    # (reps, unidades)
    out = []
    for l in range(1, L):
        A = np.array(D[l])                                  # (imágenes, reps, unidades)
        vm = float(A.var(1, ddof=1).mean()); vs = float(A.mean(1).var(0, ddof=1).mean())
        out.append(dict(var_muestreo=vm, var_entre_imagenes=vs, razon_entre_muestreo=vs / max(vm, 1e-30),
                        fraccion=FB[l][0] / max(FB[l][1], 1.0)))
    return out


def etapa3_run(model, depth, seed, kw, n_img=10_000, passes=10, views=1, solo_entrenar=False):
    """Red de spikes local sobre CIFAR en grises, el mismo flujo que la calibración en tasas con
    una vista (exp_dendritas4 local, views=1). model: spk (aprende) | res (sólo la salida).
    Sonda ridge por capa, correlación de crédito por capa, spikes por inferencia y deriva de tasa
    por capa (último 10 % / primer 10 % del flujo)."""
    from bioelastic.dendritas import DendriticNet, Params
    from exp_dendritas import credit_signal
    from exp_dendritas4 import load as load4, stream
    X, y, Xva, yva = load4("cifar_gris")
    masks = local_masks(depth, wide=(model == "wide"))
    sizes = [1024] + [m.shape[1] for m in masks] + [100]
    evo = int(kw["evo"]) if "evo" in kw else 0
    if evo:
        kw = dict(e3_evo(evo), **{k: v for k, v in kw.items() if k not in ("evo", "T")})
    net = DendriticNet(sizes, 10, Params(**dict(E3_HIST, **kw)), seed=seed, reservoir=(model in ("res", "wide")),
                       conn=masks + [None])
    rng = np.random.default_rng(seed)
    n_tot = n_img * passes * views; win = n_tot // 10
    first = np.zeros(depth); last = np.zeros(depth)
    t0 = time.time()
    k = 0
    for i, v1, v2 in stream(X, n_img, passes, rng):
        for v in ((v1, v2) if views == 2 else (v1,)):
            net.step(v.ravel(), int(y[i]))
            if k < win or k >= n_tot - win:
                r = np.array([net.cnt_e[l].mean() for l in range(1, depth + 1)])
                if k < win:
                    first += r
                else:
                    last += r
            k += 1
    t_train = time.time() - t0
    if views == 2:                       # estado al final del aprendizaje, para el diagnóstico hacia adelante
        guardar_estado(net, PESOS / f"e3d_{model}_d{depth}{'_dir' if kw.get('direct') else ''}{f'_evo{evo}' if evo else ''}_s{seed}.npz")
    if solo_entrenar:
        return None
    credito = credit_signal(net, Xva[:300].reshape(300, -1), yva[:300])
    ruido = ruido_rafagas(net, Xva[:50].reshape(50, -1)) if views == 2 else None
    def codes(x):
        out = net.step(x.ravel(), -1, learn=False)
        return out, [net.unit_counts(l)[0] for l in range(1, depth + 1)], net.spikes()
    tr = np.arange(N_PROBE)
    Ztr = [np.array(z) for z in zip(*[codes(X[i])[1] for i in tr])]
    preds, sp, Zv = [], [], []
    for j, x in enumerate(Xva):
        o, z, s_ = codes(x)
        preds.append(int(np.argmax(o + 1e-3 * np.random.default_rng(j).random(10)))); sp.append(s_); Zv.append(z)
    Zva = [np.array(z) for z in zip(*Zv)]
    return dict(model=model, depth=depth, seed=seed, kw=kw, evo=evo, n_img=n_img, passes=passes,
                neurons=sizes[1:-1], synapses=[int(m.sum()) for m in masks],
                probe=[ridge_dense(a, y[tr], b, yva) for a, b in zip(Ztr, Zva)],
                credito=credito, ruido_rafagas=ruido, views=views, val_acc=float(np.mean(np.array(preds) == yva)),
                spikes_per_inference=float(np.mean(sp)),
                rate_drift=(last / np.maximum(first, 1e-9)).tolist(),
                dim=[part_ratio(z) for z in Zva], seconds=round(t_train, 1))


def etapa3_resumen():
    """Veredicto de H3c en spikes contra criterios_etapa3_spikes.json."""
    import json
    from scipy import stats
    from exp_dendritas import OUT
    def L(m, d, kw):
        t = "_".join(f"{k}{v}" for k, v in sorted(kw.items()))
        out = {}
        for s in range(5):
            f = OUT / f"e3spk_{m}_d{d}_{t}_s{s}.json"
            if f.exists():
                out[s] = json.loads(f.read_text())
        return out
    def par(a, b, key=lambda r: r["probe"][-1]):
        S = sorted(set(a) & set(b))
        if len(S) < 2:
            return dict(n=len(S))
        d = np.array([key(a[s]) - key(b[s]) for s in S]) * 100
        h = d.std(ddof=1) / np.sqrt(len(S)) * stats.t.ppf(0.975, len(S) - 1)
        return dict(n=len(S), dif=float(d.mean()), ic95=[float(d.mean() - h), float(d.mean() + h)],
                    gana=int((d > 0).sum()))
    spk, res, d1 = L("spk", 3, E3_H3C), L("res", 3, E3_H3C), L("spk", 1, E3_H3C)
    wide, base = L("wide", 1, E3_H3C), L("base", 3, E3_BASE)
    med = lambda R, f: [float(np.mean([f(r) for r in R.values()]))] if R else None
    out = dict(n=dict(spk=len(spk), res=len(res), spk_d1=len(d1), wide=len(wide), base=len(base)),
               sonda_capa3=dict(spk=med(spk, lambda r: r["probe"][-1] * 100), res=med(res, lambda r: r["probe"][-1] * 100),
                                spk_d1=med(d1, lambda r: r["probe"][-1] * 100), wide=med(wide, lambda r: r["probe"][-1] * 100),
                                base=med(base, lambda r: r["probe"][-1] * 100)),
               sonda_por_capa=dict(spk=np.mean([r["probe"] for r in spk.values()], 0).round(4).tolist() if spk else None,
                                   res=np.mean([r["probe"] for r in res.values()], 0).round(4).tolist() if res else None))
    c1 = par(spk, res); out["1_profundidad"] = dict(c1, cumple=bool(c1.get("n") == 5 and c1["ic95"][0] > 0 and c1["gana"] == 5))
    if spk:
        C = np.array([r["credito"][:3] for r in spk.values()])
        h = C.std(0, ddof=1) / np.sqrt(len(C)) * stats.t.ppf(0.975, len(C) - 1) if len(C) > 1 else np.full(3, np.inf)
        out["2_credito"] = dict(media=C.mean(0).round(4).tolist(), ic95_inf=(C.mean(0) - h).round(4).tolist(),
                                res=np.mean([r["credito"][:3] for r in res.values()], 0).round(4).tolist() if res else None,
                                cumple=bool(len(C) == 5 and ((C.mean(0) - h) > 0).all()))
        S = sorted(set(spk) & set(base))
        if S:
            a = np.mean([spk[s]["spikes_per_inference"] for s in S]); b = np.mean([base[s]["spikes_per_inference"] for s in S])
            out["3_costo"] = dict(spk=float(a), base=float(b), razon=float(a / b), cumple=bool(a <= 2 * b))
        dr = np.array([r["rate_drift"] for r in spk.values()])
        out["4_estabilidad"] = dict(min=float(dr.min()), max=float(dr.max()),
                                    cumple=bool(len(dr) == 5 and ((dr >= 0.9) & (dr <= 1.1)).all()))
    out["descriptivo"] = dict(spk3_menos_spk1=par(spk, d1), spk3_menos_wide=par(spk, wide), spk3_menos_base3=par(spk, base))
    out["cumple"] = all(out.get(k, {}).get("cumple") for k in ("1_profundidad", "2_credito", "3_costo", "4_estabilidad"))
    (OUT / "resumen_etapa3_spikes.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def h3d_resumen():
    """Veredicto de H3d contra criterios_etapa3_h3d.json."""
    import glob
    import json
    from scipy import stats
    from exp_dendritas import OUT
    t = "_".join(f"{k}{v}" for k, v in sorted(E3_BASE.items())) + "_v2"
    def L(m, d):
        return {s: json.loads((OUT / f"e3spk_{m}_d{d}_{t}_s{s}.json").read_text())
                for s in range(5) if (OUT / f"e3spk_{m}_d{d}_{t}_s{s}.json").exists()}
    def ic(d):
        h = d.std(ddof=1) / np.sqrt(len(d)) * stats.t.ppf(0.975, len(d) - 1) if len(d) > 1 else np.inf
        return [float(d.mean() - h), float(d.mean() + h)]
    def par(a, b):
        S = sorted(set(a) & set(b))
        if len(S) < 2:
            return dict(n=len(S))
        d = np.array([a[s]["probe"][-1] - b[s]["probe"][-1] for s in S]) * 100
        return dict(n=len(S), dif=float(d.mean()), ic95=ic(d), gana=int((d > 0).sum()))
    spk, d1, res, wide = L("spk", 3), L("spk", 1), L("res", 3), L("wide", 1)
    top = lambda R: np.array([r["probe"][-1] for r in R.values()]) * 100
    ms = lambda R: [float(top(R).mean()), float(top(R).std(ddof=1))] if len(R) > 1 else None
    out = dict(n=dict(spk=len(spk), spk_d1=len(d1), res=len(res), wide=len(wide)),
               sonda_arriba=dict(spk=ms(spk), spk_d1=ms(d1), res=ms(res), wide=ms(wide)),
               sonda_por_capa=dict(spk=np.mean([r["probe"] for r in spk.values()], 0).round(4).tolist() if spk else None,
                                   res=np.mean([r["probe"] for r in res.values()], 0).round(4).tolist() if res else None),
               spikes=dict((k, float(np.mean([r["spikes_per_inference"] for r in R.values()])) if R else None)
                           for k, R in (("spk", spk), ("spk_d1", d1), ("res", res), ("wide", wide))))
    c1 = par(spk, res); out["1_contra_reservorio"] = dict(c1, cumple=bool(c1.get("n") == 5 and c1["ic95"][0] > 0 and c1["gana"] == 5))
    if len(spk) > 1:
        C = np.array([r["credito"][:3] for r in spk.values()])
        lo = [ic(C[:, j])[0] for j in range(3)]
        out["2_credito"] = dict(media=C.mean(0).round(4).tolist(), ic95_inf=np.round(lo, 4).tolist(),
                                cumple=bool(len(C) == 5 and min(lo) > 0))
        out["3_costo"] = dict(razon=1.0, cumple=True)
        dr = np.array([r["rate_drift"] for r in spk.values()])
        out["4_estabilidad"] = dict(min=float(dr.min()), max=float(dr.max()),
                                    cumple=bool(len(dr) == 5 and ((dr >= 0.9) & (dr <= 1.1)).all()))
        S = sorted(set(spk) & set(d1))
        if len(S) > 1:
            d = np.array([spk[s]["probe"][-1] - d1[s]["probe"][-1] for s in S]) * 100
            umbral = 3 * max(top(spk).std(ddof=1), top(d1).std(ddof=1))
            out["5_entrada_etapa4"] = dict(n=len(S), dif=float(d.mean()), ic95=ic(d), umbral=float(umbral),
                                           gana=int((d > 0).sum()),
                                           cumple=bool(len(S) == 5 and d.mean() > umbral and (d > 0).all()))
        rr = [r["ruido_rafagas"] for r in spk.values() if r.get("ruido_rafagas")]
        if rr:
            out["ruido_rafagas_3capas"] = {k: np.mean([[c[k] for c in x] for x in rr], 0).tolist()
                                           for k in ("var_muestreo", "var_entre_imagenes", "razon_entre_muestreo", "fraccion")}
        r1 = [r["ruido_rafagas"] for r in d1.values() if r.get("ruido_rafagas")]
        if r1:
            out["ruido_rafagas_1capa"] = {k: np.mean([[c[k] for c in x] for x in r1], 0).tolist()
                                          for k in ("var_muestreo", "var_entre_imagenes", "razon_entre_muestreo", "fraccion")}
            out["credito_1capa"] = np.mean([r["credito"][0] for r in d1.values()]).round(4).tolist()
    out["descriptivo"] = dict(contra_ancho=par(spk, wide))
    ref = {}
    for m, d in (("fa", 1), ("fa", 3), ("bp", 1), ("bp", 3), ("res", 3), ("wide", 1)):
        fs = sorted(glob.glob(str(OUT / f"f4loc_cifar_gris_{m}_d{d}_n10000_p10_s*.json")) +
                    glob.glob(str(OUT / f"f4loc_cifar_gris_{m}_d{d}_n10000_p10_eta0.01_s*.json")))
        if fs:
            ref[f"{m}_d{d}"] = float(np.mean([json.loads(open(f).read())["probe"][-1] for f in fs]) * 100)
    out["referencia_tasas"] = ref
    out["cumple"] = all(out.get(k, {}).get("cumple") for k in
                        ("1_contra_reservorio", "2_credito", "3_costo", "4_estabilidad", "5_entrada_etapa4"))
    (OUT / "resumen_etapa3_h3d.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def causa_a_resumen():
    """Medición descriptiva (a) de criterios_etapa3_causa_a.json: dimensión por capa en spikes y en
    tasas, coseno entre Y[l] y W[l+1]^T al inicio y al final, y descomposición de la pérdida."""
    import glob
    import json
    from bioelastic.dendritas import DendriticNet, Params
    from exp_dendritas import OUT
    t = "_".join(f"{k}{v}" for k, v in sorted(E3_BASE.items())) + "_v2"
    def dims(pat):
        R = [json.load(open(f)) for f in sorted(glob.glob(str(OUT / pat)))]
        return (np.mean([r["dim"] for r in R], 0).round(2).tolist(), len(R)) if R else None
    out = {"dimension": {
        "spikes_H3d_1capa": dims(f"e3spk_spk_d1_{t}_s*.json"), "spikes_H3d_3capas": dims(f"e3spk_spk_d3_{t}_s*.json"),
        "spikes_reservorio_3capas": dims(f"e3spk_res_d3_{t}_s*.json"),
        **{f"tasas_{m}_{d}capa": dims(f"f4loc_cifar_gris_{m}_d{d}_n10000_p10{'_eta0.01' if m != 'res' else ''}_s*.json")
           for m in ("fa", "bp", "res") for d in (1, 3)}}}
    masks = local_masks(3); sizes = [1024, 784, 576, 256, 100]
    al = {}
    for s in (3, 4):
        f = PESOS / f"e3d_spk_d3_s{s}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        net0 = DendriticNet(sizes, 10, Params(**dict(E3_HIST, **E3_BASE)), seed=s, conn=masks + [None])
        row = []
        for l in (1, 2, 3):
            Y = z[f"Y_{l}"]                         # U[l+1] x U[l]
            mk = np.ones_like(Y, bool) if l == 3 else masks[l].T
            cos = lambda W: float(np.sum(Y[mk] * W.T[mk]) / (np.linalg.norm(Y[mk]) * np.linalg.norm(W.T[mk]) + 1e-12))
            row.append(dict(capa=l, inicio=round(cos(net0.W[l + 1]), 4), final=round(cos(z[f"W_{l + 1}"]), 4)))
        al[f"s{s}"] = row
    if not al:      # estado de H3d sobrescrito por H-a antes de separar los nombres: queda el medido
        al = json.loads((OUT / "resumen_etapa3_causa_a.json").read_text())["alineamiento_Y_W"]
    out["alineamiento_Y_W"] = al
    H = json.load(open(OUT / "resumen_etapa3_h3d.json"))
    out["descomposicion"] = dict(una_capa=H["sonda_arriba"]["spk_d1"][0], capa1_de_3=H["sonda_por_capa"]["spk"][0] * 100,
                                 capa3_de_3=H["sonda_por_capa"]["spk"][2] * 100)
    json.dump(out, open(OUT / "resumen_etapa3_causa_a.json", "w"), indent=1, ensure_ascii=False)
    return out


def adelante_resumen():
    """Veredicto del diagnóstico hacia adelante (criterios_etapa3_adelante.json)."""
    import json
    from exp_dendritas import OUT
    tabla, regla = {}, {}
    for m, d in (("spk", 3), ("res", 3), ("spk", 1)):
        for s in (3, 4):
            fila = {}
            for T, pop, nz in ADELANTE:
                f = OUT / f"e3fw_{m}_d{d}_T{T}_pop{pop}_noise{nz}_s{s}.json"
                if f.exists():
                    fila[f"T{T}_pop{pop}_ruido{nz}"] = [round(x * 100, 2) for x in json.loads(f.read_text())["probe"]]
            tabla[f"{m}_d{d}_s{s}"] = fila
            if m == "spk" and d == 3 and "T100_pop1_ruido0.0" in fila and "T400_pop1_ruido0.0" in fila:
                a, b = fila["T100_pop1_ruido0.0"], fila["T400_pop1_ruido0.0"]
                regla[f"s{s}"] = dict(perdida_T100=round(a[0] - a[2], 2), perdida_T400=round(b[0] - b[2], 2),
                                      sube_capa3=round(b[2] - a[2], 2),
                                      cumple=bool(b[0] - b[2] <= 0.5 * (a[0] - a[2]) and b[2] - a[2] >= 1.8))
    out = dict(tabla=tabla, regla=regla,
               ruido_hacia_adelante_es_la_causa=bool(len(regla) == 2 and all(r["cumple"] for r in regla.values())))
    (OUT / "resumen_etapa3_adelante.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def causa_b_resumen():
    """Veredicto de H-a (retroalimentación directa) contra criterios_etapa3_causa_b.json."""
    import json
    from scipy import stats
    from exp_dendritas import OUT
    tb = "_".join(f"{k}{v}" for k, v in sorted(E3_BASE.items())) + "_v2"
    td = "_".join(f"{k}{v}" for k, v in sorted(dict(E3_BASE, direct=1.0).items())) + "_v2"
    L = lambda m, d, t: {s: json.loads((OUT / f"e3spk_{m}_d{d}_{t}_s{s}.json").read_text())
                         for s in range(5) if (OUT / f"e3spk_{m}_d{d}_{t}_s{s}.json").exists()}
    dr, h3, d1 = L("spk", 3, td), L("spk", 3, tb), L("spk", 1, tb)
    def par(a, b, ia=-1, ib=-1):
        S = sorted(set(a) & set(b))
        if len(S) < 2:
            return dict(n=len(S))
        d = np.array([a[s]["probe"][ia] - b[s]["probe"][ib] for s in S]) * 100
        h = d.std(ddof=1) / np.sqrt(len(S)) * stats.t.ppf(0.975, len(S) - 1)
        return dict(n=len(S), dif=float(d.mean()), ic95=[float(d.mean() - h), float(d.mean() + h)], gana=int((d > 0).sum()))
    out = dict(n=len(dr), sonda_por_capa=np.mean([r["probe"] for r in dr.values()], 0).round(4).tolist() if dr else None,
               credito=np.mean([r["credito"] for r in dr.values()], 0).round(4).tolist() if dr else None,
               dim=np.mean([r["dim"] for r in dr.values()], 0).round(2).tolist() if dr else None,
               ruido=({k: np.mean([[c[k] for c in r["ruido_rafagas"]] for r in dr.values()], 0).tolist()
                       for k in ("var_muestreo", "razon_entre_muestreo", "fraccion")} if dr else None))
    c1 = par(dr, h3); out["1_mejora"] = dict(c1, cumple=bool(c1.get("n") == 5 and c1["ic95"][0] > 0 and c1["gana"] == 5))
    c2 = par(dr, h3, 0, 0); out["2_capa_1"] = dict(c2, cumple=bool(c2.get("n") == 5 and c2["ic95"][0] > 0))
    if dr:
        D = np.array([r["rate_drift"] for r in dr.values()])
        out["3_estabilidad"] = dict(min=float(D.min()), max=float(D.max()), cumple=bool(len(D) == 5 and ((D >= 0.9) & (D <= 1.1)).all()))
        S = sorted(set(dr) & set(h3))
        rz = np.mean([dr[s]["spikes_per_inference"] for s in S]) / np.mean([h3[s]["spikes_per_inference"] for s in S])
        out["4_costo"] = dict(razon=float(rz), cumple=bool(rz <= 1.1))
    out["descriptivo"] = dict(tres_menos_una=par(dr, d1), capa1_menos_una=par(dr, d1, 0, -1))
    out["cumple"] = all(out.get(k, {}).get("cumple") for k in ("1_mejora", "3_estabilidad", "4_costo"))
    (OUT / "resumen_etapa3_causa_b.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def calib_lateral_resumen():
    """Calibración de H-b en las semillas piloto (criterios_etapa3_causa_c.json y su enmienda; la
    lateral se borró del núcleo tras la falla en calibración: lee sólo los resultados registrados):
    sonda, dimensión, deriva y fuerza media de la lateral por configuración; elección y corte."""
    import json
    from exp_dendritas import OUT
    def tag(kw):
        return "_".join(f"{k}{v}" for k, v in sorted(dict(E3_BASE, **kw).items())) + "_v2_n2000"
    def L(kw):
        return {s: json.loads((OUT / f"e3spk_spk_d3_{tag(kw)}_s{s}.json").read_text())
                for s in (100, 101) if (OUT / f"e3spk_spk_d3_{tag(kw)}_s{s}.json").exists()}
    fila = lambda R: dict(sonda={s: [round(x * 100, 2) for x in r["probe"]] for s, r in R.items()},
                          dim={s: [round(x, 1) for x in r["dim"]] for s, r in R.items()},
                          deriva={s: [round(x, 3) for x in r["rate_drift"]] for s, r in R.items()},
                          credito={s: [round(x, 3) for x in r["credito"][:3]] for s, r in R.items()},
                          lat_media={s: r.get("lat_media") for s, r in R.items()})
    base = L(dict(direct=1.0))
    out = dict(sin_lateral=fila(base), lateral={})
    cands = []
    for eta in (1e-05, 3e-05, 0.0001, 0.001):
        for rho in (0.5, 1.0):
            R = L(dict(direct=1.0, lat=1.0, eta_lat=eta, rho_lat=rho))
            out["lateral"][f"eta_lat{eta}_rho{rho}"] = dict(fila(R), n=len(R))
            if len(R) == 2 and all(0.9 <= x <= 1.1 for r in R.values() for x in r["rate_drift"]):
                cands.append((np.mean([r["probe"][-1] for r in R.values()]), eta, rho, R))
    if cands:
        m, eta, rho, R = max(cands, key=lambda c: c[0])
        debajo = all(R[s]["probe"][-1] < base[s]["probe"][-1] for s in (100, 101) if s in base)
        out["elegida"] = dict(eta_lat=eta, rho_lat=rho, sonda_capa3=float(m * 100),
                              sin_lateral_capa3=float(np.mean([r["probe"][-1] for r in base.values()]) * 100),
                              debajo_en_las_dos=bool(debajo and len(base) == 2),
                              control_li=np.mean([r["lat_media"] for r in R.values()], 0).tolist())
        out["corte"] = "falla en calibración: no se mide en 0 a 4" if out["elegida"]["debajo_en_las_dos"] else "se mide completo"
    (OUT / "resumen_etapa3_calib_lateral.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def evo_control_default(seed=100):
    """Control de la calibración de criterios_etapa3_evo_spikes.json: el default (con direct) en el
    flujo de calibración, re-corrido con el núcleo que tiene la regla nueva, tiene que dar los mismos
    números guardados antes (e3spk_spk_d3_*direct1.0*_v2_n2000)."""
    import json
    from exp_dendritas import OUT
    t = "_".join(f"{k}{v}" for k, v in sorted(dict(E3_BASE, direct=1.0).items())) + "_v2_n2000"
    ref = json.loads((OUT / f"e3spk_spk_d3_{t}_s{seed}.json").read_text())
    r = etapa3_run("spk", 3, seed, dict(E3_BASE, direct=1.0), n_img=2000, views=2)
    r = json.loads(json.dumps(r))
    claves = [k for k in ref if k not in ("seconds", "kw")]
    distintas = [k for k in claves if r.get(k) != ref[k]]
    out = dict(semilla=seed, archivo=f"e3spk_spk_d3_{t}_s{seed}.json", claves=claves, distintas=distintas,
               iguales=not distintas, sonda=r["probe"])
    (OUT / f"control_evo_default_s{seed}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out), flush=True)
    return out


def evo_calib_resumen():
    """Calibración piloto de criterios_etapa3_evo_spikes.json: sonda y deriva por punto de la grilla
    (evo 1 a 4) en las semillas 100 y 101 (2 000 x 10 x 2 vistas); elección y referencia del default."""
    import json
    from exp_dendritas import OUT
    def L(t):
        return {s: json.loads((OUT / f"e3spk_spk_d3_{t}_s{s}.json").read_text())
                for s in (100, 101) if (OUT / f"e3spk_spk_d3_{t}_s{s}.json").exists()}
    fila = lambda R: dict(n=len(R), sonda={s: [round(x * 100, 2) for x in r["probe"]] for s, r in R.items()},
                          capa3_media=float(np.mean([r["probe"][-1] for r in R.values()]) * 100) if R else None,
                          deriva={s: [round(x, 3) for x in r["rate_drift"]] for s, r in R.items()},
                          deriva_ok=bool(len(R) == 2 and all(0.9 <= x <= 1.1 for r in R.values() for x in r["rate_drift"])),
                          spikes={s: round(r["spikes_per_inference"]) for s, r in R.items()},
                          dim={s: [round(x, 1) for x in r["dim"]] for s, r in R.items()},
                          credito={s: [round(x, 3) for x in r["credito"][:3]] for s, r in R.items()})
    base = L("_".join(f"{k}{v}" for k, v in sorted(dict(E3_BASE, direct=1.0).items())) + "_v2_n2000")
    out = dict(default=fila(base), grilla={})
    for k in range(1, 9):
        g = e3_evo(k)
        out["grilla"][f"evo{k}"] = dict(fila(L(f"T100_direct1.0_evo{k}.0_v2_n2000")), eta=g["eta"], pb=g["pb"])
    ok = {k: v for k, v in out["grilla"].items() if v["deriva_ok"]}
    if len(ok) and all(v["n"] == 2 for v in out["grilla"].values()):
        tope = max(v["capa3_media"] for v in ok.values())
        out["elegida"] = min((k for k, v in ok.items() if tope - v["capa3_media"] <= 0.05), key=lambda k: int(k[3:]))
    elif all(v["n"] == 2 for v in out["grilla"].values()):
        out["elegida"] = None
        out["nota"] = "ninguna con deriva en [0.9, 1.1] en las dos semillas: falla en calibración (regla de corte de la enmienda)"
    c = OUT / "control_evo_default_s100.json"
    out["control_default"] = json.loads(c.read_text()) if c.exists() else None
    (OUT / "resumen_etapa3_evo_calibracion.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def evo_spikes_resumen():
    """Veredicto de criterios_etapa3_evo_spikes.json: la regla (punto elegido en la calibración) contra
    el default vigente, semillas 0 a 4, 3 y 1 capas."""
    import json
    from scipy import stats
    from exp_dendritas import OUT
    k = int(json.loads((OUT / "resumen_etapa3_evo_calibracion.json").read_text())["elegida"][3:])
    tb = "_".join(f"{a}{b}" for a, b in sorted(E3_BASE.items())) + "_v2"
    td = "_".join(f"{a}{b}" for a, b in sorted(dict(E3_BASE, direct=1.0).items())) + "_v2"
    te = f"T100_direct1.0_evo{k}.0_v2"
    L = lambda d, t: {s: json.loads((OUT / f"e3spk_spk_d{d}_{t}_s{s}.json").read_text())
                      for s in range(5) if (OUT / f"e3spk_spk_d{d}_{t}_s{s}.json").exists()}
    ev3, ev1, df3, df1 = L(3, te), L(1, te), L(3, td), L(1, tb)
    def ic(d):
        h = d.std(ddof=1) / np.sqrt(len(d)) * stats.t.ppf(0.975, len(d) - 1)
        return [float(d.mean() - h), float(d.mean() + h)]
    def par(a, b, ia=-1, ib=-1):
        S = sorted(set(a) & set(b))
        if len(S) < 2:
            return dict(n=len(S))
        d = np.array([a[s]["probe"][ia] - b[s]["probe"][ib] for s in S]) * 100
        return dict(n=len(S), dif=float(d.mean()), ic95=ic(d), gana=int((d > 0).sum()), por_semilla=d.round(2).tolist())
    top = lambda R: np.array([r["probe"][-1] for r in R.values()]) * 100
    ms = lambda R: [float(top(R).mean()), float(top(R).std(ddof=1))] if len(R) > 1 else None
    porcapa = lambda R: (np.mean([r["probe"] for r in R.values()], 0) * 100).round(2).tolist() if R else None
    out = dict(evo=k, regla=e3_evo(k), n=dict(evo_3=len(ev3), evo_1=len(ev1), default_3=len(df3), default_1=len(df1)),
               sonda_arriba=dict(evo_3=ms(ev3), evo_1=ms(ev1), default_3=ms(df3), default_1=ms(df1)),
               sonda_por_capa=dict(evo_3=porcapa(ev3), default_3=porcapa(df3)))
    c1 = par(ev3, df3)
    out["1_contra_default"] = dict(c1, cumple=bool(c1.get("n") == 5 and c1["ic95"][0] > 0 and c1["gana"] == 5))
    if ev3:
        D = np.array([r["rate_drift"] for r in ev3.values()])
        out["2_deriva"] = dict(min=float(D.min()), max=float(D.max()), por_semilla=D.round(3).tolist(),
                               cumple=bool(len(D) == 5 and ((D >= 0.9) & (D <= 1.1)).all()))
        S = sorted(set(ev3) & set(df3))
        rz = np.mean([ev3[s]["spikes_per_inference"] for s in S]) / np.mean([df3[s]["spikes_per_inference"] for s in S])
        out["3_costo"] = dict(razon=float(rz), cumple=bool(len(S) == 5 and rz <= 2.0))
    S = sorted(set(ev3) & set(ev1))
    if len(S) > 1:
        d = np.array([ev3[s]["probe"][-1] - ev1[s]["probe"][-1] for s in S]) * 100
        umbral = 3 * max(top(ev3).std(ddof=1), top(ev1).std(ddof=1))
        out["4_entrada_etapa4"] = dict(n=len(S), dif=float(d.mean()), ic95=ic(d), umbral=float(umbral),
                                       gana=int((d > 0).sum()), por_semilla=d.round(2).tolist(),
                                       cumple=bool(len(S) == 5 and d.mean() > umbral and (d > 0).all()))
    out["descriptivo"] = dict(
        una_capa_evo_menos_default=par(ev1, df1), capa1_evo_menos_default=par(ev3, df3, 0, 0),
        capa2_evo_menos_default=par(ev3, df3, 1, 1), brecha_default=par(df3, df1),
        credito=dict(evo_3=np.mean([r["credito"] for r in ev3.values()], 0).round(4).tolist() if ev3 else None,
                     default_3=np.mean([r["credito"] for r in df3.values()], 0).round(4).tolist() if df3 else None),
        dim=dict(evo_3=np.mean([r["dim"] for r in ev3.values()], 0).round(2).tolist() if ev3 else None,
                 default_3=np.mean([r["dim"] for r in df3.values()], 0).round(2).tolist() if df3 else None),
        spikes=dict((n_, float(np.mean([r["spikes_per_inference"] for r in R.values()])) if R else None)
                    for n_, R in (("evo_3", ev3), ("evo_1", ev1), ("default_3", df3), ("default_1", df1))),
        salida=dict(evo_3=float(np.mean([r["val_acc"] for r in ev3.values()])) if ev3 else None,
                    default_3=float(np.mean([r["val_acc"] for r in df3.values()])) if df3 else None))
    out["cumple"] = all(out.get(c, {}).get("cumple") for c in ("1_contra_default", "2_deriva", "3_costo", "4_entrada_etapa4"))
    (OUT / "resumen_etapa3_evo_spikes.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def evo_ablaciones_resumen():
    """Ablaciones descriptivas de la regla evolutiva en spikes (criterios_etapa3_evo_spikes.json):
    semillas piloto 100 y 101, 2 000 x 10 x 2 vistas, contra el default y evo 7 en el mismo flujo."""
    import json
    from exp_dendritas import OUT
    def L(t):
        return {s: json.loads((OUT / f"e3spk_spk_d3_{t}_s{s}.json").read_text())
                for s in (100, 101) if (OUT / f"e3spk_spk_d3_{t}_s{s}.json").exists()}
    def fila(R, nombre):
        if not R:
            return dict(nombre=nombre, n=0, corrida=False)
        m = lambda k, i=None: [round(float(np.mean([(r[k][i] if i is not None else r[k]) for r in R.values()])), 4)]
        return dict(nombre=nombre, n=len(R),
                    sonda=(np.mean([r["probe"] for r in R.values()], 0) * 100).round(2).tolist(),
                    sonda_capa3=[round(r["probe"][-1] * 100, 2) for r in R.values()],
                    deriva=[[round(x, 3) for x in r["rate_drift"]] for r in R.values()],
                    dim=np.mean([r["dim"] for r in R.values()], 0).round(1).tolist(),
                    credito=np.mean([r["credito"][:3] for r in R.values()], 0).round(3).tolist(),
                    salida=m("val_acc")[0], spikes=round(float(np.mean([r["spikes_per_inference"] for r in R.values()]))))
    t0 = "_".join(f"{k}{v}" for k, v in sorted(dict(E3_BASE, direct=1.0).items())) + "_v2_n2000"
    out = dict(default=fila(L(t0), "default"),
               evo7=fila(L("T100_direct1.0_evo7.0_v2_n2000"), "regla completa, SST sobre g, pb 0.30"),
               evo5=fila(L("T100_direct1.0_evo5.0_v2_n2000"), "regla completa, SST sobre g, pb traducido"),
               evo9=fila(L("T100_direct1.0_evo9.0_v2_n2000"), "ráfaga y apical (sin hebbiano ni LTD)"),
               evo10=fila(L("T100_direct1.0_evo10.0_v2_n2000"), "ráfaga, hebbiano con umbral y LTD (sin apical)"),
               evo11=fila(L("T100_direct1.0_evo11.0_v2_n2000"), "sólo pb, alpha y eta traducidos, regla de ráfagas"))
    (OUT / "resumen_etapa3_evo_ablaciones.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


if __name__ == "__main__":
    if sys.argv[1:2] == ["--control_evo"]:
        evo_control_default(int(sys.argv[2]) if len(sys.argv) > 2 else 100)
    else:
        main()
