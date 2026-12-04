"""Diagnóstico: por qué el almacén rápido le resta al sistema lento en Split-CIFAR-10.

Corre la red (c2, almacén de M episodios) por el flujo de Split-CIFAR-10 de
exp_split_cifar.py (mismo orden, mismos datos, split "val" por defecto) y guarda:

  en línea   por cada paso de enseñanza, antes de aprender: clase, decisión del lento,
             del rápido y del conjunto, y la probabilidad que cada uno le da a la clase
             (softmax a la temperatura de la red). Es lo que la red podría medir sola.
  al final   los potenciales del lento (Vs) y del rápido (Vq) de cada imagen de prueba.

Todo en results/diag_dos_sistemas/<clave>.npz; punto de control por tarea (.ckpt/).

  OMP_NUM_THREADS=1 nice -n 10 python experiments/diag_dos_sistemas.py run --mem 200 --seed 10
  python experiments/diag_dos_sistemas.py report --mem 200 --seed 10
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from common import RESULTS, ROOT
from exp_consolidation import _parts
from exp_split_cifar import TASKS, enc, get_data, load_ckpt, make, save_ckpt

OUT = RESULTS / "diag_dos_sistemas"
CKPT = ROOT / ".ckpt" / "diag_dos_sistemas"


def soft(V, T):
    e = np.exp((V - V.max()) / T)
    return e / e.sum()


def run(a):
    ds = "cifar10"
    spec = a.spec.format(mem=a.mem)
    key = f"{spec}_s{a.seed}_{a.split}{a.tag}".replace("+", "_").replace("=", "")
    out = OUT / f"{key}.npz"
    if out.exists():
        print("ya está:", out); return
    pools, evals = get_data(ds, a.split)
    tasks = TASKS[ds]
    rng = np.random.default_rng([a.seed, 555])
    cls = [c for t in tasks for c in t]
    _small = {int(c): rng.choice(len(evals[c]), min(100, len(evals[c])), replace=False) for c in cls}
    orders = []
    for t in tasks:
        items = np.array([(c, i) for c in t for i in range(len(pools[c]))], dtype=np.int64)
        orders.append(items[rng.permutation(len(items))])
    path = CKPT / f"{key}.pkl"
    state = load_ckpt(path)
    if state is None:
        state = dict(k=0, log=[], agent=make(spec, a.seed, ds), secs=0.0)
    agent = state["agent"]; net = agent.net
    T = net.temperature
    while state["k"] < len(tasks):
        k = state["k"]; t0 = time.time()
        rows = np.zeros((len(orders[k]), 7), dtype=np.float32)
        for n, (c, i) in enumerate(orders[k]):
            net.forward(enc(pools[int(c)][int(i)]))
            Vs, Vq = _parts(net)
            rows[n] = (k, c, np.argmax(Vs), np.argmax(Vq), net.pred,
                       soft(Vs, T)[c], soft(Vq, T)[c])
            net.teach(int(c))
        state["log"].append(rows)
        state["secs"] += time.time() - t0
        state["k"] = k + 1
        print(f"tarea {k + 1}: lento {np.mean(rows[:, 2] == rows[:, 1]):.3f} rápido "
              f"{np.mean(rows[:, 3] == rows[:, 1]):.3f} conjunto {np.mean(rows[:, 4] == rows[:, 1]):.3f} "
              f"(en línea) {state['secs']:.0f}s ganancias {getattr(net, 'gain', None)}", flush=True)
        save_ckpt(path, state)
    ys, VS, VQ = [], [], []
    for c in cls:
        for x in evals[c]:
            net.forward(enc(x))
            Vs, Vq = _parts(net)
            ys.append(c); VS.append(np.asarray(Vs, np.float32)); VQ.append(np.asarray(Vq, np.float32))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, log=np.concatenate(state["log"]), y=np.array(ys), Vs=np.stack(VS),
                        Vq=np.stack(VQ), T=T)
    path.unlink(missing_ok=True)
    print("guardado", out, flush=True)


def report(a):
    spec = a.spec.format(mem=a.mem)
    key = f"{spec}_s{a.seed}_{a.split}{a.tag}".replace("+", "_").replace("=", "")
    d = np.load(OUT / f"{key}.npz")
    y, Vs, Vq, T = d["y"], d["Vs"], d["Vq"], float(d["T"])
    ps, pq = np.argmax(Vs, 1), np.argmax(Vq, 1); pj = np.argmax(Vs + Vq, 1)
    print(f"final: lento {np.mean(ps == y):.3f} rápido {np.mean(pq == y):.3f} conjunto {np.mean(pj == y):.3f}")
    print(f"escala |V|: lento media max {np.mean(Vs.max(1)):.3f} rango {np.mean(Vs.max(1) - Vs.min(1)):.3f}; "
          f"rápido media max {np.mean(Vq.max(1)):.3f} rango {np.mean(Vq.max(1) - Vq.min(1)):.3f}")
    srt = lambda V: np.sort(V, 1)
    ms = srt(Vs)[:, -1] - srt(Vs)[:, -2]; mq = srt(Vq)[:, -1] - srt(Vq)[:, -2]
    print(f"margen top1-top2: lento {np.median(ms):.3f} rápido {np.median(mq):.3f} (medianas)")
    ok_s, ok_q, ok_j = ps == y, pq == y, pj == y
    print(f"el rápido rompe (lento bien, conjunto mal): {np.mean(ok_s & ~ok_j):.3f}; "
          f"arregla: {np.mean(~ok_s & ok_j):.3f}")
    print("por clase: lento / rápido / conjunto / rápido elige esa clase (frac.)")
    for c in range(10):
        m = y == c
        print(f"  {c}: {np.mean(ps[m] == c):.3f} {np.mean(pq[m] == c):.3f} {np.mean(pj[m] == c):.3f} "
              f"{np.mean(pq == c):.3f}")
    # confianza del rápido cuando acierta / se equivoca
    Pq = np.exp((Vq - Vq.max(1, keepdims=True)) / T); Pq /= Pq.sum(1, keepdims=True)
    cq = Pq.max(1)
    for lo, hi in ((0, .3), (.3, .5), (.5, .7), (.7, .9), (.9, 1.01)):
        m = (cq >= lo) & (cq < hi)
        if m.any():
            print(f"  conf. rápido [{lo:.1f},{hi:.1f}): n={m.sum()} acierto rápido {np.mean(ok_q[m]):.3f} "
                  f"lento {np.mean(ok_s[m]):.3f} conjunto {np.mean(ok_j[m]):.3f}")
    # peso óptimo a posteriori (cota: lo que un árbitro podría alcanzar)
    for w in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0):
        print(f"  w_rápido={w:.2f}: {np.mean(np.argmax(Vs + w * Vq, 1) == y):.3f}")
    L = d["log"]
    print("en línea, por tarea: lento / rápido / conjunto (acierto antes de aprender)")
    for k in range(5):
        m = L[:, 0] == k
        r = L[m]
        print(f"  tarea {k + 1}: {np.mean(r[:, 2] == r[:, 1]):.3f} {np.mean(r[:, 3] == r[:, 1]):.3f} "
              f"{np.mean(r[:, 4] == r[:, 1]):.3f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["run", "report"])
    p.add_argument("--spec", default="c2+budget={mem}")
    p.add_argument("--mem", type=int, default=200)
    p.add_argument("--seed", type=int, default=10)
    p.add_argument("--split", default="val")
    p.add_argument("--tag", default="", help="sufijo del archivo (p. ej. el commit de la red)")
    a = p.parse_args()
    (run if a.phase == "run" else report)(a)


if __name__ == "__main__":
    main()
