"""Sueño y reorganización (rama agent/sueno): ¿el período fuera de línea hace algo que la
vigilia no hace?

Resultado: ninguna pieza cumplió su criterio (experiments/sueno_criterios.json) y el sueño se
borró de `Cortex`. Para volver a correr las variantes con sueño (B a E, la regla oculta), usar
el commit 56bffd7, el último con el sueño en `Cortex`. Las tablas: experiments/sueno_informe.py.

Escenario CD de exp_consolidation (prendas 10-13 durante 3000 pasos y después 14-17 durante
3000), red c2 por defecto, mismo flujo y mismos conjuntos de evaluación por semilla. Todas las
variantes gastan el mismo presupuesto: 6000 pasos y 12 000 repasos.

Fase 1 (línea de base y control del artefacto):
  A   despierto, replay=2 (la red de hoy).
  B0  sueño en bloque como en f5: replay=1 + 500 repasos cada 500 pasos (12 sueños); el
      último cae en el paso 6000, justo antes de la evaluación final (distancia 0).
  B   el mismo sueño corrido 250 pasos: duerme en los pasos 250, 750, ..., 5750; la
      evaluación final queda a 250 pasos del último sueño. Además se evalúa justo antes
      (5749, distancia 499), justo después (5750, distancia 0) y a 125 pasos (5875).

La latencia de cada paso incluye el sueño que dispara ese paso (forward + teach + sueño).

  OMP_NUM_THREADS=1 nice -n 19 python3 -I experiments/exp_sueno.py f1 --seeds 0 1 2
Resultados: results/sueno/<fase>.json, caché reanudable en results/sueno/cache/<fase>.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS  # noqa: E402
from exp_continual import build, load_data  # noqa: E402
from exp_interference import SCENARIOS, MID  # noqa: E402
from exp_vision import encoder  # noqa: E402
import exp_consolidation as K  # noqa: E402

OUT = RESULTS / "sueno"
CACHE = OUT / "cache"
_PHASE = {"name": "sin_fase"}
CD = SCENARIOS["CD"]
OLD, NEW = CD[0][0], CD[1][0]
STEPS = sum(p[1] for p in CD)


def cached(key: dict, compute):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{_PHASE['name']}.jsonl"
    k = json.dumps(key, sort_keys=True, default=str)
    if path.exists():
        for line in path.read_text().splitlines():
            d = json.loads(line)
            if d["key"] == k:
                return d["row"]
    row = compute()
    with path.open("a") as f:
        f.write(json.dumps({"key": k, "row": row}, default=float) + "\n")
    return row


# ====================================================================== calendario de sueño
class BlockSleep:
    """Duerme `replays` repasos de un bloque en los pasos con step % every == offset."""

    def __init__(self, every: int = 500, offset: int = 250, replays: int = 500):
        self.every, self.offset, self.replays = int(every), int(offset), int(replays)

    def __call__(self, net, step: int):
        if step % self.every == self.offset:
            net.sleep(self.replays)


SCHEDS = {"block250": lambda: BlockSleep(500, 250, 500)}


def make_sched(name: str):
    """"block250" o "block250:R" (R repasos por sueño)."""
    base, _, r = name.partition(":")
    if base == "block250":
        return BlockSleep(500, 250, int(r) if r else 500)
    return SCHEDS[name]()


# ====================================================================== corrida
def run(spec: str, seed: int, data, sched: str | None = None, n_eval: int = 100,
        evals=(5749, 5750, 5875), phases=None, probe=None) -> dict:
    """Mismo flujo y mismos conjuntos de prueba que exp_consolidation.run_scenario (mismo
    consumo del generador). Evalúa al final de cada fase, a los MID pasos de D y en `evals`."""
    pools, test = data
    enc = encoder()
    phases = phases or CD
    classes = sorted({c for ph in phases for c in ph[0]})
    rng = np.random.default_rng([seed, 4242])
    ev = {c: [enc(test[c][i].astype(np.float32) / 255)
              for i in rng.choice(len(test[c]), n_eval, replace=False)] for c in classes}
    agent = build(spec)(seed)
    net = agent.net
    hook = make_sched(sched) if sched else None

    def evaluate():
        full, slow, fast = {}, {}, {}
        for c, S in ev.items():
            hf, hs, hq = [], [], []
            for s in S:
                V = agent.scores(s)
                Vs, Vq = K._parts(net)
                hf.append(int(np.argmax(V)) == c); hs.append(int(np.argmax(Vs)) == c)
                hq.append(int(np.argmax(Vq)) == c)
            full[c] = float(np.mean(hf)); slow[c] = float(np.mean(hs)); fast[c] = float(np.mean(hq))
        return dict(full=full, slow=slow, fast=fast)

    hist, extra, lat = [], {}, []
    t0 = time.time(); step = 0
    for k, ph in enumerate(phases):
        cls, steps = ph[0], ph[1]
        for t in range(1, steps + 1):
            c = int(rng.choice(cls)); i = int(rng.integers(len(pools[c])))
            s = enc(pools[c][i].astype(np.float32) / 255)
            a = time.perf_counter()
            net.forward(s); net.teach(c)
            step += 1
            if hook is not None:
                hook(net, step)
            lat.append(time.perf_counter() - a)
            if probe is not None:
                probe(net, step)
            if step in evals:
                extra[step] = evaluate()
            if t == MID and k > 0:
                hist.append((k, t, evaluate()))
        hist.append((k, steps, evaluate()))
    cnt = K.counters(net)
    for k in ("evocations", "evoked_ok", "dreams", "spurious", "pruned_synapses"):
        cnt[k] = int(getattr(net, k, 0))
    if getattr(net, "scale_lambda", None):
        cnt["scale_lambda"] = float(np.mean(net.scale_lambda))
    out = dict(hist=hist, extra=extra, seconds=time.time() - t0, stats=agent.stats(), counters=cnt)
    L = np.array(lat) * 1e3
    out["lat"] = dict(p50=float(np.percentile(L, 50)), p99=float(np.percentile(L, 99)),
                      max=float(L.max()), mean=float(L.mean()))
    return out


_SETS = {"old": OLD, "new": NEW}


def part_metrics(e: dict, prefix: str) -> dict:
    out = {}
    for part in ("full", "slow", "fast"):
        d = e[part]
        tag = "" if part == "full" else f"{part}_"
        out[f"{prefix}{tag}old"] = float(np.mean([d[c] for c in _SETS["old"]]))
        out[f"{prefix}{tag}new"] = float(np.mean([d[c] for c in _SETS["new"]]))
        out[f"{prefix}{tag}all"] = float(np.mean(list(d.values())))
    return out


def row_of(name: str, spec: str, sched, seed: int, r: dict) -> dict:
    row = dict(variant=name, spec=spec, sched=sched or "", seed=seed)
    row.update(part_metrics(r["hist"][-1][2], ""))
    row["min"] = float(min(r["hist"][-1][2]["full"].values()))
    for part in ("full", "slow", "fast"):                   # por clase, al final
        row.update({f"pc_{part}_{c}": v for c, v in r["hist"][-1][2][part].items()})
    row.update(part_metrics(r["hist"][0][2], "C_"))           # final de la fase C
    for st, e in r["extra"].items():
        row.update(part_metrics(e, f"e{st}_"))
    for part in ("", "slow_", "fast_"):                     # promedio en el último ciclo (4 evaluaciones)
        for m in ("old", "new", "all"):
            pts = [row.get(f"e{st}_{part}{m}") for st in (5749, 5750, 5875)] + [row[f"{part}{m}"]]
            if all(v is not None for v in pts):
                row[f"{part}{m}_ciclo"] = float(np.mean(pts))
    row.update({f"lat_{k}": v for k, v in r["lat"].items()})
    row.update(r["counters"]); row["neurons"] = r["stats"]["neurons"]; row["seconds"] = r["seconds"]
    return row


KEYS = ["slow_old_ciclo", "old_ciclo", "all_ciclo", "all", "old", "new", "slow_old", "slow_new", "slow_all", "fast_old", "fast_all", "min",
        "C_slow_old", "e5749_slow_old", "e5750_slow_old", "e5875_slow_old",
        "e5749_old", "e5750_old", "e5875_old", "lat_p50", "lat_p99", "lat_max", "replays",
        "sleep_replays", "sleeps", "seconds"]


def agg(rows, keys=KEYS):
    groups = {}
    for r in rows:
        groups.setdefault(r["variant"], []).append(r)
    out = []
    for name, rs in groups.items():
        d = dict(variant=name, spec=rs[0]["spec"], sched=rs[0]["sched"], seeds=[r["seed"] for r in rs])
        for k in sorted({k for r in rs for k in r if isinstance(r[k], (int, float)) and k != "seed"}):
            v = np.array([r.get(k, np.nan) for r in rs], dtype=float)
            v = v[np.isfinite(v)]
            if len(v):
                d[k] = [float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0]
        out.append(d)
    for d in out:
        print(f"  {d['variant']:34s} n={len(d['seeds'])} " + "  ".join(
            f"{k}={d[k][0]:.3f}±{d[k][1]:.3f}" for k in keys if k in d), flush=True)
    return out


def measure(variants: dict, seeds, data, split: str, tag: str, phases=None) -> list:
    rows = []
    for name, (spec, sched) in variants.items():
        for seed in seeds:
            key = dict(name=name, spec=spec, sched=sched, seed=seed, split=split, v=1)
            if phases is not None:
                key["phases"] = str(phases)
            ph = phases or CD
            _SETS["old"], _SETS["new"] = tuple(ph[0][0]), tuple(ph[-1][0])
            if phases is JOINT:                               # conjunto: las mismas clases que CD
                _SETS["old"], _SETS["new"] = OLD, NEW
            if phases is JOINT_CHAIN:                         # conjunto de chainF: la primera y la última
                _SETS["old"], _SETS["new"] = (12,), (13,)
            row = cached(key, lambda: row_of(name, spec, sched, seed, run(spec, seed, data, sched, phases=phases)))
            rows.append(row)
            print(f"[{tag}] {name} s{seed} {split}: " + " ".join(
                f"{k}={row[k]:.3f}" for k in ("all", "old", "slow_old", "e5749_slow_old", "e5750_slow_old",
                                               "e5875_slow_old", "lat_p99") if k in row)
                  + f" {row['seconds']:.0f}s", flush=True)
    return rows


def save(phase: str, payload: dict):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{phase}.json").write_text(json.dumps(payload, indent=1, default=float))


# ====================================================================== fases
A = ("c2", None)
F1 = {"A despierto (replay=2)": A,
      "B0 bloque, evaluación a distancia 0": ("c2+top.replay=1+top.sleep_every=500+top.sleep_replays=500", None),
      "B bloque, evaluación a distancia 250": ("c2+top.replay=1", "block250")}


def phase_f1(a, data):
    out = {}
    for split in a.splits:
        D = K.split_data(data)[split]
        rows = measure(F1, a.seeds, D, split, f"f1/{split}")
        out[split] = dict(rows=rows, summary=agg(rows))
    save("f1", dict(phase="f1", variants=F1, seeds=a.seeds, scenario=CD,
                    budget="6000 pasos y 12 000 repasos en todas: A 2 por paso; B0 y B 1 por paso + 500 x 12",
                    evals="final (6000); e5749/e5750/e5875: antes, justo después y 125 pasos después del "
                          "último sueño de B (en A y B0 son los mismos pasos, sin sueño en 5750)",
                    latency="ms por paso: forward + teach + sueño disparado en ese paso", **out))


JOINT = [(OLD + NEW, STEPS)]


def phase_f1ref(a, data):
    """Techo de referencia: las 8 prendas juntas durante 6000 pasos (sin cambio de tarea)."""
    out = {}
    for split in a.splits:
        D = K.split_data(data)[split]
        rows = measure({"J conjunto (8 clases, 6000 pasos)": A}, a.seeds, D, split, f"f1ref/{split}", phases=JOINT)
        out[split] = dict(rows=rows, summary=agg(rows))
    save("f1ref", dict(phase="f1ref", phases=JOINT, seeds=a.seeds, **out))


def slow_snapshot(net, X, Y) -> dict:
    """Estado del sistema lento sobre imágenes X (clases Y): confusión, probabilidad media de
    cada salida (¿alguna salida dispara de más?), norma de cada fila de la proyección,
    composición del almacén y hacia dónde quedó la media mu de la lectura centrada."""
    cls = list(OLD + NEW)
    conf = np.zeros((len(cls), net.C)); pm = np.zeros(net.C); Vm = np.zeros(net.C)
    H = []
    for x, y in zip(X, Y):
        net.forward(x)
        S, _ = K._parts(net)
        conf[cls.index(y), int(np.argmax(S))] += 1
        e = np.exp((S - S.max()) / net.temperature); pm += e / e.sum(); Vm += S
        H.append(net._pv)
    conf /= conf.sum(1, keepdims=True); pm /= len(X); Vm /= len(X)
    W = net.proj.W[:, :net.proj.n]
    store = net._store()
    lab = net._labels(store)
    out = dict(conf=conf[:, cls].round(3).tolist(), p_mean=pm[cls].round(3).tolist(),
               V_mean=Vm[cls].round(3).tolist(), row_norm=np.linalg.norm(W[cls], axis=1).round(3).tolist(),
               store=[int((lab == c).sum()) for c in cls], store_n=int(store.layer.n))
    if net.proj.mu is not None:                       # mu contra la media de C y de D en este conjunto
        def mean_of(cs):
            m = np.zeros(net.proj.n, dtype=np.float32); k = 0
            for (idx, h), y in zip(H, Y):
                if y in cs:
                    m[idx] += h; k += 1
            return m / max(k, 1)
        mu = net.proj.mu[:net.proj.n]
        cos = lambda a, b: float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))
        out["mu_cos_C"] = cos(mu, mean_of(OLD)); out["mu_cos_D"] = cos(mu, mean_of(NEW))
        # sesgo por clase que pone el centro: -W mu
        out["bias_mu"] = (-(W[cls] @ mu)).round(3).tolist()
    return out


def phase_diag(a, data):
    D = K.split_data(data)["val"]
    pools, test = D
    enc = encoder()
    rng = np.random.default_rng(99)
    X, Y = [], []
    for c in OLD + NEW:
        for i in rng.choice(len(test[c]), 50, replace=False):
            X.append(enc(test[c][i].astype(np.float32) / 255)); Y.append(c)
    out = {}
    for name, (spec, sched) in (("A", A), ("B", F1["B bloque, evaluación a distancia 250"])):
        for seed in a.seeds:
            snaps = {}

            def probe(net, step, snaps=snaps):
                if step in (3000, 3500, 5749, 5750, 6000):
                    snaps[step] = slow_snapshot(net, X, Y)
            run(spec, seed, D, sched, evals=(), probe=probe)
            out[f"{name}/s{seed}"] = snaps
            for st, sn in snaps.items():
                print(f"[diag] {name} s{seed} paso {st}: p_mean={sn['p_mean']} norma={sn['row_norm']} "
                      f"almacén={sn['store']} mu·C={sn.get('mu_cos_C', 0):.3f} mu·D={sn.get('mu_cos_D', 0):.3f} "
                      f"sesgo_mu={sn.get('bias_mu')}", flush=True)
                print("   confusión (filas C+D, lento):", sn["conf"], flush=True)
    save("diag", dict(phase="diag", classes=OLD + NEW, out=out))


FRACS = {"1": 1.0, "1/2": 0.5, "1/4": 0.25, "1/8": 0.125, "1/16": 0.0625}


CHAIN = SCENARIOS["chainF"]
JOINT_CHAIN = [(tuple(sorted({c for p in CHAIN for c in p[0]})), STEPS)]


def phase_f2calchain(a, data):
    """Calibración de chainF (cinco prendas de a una, 1200 pasos cada una; old = la primera, 12):
    A(f) y J(f) (las cinco juntas 6000 pasos), sin sueño."""
    D = K.split_data(data)["val"]
    rows = []
    for fr in a.fracs:
        f = FRACS[fr]
        spec = "c2" if f == 1.0 else f"c2+top.replay={2 * f:g}"
        rows += measure({f"A({fr}) chainF": (spec, None)}, a.seeds, D, "val", "f2calchain", phases=CHAIN)
        rows += measure({f"J({fr}) chainF": (spec, None)}, a.seeds, D, "val", "f2calchain", phases=JOINT_CHAIN)
    save("f2calchain", dict(phase="f2calchain", fracs=a.fracs, seeds=a.seeds, rows=rows, summary=agg(rows)))


def phase_f2cal(a, data):
    """Calibración de los escenarios con margen (sin sueño): A(f) en CD y J(f) conjunto con
    replay = 2f por paso. Elige f según experiments/sueno_criterios.json."""
    out = {}
    D = K.split_data(data)["val"]
    rows = []
    for fr in a.fracs:
        f = FRACS[fr]
        spec = f"c2+top.replay={2 * f:g}"
        rows += measure({f"A({fr})": (spec, None)}, a.seeds, D, "val", "f2cal")
        rows += measure({f"J({fr})": (spec, None)}, a.seeds, D, "val", "f2cal", phases=JOINT)
    out["val"] = dict(rows=rows, summary=agg(rows))
    save("f2cal", dict(phase="f2cal", fracs=a.fracs, seeds=a.seeds, **out))


# Piezas del sueño (cada una suma sobre la anterior: B -> C -> D -> E)
PIECE_C = "+top.sleep_scale=0.5+top.sleep_spare=0.8+top.sleep_prune=0.01"
PIECE_D = "+top.sleep_focus=priority+top.sleep_evoke=0.1+top.sleep_release=0.2+top.sleep_release_check=evoked"
PIECE_E = "+top.sleep_rem=0.25+top.sleep_cycles=3"


def sleep_variants(fr: str, pieces=("A", "B", "C", "D", "E")) -> dict:
    f = FRACS.get(fr, 1.0)
    reps = int(round(500 * f))
    sched = f"block250:{reps}"
    base = f"c2+top.replay={f:g}"
    out = {"A": (f"c2+top.replay={2 * f:g}" if f != 1.0 else "c2", None),
           "B": (base, sched), "C": (base + PIECE_C, sched), "D": (base + PIECE_C + PIECE_D, sched),
           "E": (base + PIECE_C + PIECE_D + PIECE_E, sched)}
    return {f"{k}({fr})": out[k] for k in pieces}


def phase_f2(a, data):
    """Piezas C, D y E en un escenario de experiments/sueno_criterios.json.
    --escenario R (CD con presupuesto f), CD (presupuesto completo), L (cambio de etiqueta)."""
    D = K.split_data(data)["val"]
    rows = []
    for fr in a.fracs:
        if a.escenario in ("R", "CD"):
            rows += measure(sleep_variants(fr, a.pieces), a.seeds, D, "val", f"f2/{a.escenario}")
        elif a.escenario == "R2":
            rows += measure(sleep_variants(fr, a.pieces), a.seeds, D, "val", "f2/R2", phases=CHAIN)
        elif a.escenario == "L":
            for name, ph, kw in (("drift", K.DRIFT, {}),
                                 ("rename", K.RENAME, dict(changed=(10,), kept=(11, 12, 13), scenario="rename10_18"))):
                for vname, (spec, sched) in sleep_variants(fr, a.pieces).items():
                    for seed in a.seeds:
                        key = dict(name=vname, spec=spec, sched=sched, seed=seed, split="val", sc=name, v=1)

                        def go():
                            r = run(spec, seed, D, sched, evals=(), phases=ph)
                            row = K.drift_row(spec, seed, r, **kw)
                            row.update(variant=f"{name}/{vname}", spec=spec, sched=sched or "")
                            row.update({k: v for k, v in r["counters"].items() if isinstance(v, (int, float))})
                            row.update({f"lat_{k}": v for k, v in r["lat"].items()})
                            return row
                        row = cached(key, go)
                        rows.append(row)
                        print(f"[f2/L] {name} {vname} s{seed}: " + " ".join(
                            f"{k}={row[k]:.3f}" for k in ("full_swapped_mid", "full_swapped_end", "full_kept_end",
                                                           "full_kept_drop") if k in row), flush=True)
    keys = KEYS if a.escenario != "L" else ["full_swapped_mid", "full_swapped_end", "full_kept_end", "full_kept_drop",
                                            "lat_p99"]
    summ = agg(rows, keys)
    save(f"f2_{a.escenario}_{'_'.join(x.replace('/', '-') for x in a.fracs)}",
         dict(phase="f2", escenario=a.escenario, fracs=a.fracs, pieces=a.pieces, seeds=a.seeds,
              piezas=dict(C=PIECE_C, D=PIECE_D, E=PIECE_E), rows=rows, summary=summ))


# ====================================================================== regla oculta (tipo Wagner 2004)
W_CLASSES = (10, 11, 12, 13)
W_ROWS = (2, 9, 16, 23)                       # posición de la clave de cada clase (borde izquierdo)


def with_cue(img: np.ndarray, k: int, strength: float = 0.5) -> np.ndarray:
    """Imagen 28x28 en [0, 1] con la clave oculta de la clase k: un cuadrado de 3x3 tenue en el
    borde izquierdo, a la altura W_ROWS[k]. La clave predice la respuesta igual que la imagen."""
    x = img.copy()
    r = W_ROWS[k]
    x[r:r + 3, 0:3] = np.maximum(x[r:r + 3, 0:3], strength)
    return x


def wagner_seed(seed: int, data, n_train: int = 1500, offline: int = 500, strength: float = 0.5,
                pre_only: bool = False) -> list:
    """Entrenamiento con imagen + clave (la clave nunca se enseña sola); antes y después del
    período fuera de línea se mide el acierto del sistema lento (y de la red) con la clave
    sola (imagen en blanco): adopción del atajo = acierto >= 0.75 (azar 0.25). El período
    fuera de línea parte de la misma red copiada: despierto (el mismo número de repasos de
    vigilia, sin entrada) o dormido con las piezas B, C, D o E."""
    import copy
    pools, test = data
    enc = encoder()
    rng = np.random.default_rng([seed, 2004])
    spec = "c2+top.replay=1" + PIECE_C + PIECE_D + PIECE_E
    net = build(spec)(seed).net
    net.sleep_scale = 0.0; net.sleep_focus = "uniform"; net.sleep_evoke = 0.0; net.sleep_rem = 0.0
    net.sleep_release = 0.0
    for t in range(n_train):
        k = int(rng.integers(4)); c = W_CLASSES[k]
        img = pools[c][int(rng.integers(len(pools[c])))].astype(np.float32) / 255
        net.forward(enc(with_cue(img, k, strength))); net.teach(c)
    blank = np.zeros((28, 28), dtype=np.float32)
    probes = [(enc(with_cue(blank, k, strength)), W_CLASSES[k]) for k in range(4)]
    imgs = [(enc(test[c][i].astype(np.float32) / 255), c) for c in W_CLASSES
            for i in rng.choice(len(test[c]), 25, replace=False)]

    def measure_net(n):
        slow = full = 0
        for x, c in probes:
            full += int(n.forward(x) == c)
            S, _ = K._parts(n); slow += int(int(np.argmax(S)) == c)
        acc = np.mean([int(n.forward(x) == c) for x, c in imgs])     # la tarea con la imagen sin clave
        return slow / 4, full / 4, float(acc)

    pre = measure_net(net)
    if pre_only:
        return [dict(seed=seed, strength=strength, pre_slow=pre[0], pre_full=pre[1], pre_img=pre[2])]
    rows = []
    conds = {"despierto": None, "B": {}, "C": dict(sleep_scale=0.5, sleep_prune=0.01),
             "D": dict(sleep_scale=0.5, sleep_prune=0.01, sleep_focus="priority"),
             "E": dict(sleep_scale=0.5, sleep_prune=0.01, sleep_focus="priority", sleep_rem=0.25)}
    for name, cfg in conds.items():
        n = copy.deepcopy(net)
        if cfg is None:
            for _ in range(offline):
                n._replay_one(passive=True)
        else:
            for kk, vv in cfg.items():
                setattr(n, kk, vv)
            n.sleep(offline)
        post = measure_net(n)
        rows.append(dict(seed=seed, cond=name, pre_slow=pre[0], pre_full=pre[1], pre_img=pre[2],
                         post_slow=post[0], post_full=post[1], post_img=post[2],
                         adopted_pre=bool(pre[0] >= 0.75), adopted_post=bool(post[0] >= 0.75)))
    return rows


W_STRENGTHS = (0.3, 0.2, 0.1, 0.05)


def phase_wcal(a, data):
    """Calibración de la clave (sin período fuera de línea, semillas 100-104 que no se usan
    después): la intensidad más grande de W_STRENGTHS con acierto medio del lento con la clave
    sola <= 0.5 antes de dormir (conocimiento implícito posible, sin adopción)."""
    D = K.split_data(data)["val"]
    rows, chosen = [], None
    for st in W_STRENGTHS:
        rs = []
        for seed in (100, 101, 102, 103, 104):
            rs += cached(dict(b="wcal", seed=seed, strength=st, v=1),
                         lambda: wagner_seed(seed, D, strength=st, pre_only=True))
        m = float(np.mean([r["pre_slow"] for r in rs]))
        print(f"[wcal] clave {st}: lento con la clave sola {m:.3f} " +
              str([r["pre_slow"] for r in rs]), flush=True)
        rows += rs
        if chosen is None and m <= 0.5:
            chosen = st
    save("wcal", dict(phase="wcal", rows=rows, chosen=chosen))


def phase_w(a, data):
    D = K.split_data(data)["val"]
    rows = []
    st = a.strength
    for seed in a.seeds:
        key = dict(b="wagner", seed=seed, v=1) if st == 0.5 else dict(b="wagner", seed=seed, v=1, strength=st)
        rs = cached(key, lambda: wagner_seed(seed, D, strength=st))
        rows += rs
        print(f"[w] s{seed}: " + " ".join(f"{r['cond']}:{r['pre_slow']:.2f}->{r['post_slow']:.2f}" for r in rs)
              + f" img={rs[0]['pre_img']:.2f}", flush=True)
    summ = {}
    for cond in ("despierto", "B", "C", "D", "E"):
        rs = [r for r in rows if r["cond"] == cond and not r["adopted_pre"]]
        summ[cond] = dict(n_no_adoptaron_antes=len(rs), adoptaron_despues=int(sum(r["adopted_post"] for r in rs)),
                          fraccion=float(np.mean([r["adopted_post"] for r in rs])) if rs else float("nan"),
                          pre_slow_media=float(np.mean([r["pre_slow"] for r in rs])) if rs else float("nan"),
                          post_slow_media=float(np.mean([r["post_slow"] for r in rs])) if rs else float("nan"))
        print(f"  {cond:9s} {summ[cond]}", flush=True)
    save("w" if st == 0.5 else f"w_{st:g}", dict(phase="w", strength=st, seeds=a.seeds, rows=rows, summary=summ,
                   tarea="4 prendas (10-13) con una clave tenue de 3x3 en el borde izquierdo que predice la clase; "
                         "1500 pasos; adopción = acierto del lento con la clave sola >= 0.75; 500 repasos fuera de línea"))


PHASES = {"w": phase_w, "wcal": phase_wcal, "f1": phase_f1, "f1ref": phase_f1ref, "diag": phase_diag, "f2cal": phase_f2cal, "f2": phase_f2,
          "f2calchain": phase_f2calchain}


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=sorted(PHASES))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--splits", nargs="+", default=["val"])
    ap.add_argument("--fracs", nargs="+", default=["1/2", "1/4", "1/8"])
    ap.add_argument("--escenario", default="R")
    ap.add_argument("--strength", type=float, default=0.5)
    ap.add_argument("--pieces", nargs="+", default=["A", "B", "C", "D", "E"])
    a = ap.parse_args()
    _PHASE["name"] = a.phase
    PHASES[a.phase](a, load_data())


if __name__ == "__main__":
    main()
