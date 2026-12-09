"""Consolidación, corrección y refuerzo del aprendizaje: mecanismos humanos, medidos.

Cada fase implementa (en la librería, como opción apagada por defecto) un mecanismo y lo
mide con al menos 3 semillas, protocolo online «probar y después enseñar» y conjuntos de
prueba separados de los de entrenamiento (los ejemplos de evaluación salen del split de
test de MNIST / Fashion-MNIST; el entrenamiento, del split de entrenamiento).

  f0  línea base: interferencia entre clases parecidas (CD, chainF) y flujo continuo
      reducido (escala 0,1 = 20 000 pasos), con las referencias MLP+repaso existentes.
  f1  dos sistemas explícitos (Complementary Learning Systems).
  f2  esquemas (Tse et al. 2007).
  f3  reconsolidación gobernada por error de predicción (Sevenster et al. 2013/2014).
  f4  repaso como autoexamen (efecto de testeo) y espaciado.
  f5  sueño: consolidación activa + renormalización sináptica global.
  f6  todo junto + ablaciones.

Resultados: results/consolidacion_<fase>.json (configuración, reducciones, filas por
semilla y agregados media ± desvío muestral) y results/consolidacion_<fase>.csv.

  OMP_NUM_THREADS=1 python experiments/exp_consolidation.py f0 --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from common import RESULTS, CsvLog
from bioelastic.network import BioElasticNet
from exp_continual import CortexAgent, build, load_data
from exp_continual import metrics as continual_metrics
from exp_continual import run as continual_run
from exp_interference import SCENARIOS, MID
from exp_vision import encoder

# ---------------------------------------------------------------------- referencias
C2 = "c2"                                   # mejor configuración de la ronda Continuo 2
CONT = "c2+tc=0.1+budget=500"               # la misma, en el flujo reducido (Continuo 2)
MLP = "mlp_replay"                          # MLP 784-256-20 + repaso balanceado (2000)
ERACE = "erace+bytes=8600000+iters=3"       # ER-ACE con reservorio igualado en bytes a c2


# ====================================================================== reanudación
CACHE = RESULTS / "consolidacion_cache"
_PHASE = {"name": "sin_fase"}


def cached(key: dict, compute):
    """Fila ya medida (misma fase y misma clave) o la mide y la agrega al registro
    results/consolidacion_cache/<fase>.jsonl. Así una corrida cortada por un reinicio
    retoma donde quedó sin repetir lo hecho."""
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


# ====================================================================== validación
VAL_N = 500                                  # imágenes por clase reservadas del split de entrenamiento


def split_data(data, val_n: int = VAL_N):
    """{"val": (entrenamiento, validación), "test": (entrenamiento, test)}. La validación
    son `val_n` imágenes por clase del split de entrenamiento (permutación fija, igual para
    todas las semillas) que nunca entran al flujo; el test es el split oficial de test.
    Los hiperparámetros se eligen con "val"; los números que se informan, con "test"."""
    pools, test = data
    train, val = {}, {}
    for c, P in pools.items():
        perm = np.random.default_rng([1234, c]).permutation(len(P))
        val[c] = P[perm[:val_n]]; train[c] = P[perm[val_n:]]
    return {"val": (train, val), "test": (train, test)}


# ====================================================================== utilidades
def agg(rows: list[dict], by: tuple, keys: list[str]) -> list[dict]:
    """Media y desvío muestral (ddof=1) de `keys` por grupo `by`."""
    groups: dict = {}
    for r in rows:
        groups.setdefault(tuple(r[b] for b in by), []).append(r)
    out = []
    for g, rs in groups.items():
        d = dict(zip(by, g)); d["seeds"] = len(rs)
        for k in keys:
            v = np.array([r.get(k, np.nan) for r in rs], dtype=float)
            v = v[np.isfinite(v)]
            if len(v):
                d[k] = [float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0]
        out.append(d)
    return out


def fmt(d: dict, keys) -> str:
    return "  ".join(f"{k}={d[k][0]:.3f}±{d[k][1]:.3f}" for k in keys if k in d)


def save(phase: str, payload: dict, rows: list[dict], keys: list[str]):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"consolidacion_{phase}.json").write_text(json.dumps(payload, indent=1, default=float))
    head = [k for k in ("bench", "scenario", "model", "seed") if any(k in r for r in rows)]
    log = CsvLog(f"consolidacion_{phase}", head + keys)
    for r in rows:
        log._w.writerow([r.get(k, "") for k in head] +
                        [f"{r[k]:.4f}" if isinstance(r.get(k), float) else r.get(k, "") for k in keys])
    log.close()


def _parts(net):
    """(lento, rápido) de la última inferencia de un Cortex: la proyección (y las áreas de
    asociación que no son el almacén) y el área de memoria."""
    if hasattr(net, "parts"):
        p = net.parts()
        return p["slow"], p["fast"]
    Vm = net.heads[0]._last.V
    return net._V - Vm, Vm


# ====================================================================== interferencia
def run_scenario(sc: str, spec: str, seed: int, data, n_eval: int = 100, phases=None,
                 timing: bool = False, on_step=None, factory=None, extra_evals=(), keep_agent=False):
    """Escenario de exp_interference con el mismo flujo y los mismos conjuntos de prueba
    (mismo consumo del generador), registrando además la precisión del sistema lento y del
    rápido por separado y, con `timing`, la latencia de cada paso.

    phases: [(clases, pasos[, mapa de etiquetas])]; el mapa (dict clase -> etiqueta)
            cambia la etiqueta que se enseña y la que se evalúa desde esa fase."""
    pools, test = data
    enc = encoder()
    phases = phases or SCENARIOS[sc]
    classes = sorted({c for ph in phases for c in ph[0]})
    rng = np.random.default_rng([seed, 4242])
    ev = {c: [enc(test[c][i].astype(np.float32) / 255)
              for i in rng.choice(len(test[c]), n_eval, replace=False)] for c in classes}
    agent = (factory or build(spec))(seed)
    agent.on_phase(0)
    net = agent.net if isinstance(agent, CortexAgent) else None
    label = {c: c for c in classes}

    def evaluate():
        full, slow, fast = {}, {}, {}
        diag = []                                   # (margen del lento, lento ok, rápido ok, todo ok, consultó)
        for c, S in ev.items():
            y = label[c]; hf, hs, hq = [], [], []
            for s in S:
                V = agent.scores(s)
                hf.append(int(np.argmax(V)) == y)
                if net is not None:
                    Vs, Vq = _parts(net)
                    hs.append(int(np.argmax(Vs)) == y); hq.append(int(np.argmax(Vq)) == y)
                    e = np.exp((Vs - Vs.max()) / net.temperature); q = np.sort(e / e.sum())
                    diag.append((q[-1] - q[-2], hs[-1], hq[-1], hf[-1], bool(getattr(net, "_recalled", False))))
            full[c] = float(np.mean(hf))
            if hs:
                slow[c] = float(np.mean(hs)); fast[c] = float(np.mean(hq))
        return dict(full=full, slow=slow, fast=fast, diag=diag)

    hist = []
    extra = {}
    hits = []
    lat_f, lat_t = [], []
    t0 = time.time()
    step = 0
    for k, ph in enumerate(phases):
        cls, steps = ph[0], ph[1]
        if len(ph) > 2 and isinstance(ph[2], dict):
            label.update(ph[2])
        for t in range(1, steps + 1):
            c = int(rng.choice(cls))
            i = int(rng.integers(len(pools[c])))
            s = enc(pools[c][i].astype(np.float32) / 255)
            if net is not None and timing:
                a = time.perf_counter(); pred = net.forward(s); b = time.perf_counter()
                net.teach(label[c]); e = time.perf_counter()
                lat_f.append(b - a); lat_t.append(e - b)
            else:
                pred = agent.sup(s, label[c])
            hits.append(int(pred) == label[c])
            step += 1
            if on_step is not None:
                on_step(agent, k, t, step)
            if step in extra_evals:
                extra[step] = evaluate()
            if t == MID and k > 0:
                hist.append((k, t, evaluate()))
        hist.append((k, steps, evaluate()))
    t_last = sum(p[1] for p in phases[:-1])
    out = dict(hist=hist, stats=agent.stats(), seconds=time.time() - t0, extra=extra,
               preq_last500=float(np.mean(hits[t_last:t_last + 500])))
    if net is not None:
        out["counters"] = counters(net)
        out["causes"] = {k: int(sum(getattr(h, k, 0) for h in net.heads))
                         for k in ("relabeled", "protected", "new_causes", "superseded", "reassigned", "silenced")}
    if timing:
        out["latency"] = latency(lat_f, lat_t)
    if keep_agent:
        out["agent"] = agent
    return out


def counters(net) -> dict:
    keys = ("replays", "rehearsals", "directed", "recalls", "assimilated", "labile", "sleeps",
            "sleep_replays", "tests", "test_errors", "released")
    return {k: int(getattr(net, k)) for k in keys if hasattr(net, k)}


def latency(f, t) -> dict:
    f = np.array(f) * 1e3; t = np.array(t) * 1e3; s = f + t
    q = lambda a, p: float(np.percentile(a, p)) if len(a) else float("nan")
    return dict(forward_p50=q(f, 50), forward_p99=q(f, 99), forward_max=float(f.max()) if len(f) else np.nan,
                teach_p50=q(t, 50), teach_p99=q(t, 99), teach_max=float(t.max()) if len(t) else np.nan,
                step_p50=q(s, 50), step_p99=q(s, 99), step_max=float(s.max()) if len(s) else np.nan,
                step_mean=float(s.mean()) if len(s) else np.nan)


def summarize(phases, hist, part: str = "full") -> dict:
    """old / new / all / min / drop / mid_old como en exp_interference, para una parte."""
    final = hist[-1][2][part]
    if not final:
        return {}
    first = set(phases[0][0]); last = set(phases[-1][0])
    m = dict(old=float(np.mean([final[c] for c in first])),
             new=float(np.mean([final[c] for c in last])),
             all=float(np.mean(list(final.values()))), min=float(min(final.values())))
    prev = {c: max(h[2][part][c] for h in hist[:-1]) for c in final if c not in last} if len(hist) > 1 else {}
    m["drop"] = float(np.mean([prev[c] - final[c] for c in prev])) if prev else 0.0
    m["mid_old"] = float(np.mean([hist[1][2][part][c] for c in first])) if len(hist) > 2 else float("nan")
    return m


def scenario_row(sc, spec, seed, r, phases=None) -> dict:
    phases = phases or SCENARIOS[sc]
    row = dict(bench="interf", scenario=sc, model=spec, seed=seed)
    row.update(summarize(phases, r["hist"]))
    for part in ("slow", "fast"):
        row.update({f"{part}_{k}": v for k, v in summarize(phases, r["hist"], part).items()
                    if k in ("old", "new", "all", "min")})
    diag = r["hist"][-1][2].get("diag")
    if diag:                                        # ¿la inseguridad del lento señala sus errores?
        d = np.array(diag, dtype=float)
        uns = d[:, 0] < 0.2
        row["unsure_frac"] = float(uns.mean())
        row["slow_acc_sure"] = float(d[~uns, 1].mean()) if (~uns).any() else float("nan")
        row["slow_acc_unsure"] = float(d[uns, 1].mean()) if uns.any() else float("nan")
        row["fast_acc_unsure"] = float(d[uns, 2].mean()) if uns.any() else float("nan")
        row["recall_frac"] = float(d[:, 4].mean())
    row["preq_last500"] = r.get("preq_last500", float("nan"))
    row.update(neurons=r["stats"]["neurons"], bytes=r["stats"]["bytes"], seconds=r["seconds"])
    row.update(r.get("counters", {}))
    row.update({f"lat_{k}": v for k, v in r.get("latency", {}).items()})
    return row


INTERF_KEYS = ["old", "new", "all", "min", "drop", "mid_old", "slow_old", "slow_new", "slow_all",
               "fast_old", "fast_new", "fast_all", "neurons", "bytes", "seconds", "replays"]


def interference(scenarios, specs, seeds, data, *, tag: str, log_rows: list, phases=None, split="full", **kw):
    for sc in scenarios:
        for spec in specs:
            for seed in seeds:
                key = dict(b="interf", sc=sc, spec=spec, seed=seed, split=split, phases=str(phases),
                           kw=str(sorted(kw.items())))
                row = cached(key, lambda sc=sc, spec=spec, seed=seed: scenario_row(
                    sc, spec, seed, run_scenario(sc, spec, seed, data, phases=phases, **kw), phases))
                log_rows.append(row)
                print(f"[{tag}] {sc} {spec} s{seed}: " +
                      " ".join(f"{k}={row[k]:.3f}" for k in ("old", "new", "all", "min", "slow_all", "fast_all")
                               if isinstance(row.get(k), float)) + f" {row['seconds']:.0f}s", flush=True)


# ====================================================================== flujo continuo
CONT_KEYS = ["final_clean_known", "preprobe_clean_known", "final_rot90", "final_occlude", "final_noise",
             "forget_clean", "forget_rot90", "forget_occlude", "savings", "fwt", "fwt_restricted",
             "probe_test_trained", "probe_test_fresh", "plasticity_ratio", "preq_A_reward",
             "preq_all_reward_noise", "sim_after_C", "sim_after_D", "sim_drop_D", "C_after_D",
             "D_after_D", "sim_final", "neurons_end", "bytes_end", "train_seconds"]


def continual(specs, seeds, data, *, scale: float, n_eval: int, log_rows: list, tag: str, split="full"):
    for spec in specs:
        for seed in seeds:
            def go(spec=spec, seed=seed):
                m = continual_metrics(continual_run(spec, seed, scale, n_eval, data))
                row = dict(bench="continual", scenario=f"x{scale:g}", model=spec, seed=seed)
                row.update({k: float(m[k]) for k in CONT_KEYS if k in m})
                return row
            row = cached(dict(b="continual", spec=spec, seed=seed, scale=scale, n_eval=n_eval, split=split), go)
            log_rows.append(row)
            print(f"[{tag}] continual {spec} s{seed}: " + fmt({k: [row[k], 0] for k in CONT_KEYS[:6] if k in row},
                                                              CONT_KEYS[:6]), flush=True)


def finish(phase: str, rows: list, extra: dict, cfg: dict):
    keys = sorted({k for r in rows for k in r if k not in ("bench", "scenario", "model", "seed")},
                  key=lambda k: (INTERF_KEYS + CONT_KEYS + [k]).index(k))
    keys = [k for k in keys if any(isinstance(r.get(k), (int, float)) for r in rows)]
    summary = agg(rows, ("bench", "scenario", "model"), keys)
    for d in summary:
        print(f"  {d['bench']:9s} {d['scenario']:7s} {d['model']:60s} n={d['seeds']} "
              + fmt(d, ["all", "old", "new", "min", "slow_all", "final_clean_known", "forget_clean",
                        "sim_after_D", "plasticity_ratio"]), flush=True)
    save(phase, dict(phase=phase, config=cfg, summary=summary, rows=rows, **extra), rows, keys)


# ====================================================================== fases
def phase_f0(a, data):
    rows: list = []
    interference(("CD", "chainF"), (C2, "d2", MLP, ERACE), a.seeds, data, tag="f0", log_rows=rows)
    continual((CONT, MLP), a.seeds, data, scale=0.1, n_eval=30, log_rows=rows, tag="f0")
    cfg = dict(seeds=a.seeds, interference=dict(scenarios={k: SCENARIOS[k] for k in ("CD", "chainF")},
                                                n_eval_per_class=100, mid_eval=MID),
               continual=dict(scale=0.1, steps=20000, n_eval_per_class=30),
               reductions="flujo continuo a escala 0,1 (20 000 pasos de 200 000) con constantes de "
                          "tiempo comprimidas (tc=0.1) y presupuesto de 500 neuronas, como en Continuo 2; "
                          "evaluación con 30 imágenes de test por clase y contexto")
    finish("f0", rows, {}, cfg)


STORED = "+top.stored_labels=true"
GATE = "+top.recall=gate"


def phase_f1(a, data):
    """Dos sistemas explícitos. El almacén rápido es el área de memoria con huella (ya era
    de un solo ensayo, finita y con olvido); se le agregan la etiqueta, el paso y el
    contexto de cada episodio, la recuperación por coseno de varios episodios y la
    compuerta por inseguridad del sistema lento."""
    rows: list = []
    specs = [C2, C2 + STORED, C2 + STORED + GATE, C2 + STORED + GATE + "+top.recall_margin=0.5",
             C2 + STORED + "+top.recall=always", C2 + STORED + GATE + "+top.recall_source=readout",
             C2 + GATE]
    interference(("CD",), specs, a.seeds, data, tag="f1", log_rows=rows, timing=True)
    continual((CONT + STORED + GATE,), a.seeds, data, scale=0.1, n_eval=30, log_rows=rows, tag="f1")
    cfg = dict(seeds=a.seeds, scenario=SCENARIOS["CD"], n_eval_per_class=100,
               continual=dict(scale=0.1, base=CONT, compare_with="consolidacion_f0.json"),
               unsure_definition="margen p1-p2 del sistema lento (softmax a T=0,25) < 0,2 en la última evaluación",
               reductions="sólo CD en interferencia (chainF queda para f6); flujo continuo a escala 0,1")
    finish("f1", rows, {}, cfg)


OWN = "+top.slow_error=own"


def phase_f1b(a, data):
    """Complemento de f1: el sistema lento aprende con su propio error (sin que la
    memoria le «explique» el ejemplo), solo y con la compuerta."""
    rows: list = []
    specs = [C2 + STORED + OWN, C2 + STORED + OWN + GATE + "+top.recall_source=readout",
             C2 + STORED + OWN + GATE]
    interference(("CD",), specs, a.seeds, data, tag="f1b", log_rows=rows, timing=True)
    continual((CONT + STORED + OWN,), a.seeds, data, scale=0.1, n_eval=30, log_rows=rows, tag="f1b")
    cfg = dict(seeds=a.seeds, scenario=SCENARIOS["CD"], n_eval_per_class=100,
               continual=dict(scale=0.1, base=CONT, compare_with="consolidacion_f0.json"),
               note="slow_error=own: la proyección aprende con p del sistema lento solo",
               reductions="sólo CD en interferencia; flujo continuo a escala 0,1")
    finish("f1b", rows, {}, cfg)


def tse_run(seed: int, data, prior: str, kind: str, modes=("measure", "gate", "always"),
            n_prior: int = 3000, session: int = 200, n_items: int = 5, trials: int = 3,
            spec: str = C2 + STORED + "+top.schema=measure"):
    """Prueba tipo Tse et al. (2007) sobre dígitos.

    Esquema: 3000 pasos con los dígitos 0-7. «consistent»: etiquetas verdaderas;
    «inconsistent»: la asignación imagen -> etiqueta se permuta al azar entre 0-7 cada
    `session` pasos (como la arena donde los pares sabor-lugar cambian).
    Ítems nuevos (`kind`): «new»: 5 imágenes de entrenamiento de cada dígito nuevo (8 y 9)
    con su etiqueta; «conflict» (control de McClelland 2013): 5 imágenes de 3 etiquetadas
    8 y 5 de 5 etiquetadas 9, que contradicen lo que el sistema ya sabe. Cada ensayo
    presenta los 10 ítems una vez. La red después del esquema se copia para cada modo
    (mismo estado previo): measure (= sin mecanismo), gate, always.

    Después de cada ensayo: acierto en los propios ítems y en imágenes de test de las
    clases nuevas (o de 3 y 5 con su etiqueta verdadera para «conflict»), del sistema
    completo y del lento solo (la «lesión» del almacén rápido), y acierto en lo viejo."""
    import copy
    pools, test = data
    enc = encoder()
    rng = np.random.default_rng([seed, 777])
    OLD, NEW = list(range(8)), [8, 9]
    ev_old = {c: [enc(test[c][i].astype(np.float32) / 255) for i in rng.choice(len(test[c]), 50, replace=False)]
              for c in OLD}
    ev_new = {c: [enc(test[c][i].astype(np.float32) / 255) for i in rng.choice(len(test[c]), 100, replace=False)]
              for c in NEW}
    src = {8: 8, 9: 9} if kind == "new" else {8: 3, 9: 5}
    items = [(enc(pools[src[y]][i].astype(np.float32) / 255), y)
             for y in NEW for i in rng.choice(len(pools[src[y]]), n_items, replace=False)]
    agent = build(spec)(seed)
    net = agent.net
    perm = np.arange(10)
    t0 = time.time()
    for t in range(n_prior):
        if prior == "inconsistent" and t % session == 0:
            perm[OLD] = rng.permutation(OLD)
        c = int(rng.choice(OLD)); i = int(rng.integers(len(pools[c])))
        agent.sup(enc(pools[c][i].astype(np.float32) / 255), int(perm[c]))
    prior_s = time.time() - t0
    rel = net.reliability

    def acc(model, S, y):
        hf, hs = [], []
        for s in S:
            hf.append(int(np.argmax(model.scores(s))) == y)
            hs.append(int(np.argmax(model.net.parts()["slow"])) == y)
        return float(np.mean(hf)), float(np.mean(hs))

    def evaluate(model):
        out = {}
        f, s = zip(*[acc(model, [x], y) for x, y in items])
        out["items_full"], out["items_slow"] = float(np.mean(f)), float(np.mean(s))
        if kind == "new":
            r = [acc(model, ev_new[c], c) for c in NEW]
        else:                                        # 3 y 5 con su etiqueta verdadera
            r = [acc(model, ev_old[c], c) for c in (3, 5)]
        out["probe_full"], out["probe_slow"] = (float(np.mean(v)) for v in zip(*r))
        r = [acc(model, ev_old[c], c) for c in OLD]
        out["old_full"], out["old_slow"] = (float(np.mean(v)) for v in zip(*r))
        return out

    base = evaluate(agent)
    res = []
    order_rng = np.random.default_rng([seed, 778])
    orders = [order_rng.permutation(len(items)) for _ in range(trials)]
    for mode in modes:
        a = copy.deepcopy(agent)
        a.net.schema = mode
        n0 = a.net.heads[0].layer.n; as0 = a.net.assimilated
        fits, parts = [], []
        for k in range(trials):
            for j in orders[k]:
                x, y = items[j]
                a.sup(x, y)
                fits.append(a.net.fit); parts.append(a.net.fit_parts)
            row = dict(bench="tse", scenario=f"{prior}/{kind}", model=mode, seed=seed, trial=k + 1,
                       reliability=rel, prior_seconds=prior_s,
                       neurons_added=a.net.heads[0].layer.n - n0, assimilated=a.net.assimilated - as0,
                       fit_mean=float(np.nanmean(fits)), cov_mean=float(np.nanmean([p[0] for p in parts])),
                       conflict_mean=float(np.nanmean([p[2] for p in parts])),
                       **evaluate(a))
            for key in ("old_full", "old_slow", "probe_full", "probe_slow"):
                row[f"d_{key}"] = row[key] - base[key]
            res.append(row)
            print(f"[f2] tse {prior}/{kind} {mode} s{seed} ensayo {k + 1}: " +
                  " ".join(f"{key}={row[key]:.3f}" for key in ("items_full", "items_slow", "probe_full",
                                                                "probe_slow", "old_full", "fit_mean")) +
                  f" asim={row['assimilated']} +n={row['neurons_added']}", flush=True)
    return res


TSE_KEYS = ["items_full", "items_slow", "probe_full", "probe_slow", "old_full", "old_slow", "d_old_full",
            "d_old_slow", "d_probe_full", "d_probe_slow", "reliability", "fit_mean", "cov_mean",
            "conflict_mean", "assimilated", "neurons_added"]


def phase_f2(a, data):
    rows: list = []
    for seed in a.seeds:
        for prior, kind in (("consistent", "new"), ("inconsistent", "new"), ("consistent", "conflict")):
            rows += tse_run(seed, data, prior, kind)
    tse = agg(rows, ("bench", "scenario", "model", "trial"), TSE_KEYS)
    for d in tse:
        print(f"  {d['scenario']:22s} {d['model']:8s} ensayo {d['trial']} " +
              fmt(d, ["items_full", "items_slow", "probe_full", "probe_slow", "d_old_full", "d_old_slow",
                      "reliability", "fit_mean", "assimilated", "neurons_added"]), flush=True)
    irows: list = []
    specs = [C2 + STORED + "+top.schema=measure", C2 + STORED + "+top.schema=gate",
             C2 + STORED + "+top.schema=gate+top.schema_misfit_lr=0", C2 + STORED + "+top.schema=always",
             C2 + STORED + "+head.separation_relax=200"]     # separación adaptativa (Continuo 2)
    interference(("CD",), specs, a.seeds, data, tag="f2", log_rows=irows)
    cfg = dict(seeds=a.seeds,
               tse=dict(prior_steps=3000, session=200, old=list(range(8)), new=[8, 9], items_per_class=5,
                        trials=3, conflict_sources={8: 3, 9: 5}, eval_old_per_class=50, eval_new_per_class=100,
                        spec=C2 + STORED + "+top.schema=measure", schema_fit=0.5, schema_boost=4.0,
                        note="el estado tras el esquema se copia para cada modo (comparación pareada)"),
               interference=dict(scenario=SCENARIOS["CD"]),
               adaptive_separation="head.separation_relax=200: margen x 200 / (200 + usos de la clase)",
               reductions="sólo CD en interferencia; dígitos 0-7 / 8-9 para la prueba tipo Tse")
    finish("f2", irows, dict(tse_rows=rows, tse_summary=tse), cfg)


DRIFT = [((10, 11, 12, 13), 3000), ((10, 11, 12, 13), 1500, {10: 12, 12: 10})]
# caso adversarial inverso: una clase conocida pasa a llamarse con un nombre recién aparecido
RENAME = [((10, 11, 12, 13), 3000), ((10, 11, 12, 13), 1500, {10: 18})]
RECON = {                                    # lectura de la memoria / proyección
    "fija/nada (c2)": C2,
    "nada/nada": C2 + "+no_consol",
    "recon/nada": C2 + "+readout.recon_lock=20",
    "fija/fija": C2 + "+proj.consolidation=5",
    "fija/recon": C2 + "+proj.recon_lock=50",
    "recon/recon+proto": C2 + "+readout.recon_lock=20+proj.recon_lock=50+head.recon_lock=20",
}


def recon_counters(net) -> dict:
    rs = [h.readout for h in net.heads] + ([net.proj] if net.proj is not None else [])
    return dict(opened=sum(r.opened for r in rs), relearned=sum(r.relearned for r in rs),
                blocked=sum(r.blocked for r in rs), locked_skips=sum(getattr(h, "locked_skips", 0) for h in net.heads),
                proj_locked_frac=float((net.proj.count[:net.proj.n] >= net.proj.recon_lock).mean())
                if net.proj is not None and net.proj.recon_lock > 0 else float("nan"))


def drift_row(spec, seed, r, changed=(10, 12), kept=(11, 13), scenario="swap10_12") -> dict:
    """Cambio de etiqueta (10 <-> 12, o 10 -> 18 con `changed=(10,)`) después de aprender C:
    ¿se actualiza lo que cambió sin destruir lo vecino?"""
    h0 = r["hist"][0][2]; hm = r["hist"][1][2]; hf = r["hist"][-1][2]
    row = dict(bench="drift", scenario=scenario, model=spec, seed=seed)
    for part in ("full", "slow", "fast"):
        if not hf[part]:
            continue
        row[f"{part}_swapped_end"] = float(np.mean([hf[part][c] for c in changed]))
        row[f"{part}_swapped_mid"] = float(np.mean([hm[part][c] for c in changed]))
        row[f"{part}_kept_end"] = float(np.mean([hf[part][c] for c in kept]))
        row[f"{part}_kept_drop"] = float(np.mean([h0[part][c] - hf[part][c] for c in kept]))
        row[f"{part}_before"] = float(np.mean(list(h0[part].values())))
    row.update(r.get("counters", {}), seconds=r["seconds"])
    return row


def phase_f3(a, data):
    rows: list = []
    extra = {}
    for name, spec in RECON.items():
        for seed in a.seeds:
            res = {}

            def grab(agent, k, t, step, res=res):
                if step == SCEN_STEPS["CD"]:
                    res.update(recon_counters(agent.net))
            r = run_scenario("CD", spec, seed, data, on_step=grab)
            row = scenario_row("CD", spec, seed, r); row["variant"] = name; row.update(res)
            rows.append(row)
            print(f"[f3] CD {name} s{seed}: " + " ".join(f"{k}={row[k]:.3f}" for k in
                  ("old", "new", "all", "min", "slow_all", "fast_all")) + f" abiertas={row.get('opened')}", flush=True)
    drows: list = []
    for name, spec in RECON.items():
        for seed in a.seeds:
            res = {}

            def grab(agent, k, t, step, res=res):
                if step == 4500:
                    res.update(recon_counters(agent.net))
            r = run_scenario("drift", spec, seed, data, phases=DRIFT, on_step=grab)
            row = drift_row(spec, seed, r); row["variant"] = name; row.update(res)
            drows.append(row)
            print(f"[f3] drift {name} s{seed}: " + " ".join(f"{k}={row[k]:.3f}" for k in
                  ("full_swapped_mid", "full_swapped_end", "full_kept_end", "full_kept_drop", "slow_swapped_end"))
                  + f" abiertas={row.get('opened')}", flush=True)
    dkeys = sorted({k for r in drows for k in r if isinstance(r[k], (int, float)) and k != "seed"})
    extra["drift_rows"] = drows
    extra["drift_summary"] = agg(drows, ("bench", "scenario", "model"), dkeys)
    for d in extra["drift_summary"]:
        print(f"  drift {d['model']:70s} " + fmt(d, ["full_swapped_mid", "full_swapped_end", "full_kept_end",
                                                      "full_kept_drop", "slow_swapped_end", "slow_kept_drop"]))
    cfg = dict(seeds=a.seeds, variants=RECON, interference=SCENARIOS["CD"], drift=DRIFT,
               recon=dict(readout_lock=20, proj_lock=50, proto_lock=20, window=1, kappa=2.0, beta=0.01, rate=1.0),
               note="«fija» = consolidación por conteo actual (consolidation=5); «nada» = consolidation=0; "
                    "umbrales de bloqueo elegidos a priori, sin barrido",
               reductions="sólo CD en interferencia; el cambio de etiqueta usa las clases de C")
    finish("f3", rows, extra, cfg)


UNI = "+top.replay_focus=uniform"
EQUAL = "+top.replay_mode=active+top.spacing=equal+top.space_base=200"
EXPAND = "+top.replay_mode=active+top.spacing=expanding+top.space_base=86+top.space_factor=2"
REVIEW = {
    "pasivo uniforme": C2 + STORED + UNI,
    "pasivo c2 (confusión)": C2 + STORED,
    "activo sin espaciado": C2 + STORED + UNI + "+top.replay_mode=active",
    "activo iguales": C2 + STORED + UNI + EQUAL,
    "activo expansivos": C2 + STORED + UNI + EXPAND,
    "agendado expansivo (aprende siempre)": C2 + STORED + UNI + EXPAND.replace("=active", "=scheduled"),
    "activo expansivos + confusión": C2 + STORED + EXPAND,
    "contraste dirigido": C2 + STORED + "+top.replay_contrast=true",
    "contraste + activos expansivos": C2 + STORED + EXPAND + "+top.replay_contrast=true",
}
CDM = [((10, 11, 12, 13), 3000), ((14, 15, 16, 17), 3000), ((0, 1, 2, 3, 4), 3000)]


def cdm_row(spec, seed, r) -> dict:
    """Retención larga: C y D después de 3000 pasos de dígitos sin repaso del flujo."""
    row = dict(bench="retention", scenario="CDM", model=spec, seed=seed)
    hD = r["hist"][-3][2]; hf = r["hist"][-1][2]        # fin de D, fin de M
    for part in ("full", "slow", "fast"):
        if not hf[part]:
            continue
        cd = (10, 11, 12, 13, 14, 15, 16, 17)
        row[f"{part}_CD_end"] = float(np.mean([hf[part][c] for c in cd]))
        row[f"{part}_C_end"] = float(np.mean([hf[part][c] for c in cd[:4]]))
        row[f"{part}_CD_afterD"] = float(np.mean([hD[part][c] for c in cd]))
        row[f"{part}_CD_loss"] = row[f"{part}_CD_afterD"] - row[f"{part}_CD_end"]
        row[f"{part}_M_end"] = float(np.mean([hf[part][c] for c in range(5)]))
    row.update(r.get("counters", {}), seconds=r["seconds"])
    return row


def phase_f4(a, data):
    rows: list = []
    for name, spec in REVIEW.items():
        for seed in a.seeds:
            r = run_scenario("CD", spec, seed, data)
            row = scenario_row("CD", spec, seed, r); row["variant"] = name
            rows.append(row)
            print(f"[f4] CD {name} s{seed}: " + " ".join(f"{k}={row[k]:.3f}" for k in
                  ("old", "new", "all", "min", "slow_all", "fast_all")) +
                  f" repasos={row.get('replays')} exámenes={row.get('tests')} fallos={row.get('test_errors')}", flush=True)
    for name in ("pasivo c2 (confusión)", "activo expansivos + confusión", "contraste dirigido"):
        for seed in a.seeds:                         # clases que llegan de a una (propuesta de Continuo 2)
            r = run_scenario("chainF", REVIEW[name], seed, data)
            row = scenario_row("chainF", REVIEW[name], seed, r); row["variant"] = name
            rows.append(row)
            print(f"[f4] chainF {name} s{seed}: " + " ".join(f"{k}={row[k]:.3f}" for k in
                  ("old", "new", "all", "min", "slow_all", "slow_old")), flush=True)
    lrows: list = []
    for name in ("pasivo uniforme", "activo sin espaciado", "activo iguales", "activo expansivos"):
        for seed in a.seeds:
            r = run_scenario("CDM", REVIEW[name], seed, data, phases=CDM)
            row = cdm_row(REVIEW[name], seed, r); row["variant"] = name
            lrows.append(row)
            print(f"[f4] CDM {name} s{seed}: " + " ".join(f"{k}={row[k]:.3f}" for k in
                  ("full_CD_afterD", "full_CD_end", "full_CD_loss", "slow_CD_end", "full_M_end")), flush=True)
    lkeys = sorted({k for r in lrows for k in r if isinstance(r[k], (int, float)) and k != "seed"})
    lsum = agg(lrows, ("bench", "scenario", "model"), lkeys)
    for d in lsum:
        print(f"  CDM {d['model']:90s} " + fmt(d, ["full_CD_afterD", "full_CD_end", "full_CD_loss",
                                                   "slow_CD_end", "slow_CD_loss", "full_M_end"]))
    cfg = dict(seeds=a.seeds, variants=REVIEW, interference=SCENARIOS["CD"], retention=CDM,
               budget="replay=2 repasos por paso en todas las variantes (mismo número de repasos)",
               spacing=dict(equal=dict(gap=200), expanding=dict(first=86, factor=2),
                            note="86 + 172 + 344 ~ 3 x 200: mismo retraso total hasta el tercer examen, "
                                 "como 1-5-9 vs 5-5-5 en Karpicke y Roediger 2007"),
               contrast="replay_contrast: el repaso dirigido a la confusión se vuelve un examen de a dos "
                        "(clase guardada contra la que se enseña) y aprende sólo si falla",
               reductions="CD; chainF sólo para 3 variantes; CDM (retención tras 3000 pasos de dígitos) para 4")
    finish("f4", rows, dict(retention_rows=lrows, retention_summary=lsum), cfg)


SLEEP = "+top.replay=1+top.sleep_every=500+top.sleep_replays=500"
MICRO = SLEEP + "+top.sleep_micro=2"
SLEEPS = {
    "despierto (replay=2)": C2 + STORED,
    "sueño en bloque": C2 + STORED + SLEEP,
    "sueño en micro-fases": C2 + STORED + MICRO,
    "micro + renormalización": C2 + STORED + MICRO + "+top.sleep_downscale=0.1",
    "micro + renorm. + poda": C2 + STORED + MICRO + "+top.sleep_downscale=0.1+top.sleep_prune=0.01",
    "micro + renorm. + poda + liberación": C2 + STORED + MICRO +
        "+top.sleep_downscale=0.1+top.sleep_prune=0.01+top.sleep_release=0.5",
    "por carga (250 episodios) + renorm.": C2 + STORED +
        "+top.replay=1+top.sleep_trigger=load+top.sleep_load=250+top.sleep_replays=500+top.sleep_micro=2"
        "+top.sleep_downscale=0.1",
}


def phase_f5(a, data):
    rows: list = []
    for name, spec in SLEEPS.items():
        for seed in a.seeds:
            r = run_scenario("CD", spec, seed, data, timing=True, extra_evals=(2999,))
            row = scenario_row("CD", spec, seed, r); row["variant"] = name
            pre = r["extra"][2999]["full"]; post = r["hist"][0][2]["full"]
            row["C_pre3000"] = float(np.mean([pre[c] for c in (10, 11, 12, 13)]))
            row["C_post3000"] = float(np.mean([post[c] for c in (10, 11, 12, 13)]))
            row["gain_3000"] = row["C_post3000"] - row["C_pre3000"]
            pre_s = r["extra"][2999]["slow"]; post_s = r["hist"][0][2]["slow"]
            row["slow_gain_3000"] = float(np.mean([post_s[c] - pre_s[c] for c in (10, 11, 12, 13)]))
            rows.append(row)
            print(f"[f5] CD {name} s{seed}: " + " ".join(f"{k}={row[k]:.3f}" for k in
                  ("old", "new", "all", "slow_all", "gain_3000", "preq_last500", "lat_step_p50",
                   "lat_step_p99", "lat_step_max")) +
                  f" sueños={row.get('sleeps')} rep_sueño={row.get('sleep_replays')} liberados={row.get('released')}",
                  flush=True)
    for name, spec in (("despierto, presupuesto 600", C2 + STORED + "+budget=600"),
                       ("sueño micro + renorm. + liberación, presupuesto 600", C2 + STORED + "+budget=600" + MICRO +
                        "+top.sleep_downscale=0.1+top.sleep_release=0.5")):
        for seed in a.seeds:
            r = run_scenario("CD", spec, seed, data)
            row = scenario_row("CD", spec, seed, r); row["variant"] = name
            rows.append(row)
            print(f"[f5] CD {name} s{seed}: " + " ".join(f"{k}={row[k]:.3f}" for k in
                  ("old", "new", "all", "slow_all", "preq_last500")) + f" liberados={row.get('released')}", flush=True)
    continual((CONT + STORED + MICRO + "+top.sleep_downscale=0.1",), a.seeds, data, scale=0.1, n_eval=30,
              log_rows=rows, tag="f5")
    cfg = dict(seeds=a.seeds, variants=SLEEPS, interference=SCENARIOS["CD"],
               budget="12 000 repasos en CD en todas las variantes: despierto 2 por paso; con sueño 1 por "
                      "paso despierto + 500 cada 500 pasos (12 sueños), salvo «por carga» (variable)",
               gain="acierto en C justo antes (paso 2999) y después (paso 3000) del sueño del paso 3000",
               capacity="preq_last500: acierto prequential en los primeros 500 pasos de D",
               latency="ms por paso (forward + teach), percentiles; con 4 agentes compartiendo 2 CPU: "
                       "comparar sólo dentro de esta tabla",
               reductions="CD con 3 semillas; flujo continuo a escala 0,1 para la variante micro + renorm.")
    finish("f5", rows, {}, cfg)


MECH = {        # variante de cada mecanismo que entra en «todo»: la mejor medida en su fase
    "F1": STORED + OWN + GATE + "+top.recall_source=readout",     # f1b: 0,762
    "F2": "+top.schema=gate",                                     # f2: 0,744
    "F3": "+proj.recon_lock=50",                                  # f3: 0,764
    "F4": UNI + EQUAL + "+top.replay_contrast=true",              # f4: iguales 0,776 + contraste
    "F5": MICRO + "+top.sleep_downscale=0.1",                     # f5
}
BEST = C2 + STORED + OWN + "+top.replay_contrast=true"            # sólo lo que no empeoró solo
CHOICE = ("cada mecanismo en la variante con mayor «all» en CD de su fase, aunque empeore "
          "solo; «mejores» junta sólo los que no empeoraron solos")


def f6_spec(base: str, drop: str | None = None) -> str:
    spec = base
    for k, m in MECH.items():
        if k != drop:
            spec += m
    return spec


def phase_f6(a, data):
    """Todos los mecanismos a la vez y ablaciones quitando uno por vez (CD), y «todo» y
    «mejores» en el flujo continuo reducido. Sin F5 el repaso despierto vuelve a 2 por
    paso (mismo presupuesto)."""
    rows: list = []
    variants = {"todo": f6_spec(C2)}
    for k in MECH:
        variants[f"todo - {k}"] = f6_spec(C2, k)
    variants["mejores"] = BEST
    for name, spec in variants.items():
        for seed in a.seeds:
            row = cached(dict(b="interf", sc="CD", spec=spec, seed=seed, split="full", timing=True),
                         lambda spec=spec, seed=seed: scenario_row(
                             "CD", spec, seed, run_scenario("CD", spec, seed, data, timing=True)))
            row = dict(row, variant=name)
            rows.append(row)
            print(f"[f6] CD {name} s{seed}: " + " ".join(f"{k}={row[k]:.3f}" for k in
                  ("old", "new", "all", "min", "slow_all", "fast_all", "lat_step_p99") if k in row), flush=True)
    cont = [variants["todo"].replace(C2, CONT, 1), BEST.replace(C2, CONT, 1)]
    continual(cont, a.seeds, data, scale=0.1, n_eval=30, log_rows=rows, tag="f6")
    cfg = dict(seeds=a.seeds, mechanisms=MECH, best=BEST, choice=CHOICE, variants=variants,
               reference="c2 y referencias en consolidacion_f0.json (mismos flujos y semillas)",
               reductions="CD para todo, las 5 ablaciones y «mejores»; flujo continuo x0,1 sólo para "
                          "todo y «mejores» (los mecanismos se rehacen en f7)")
    finish("f6", rows, {}, cfg)


# ====================================================================== referencia externa
SPLIT = {"mnist": [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)],
         "fashion": [(10, 11), (12, 13), (14, 15), (16, 17), (18, 19)]}
PUBLISHED = {
    "mnist": dict(source="van de Ven, Tuytelaars y Tolias 2022, Nat. Mach. Intell. 4:1185, tabla 2 (Class-IL)",
                  protocol="MLP 2x400, 2000 iteraciones x lote 128 por contexto (~21 pasadas por tarea, no "
                           "un solo pase); repaso con 100 ejemplos por clase; 20 semillas; media ± e.e.m.",
                  values=dict(EWC=20.64, SI=21.20, ER=88.79, **{"A-GEM": 65.10}, Ninguno=19.89, Conjunto=98.17)),
    "fashion": dict(source="Sokar, Mocanu y Pechenizkiy 2021 (SpaceNet), Neural Networks, tabla 3",
                    protocol="MLP 2x400, 20 épocas por tarea (no un solo pase), cabeza única; no se encontró "
                             "una cifra publicada de ER ni de A-GEM en Split Fashion-MNIST por clases con un "
                             "protocolo comparable: la referencia de repaso es nuestra ER / ER-ACE con los "
                             "mismos bytes",
                    values=dict(EWC=19.47, SI=19.93, iCaRL=80.70)),
}


def split_run(ds: str, spec: str, seed: int, D, n_small: int = 100, iid: bool = False) -> dict:
    """Split-MNIST / Split-Fashion-MNIST por clases (van de Ven et al. 2022): 5 tareas de 2
    clases, un solo pase online por todas las imágenes de entrenamiento de cada tarea
    (sin las de validación), sin identidad de tarea en la prueba: la respuesta es el
    argmax entre las 10 clases del conjunto. Acierto final sobre todo el test de las 10
    clases y olvido (máximo previo - final, por tarea, con 100 imágenes por clase).
    iid=True: control sin secuencia, un solo pase por las mismas imágenes mezcladas (la
    exactitud por tarea se sigue informando por los pares originales; sin olvido)."""
    pools, test = D
    enc = encoder()
    tasks = SPLIT[ds]; cls = np.array([c for t in tasks for c in t])
    rng = np.random.default_rng([seed, 555])
    small = {c: [enc(test[c][i].astype(np.float32) / 255) for i in rng.choice(len(test[c]), n_small, replace=False)]
             for c in cls}
    agent = build(spec)(seed)
    agent.on_phase(0)
    pred = lambda s: int(cls[int(np.argmax(np.asarray(agent.scores(s))[cls]))])
    hist = []
    t0 = time.time()
    train = [tuple(cls)] if iid else tasks
    for k, t in enumerate(train):
        items = [(c, i) for c in t for i in range(len(pools[c]))]
        for o in rng.permutation(len(items)):
            c, i = items[o]
            agent.sup(enc(pools[c][i].astype(np.float32) / 255), int(c))
        seen = [c for tt in train[:k + 1] for c in tt]
        hist.append({int(c): float(np.mean([pred(s) == c for s in small[c]])) for c in seen})
    secs = time.time() - t0
    hits = []; per_task = []
    net = agent.net if isinstance(agent, CortexAgent) else None
    hs, hq = [], []                                  # sistema lento / rápido por separado (Cortex)
    for t in tasks:
        h = []
        for c in t:
            for x in test[c]:
                h.append(pred(enc(x.astype(np.float32) / 255)) == c)
                if net is not None:
                    Vs, Vq = _parts(net)
                    hs.append(int(cls[int(np.argmax(np.asarray(Vs)[cls]))]) == c)
                    hq.append(int(cls[int(np.argmax(np.asarray(Vq)[cls]))]) == c)
        per_task.append(float(np.mean(h))); hits += h
    task_acc = lambda d, t: float(np.mean([d[c] for c in t]))
    forget = [] if iid else [max(task_acc(h, t) for h in hist[k:-1]) - task_acc(hist[-1], t)
                             for k, t in enumerate(tasks[:-1])]
    st = agent.stats()
    row = dict(bench="split", scenario=ds, model=spec, seed=seed, acc=float(np.mean(hits)),
               forgetting=float(np.mean(forget)) if forget else float("nan"), seconds=secs, bytes=st["bytes"], neurons=st["neurons"])
    if "evicted" in st:
        row["evicted"] = int(st["evicted"])
    if hs:
        row["slow_acc"] = float(np.mean(hs)); row["fast_acc"] = float(np.mean(hq))
    if net is not None:                                  # veredictos de la reconsolidación (y los frenados)
        for k in ("reassigned", "silenced"):
            row[k] = int(sum(getattr(h, k, 0) for h in net.heads))
    row.update({f"task{k + 1}": v for k, v in enumerate(per_task)})
    return row


def split_bench(specs, seeds, D, *, rows, tag, split="test", match=None, datasets=None, iid=False):
    """Corre los modelos de `specs`; `match`: referencias (er, erace) igualadas en bytes al
    promedio del primer modelo; iid: control sin secuencia (ver split_run)."""
    extra = dict(iid=True) if iid else {}
    for ds in (datasets or SPLIT):
        for spec in specs:
            for seed in seeds:
                row = cached(dict(b="split", ds=ds, spec=spec, seed=seed, split=split, **extra),
                             lambda ds=ds, spec=spec, seed=seed: split_run(ds, spec, seed, D, iid=iid))
                rows.append(row)
                print(f"[{tag}] split {ds} {spec[:60]} s{seed}: acc={row['acc']:.4f} olvido={row['forgetting']:.3f} "
                      f"bytes={row['bytes']} {row['seconds']:.0f}s", flush=True)
        if match:
            nb = int(np.mean([r["bytes"] for r in rows if r["bench"] == "split" and r["scenario"] == ds
                              and r["model"] == specs[0]]))
            for base in match:
                sp = f"{base}+bytes={nb}+iters=3"
                for seed in seeds:
                    row = cached(dict(b="split", ds=ds, spec=sp, seed=seed, split=split, **extra),
                                 lambda ds=ds, sp=sp, seed=seed: split_run(ds, sp, seed, D, iid=iid))
                    rows.append(row)
                    print(f"[{tag}] split {ds} {sp} s{seed}: acc={row['acc']:.4f} olvido={row['forgetting']:.3f}",
                          flush=True)


def phase_f6s(a, data):
    """F6, referencia externa: Split-MNIST y Split-Fashion-MNIST por clases, un solo pase."""
    D = split_data(data)["test"]
    rows: list = []
    split_bench([C2], a.seeds, D, rows=rows, tag="f6s", match=("erace", "er"))
    keys = ["acc", "forgetting", "task1", "task2", "task3", "task4", "task5", "bytes", "neurons", "seconds"]
    summary = agg(rows, ("bench", "scenario", "model"), keys)
    for d in summary:
        print(f"  {d['scenario']:8s} {d['model']:45s} " + fmt(d, ["acc", "forgetting"]), flush=True)
    cfg = dict(seeds=a.seeds, tasks=SPLIT, published=PUBLISHED,
               protocol="un solo pase online por las imágenes de entrenamiento de cada tarea (sin las 500 por "
                        "clase de validación), test oficial completo; argmax entre las 10 clases del conjunto",
               note="ER y ER-ACE nuestras: MLP 784-256-20 con reservorio igualado en bytes a c2, lotes de 10, "
                    "3 iteraciones por lote; las cifras publicadas usan más pasadas (ver protocol)")
    save("f6_split", dict(phase="f6s", config=cfg, summary=summary, rows=rows), rows, keys)


CAP_BUDGETS = (1000, 2000, 4000, 8000)             # f6cap0 agrega 0 = sin tope (confirmación opcional)


def phase_f6cap(a, data):
    """Curva de capacidad en Split-Fashion-MNIST (semillas de test 3-5). En f6s c2 pierde
    contra el repaso y su almacén llega al tope de 2000 neuronas en las tres semillas: ¿es
    saturación (recursos) o arquitectura? Presupuesto del almacén 1000, 2000, 4000 y 8000
    neuronas, y sin tope (a 8000 todavía desaloja); ER y ER-ACE con los bytes equivalentes
    en cada punto. Comparte el registro de f6s (el punto de 2000 es c2 tal cual). Regla:
    si c2 sigue perdiendo cuando ya no satura, la pérdida es de arquitectura."""
    _PHASE["name"] = "f6s"
    D = split_data(data)["test"]
    rows: list = []
    budgets = CAP_BUDGETS + ((0,) if a.phase == "f6cap0" else ())
    for n in budgets:
        spec = C2 if n == 2000 else f"{C2}+budget={n}"
        pts: list = []
        split_bench([spec], a.seeds, D, rows=pts, tag="f6cap", match=("erace", "er"), datasets=("fashion",))
        for r in pts:
            fam = r["model"].split("+")[0]
            sat = (r["evicted"] > 0 if "evicted" in r else (n > 0 and r["neurons"] >= n)) if fam == "c2" else False
            rows.append(dict(r, budget=n, family=fam, saturated=float(sat)))
    keys = ["acc", "forgetting", "task1", "task2", "task3", "task4", "task5", "bytes", "neurons", "evicted",
            "saturated", "seconds"]
    summary = agg(rows, ("scenario", "budget", "family"), keys)
    for d in summary:
        print(f"  {d['budget']:5d} {d['family']:6s} " + fmt(d, ["acc", "forgetting", "neurons", "seconds"]), flush=True)
    gap = {n: float(np.mean([r["acc"] for r in rows if r["budget"] == n and r["family"] == "c2"])
                    - max(np.mean([r["acc"] for r in rows if r["budget"] == n and r["family"] == f])
                          for f in ("erace", "er"))) for n in budgets}
    cfg = dict(seeds=a.seeds, budgets=budgets, tasks=SPLIT["fashion"],
               protocol="como f6s: un solo pase online por tarea (sin las 500 por clase de validación), test "
                        "oficial completo, argmax entre las 10 clases; ER/ER-ACE: MLP 784-256-20, lotes de 10, "
                        "3 iteraciones, reservorio uint8 igualado en bytes al c2 de cada punto",
               rule=phase_f6cap.__doc__, gap_c2_minus_best_replay=gap,
               note="budget 0 = sin tope; saturated = 1 si el almacén desalojó alguna vez (en las filas de "
                    "2000, medidas en f6s sin el contador, si terminó con tantas neuronas como su presupuesto); "
                    "evicted = neuronas desalojadas por llegar al tope")
    save("f6_capacidad", dict(phase="f6cap", config=cfg, summary=summary, rows=rows), rows,
         ["budget", "family"] + keys)


def phase_f6iid(a, data):
    """Control sin secuencia en Split-Fashion-MNIST (semillas 3-5): un solo pase por las
    mismas imágenes de entrenamiento mezcladas, c2 y ER / ER-ACE con los mismos bytes.
    Separa el techo del aprendiz (lo que logra cada modelo sin olvido posible) de la
    dinámica continua: si c2 ya pierde contra el repaso sin secuencia, la brecha de f6s
    es del aprendiz y no del olvido."""
    _PHASE["name"] = "f6s"
    D = split_data(data)["test"]
    rows: list = []
    split_bench([C2], a.seeds, D, rows=rows, tag="f6iid", match=("erace", "er"), datasets=("fashion",), iid=True)
    for r in rows:
        r["family"] = r["model"].split("+")[0]; r["order"] = "iid"
    keys = ["acc", "slow_acc", "fast_acc", "task1", "task2", "task3", "task4", "task5", "bytes", "neurons",
            "evicted", "seconds"]
    summary = agg(rows, ("scenario", "order", "family"), keys)
    for d in summary:
        print(f"  iid {d['family']:6s} " + fmt(d, ["acc", "slow_acc", "fast_acc", "task1", "task3", "neurons",
                                                    "seconds"]), flush=True)
    cfg = dict(seeds=a.seeds, rule=phase_f6iid.__doc__,
               protocol="las mismas imágenes de f6s (sin las 500 por clase de validación) en un solo pase, "
                        "mezcladas; test oficial completo, argmax entre las 10 clases",
               compare="consolidacion_f6_split.json (secuencia por tareas)")
    save("f6_iid", dict(phase="f6iid", config=cfg, summary=summary, rows=rows), rows, ["order", "family"] + keys)


def _ridge_probe(Xtr, ytr, Xte, classes, seed: int, lams=(1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)):
    """Sonda lineal (ridge en forma dual, objetivos +-1 por clase) sobre filas dispersas;
    lambda elegido con el 20 % del entrenamiento de la sonda. Devuelve las predicciones."""
    import scipy.sparse as sps
    Xtr = sps.csr_matrix(Xtr); Xte = sps.csr_matrix(Xte)
    Y = np.where(ytr[:, None] == classes[None, :], 1.0, -1.0)
    perm = np.random.default_rng([seed, 31]).permutation(len(ytr)); nv = len(ytr) // 5
    va, tr = perm[:nv], perm[nv:]
    K = (Xtr @ Xtr.T).toarray().astype(np.float64)
    best = (-1.0, lams[0])
    for lam in lams:
        A = np.linalg.solve(K[np.ix_(tr, tr)] + lam * np.eye(len(tr)), Y[tr])
        acc = float(np.mean(classes[np.argmax(K[np.ix_(va, tr)] @ A, axis=1)] == ytr[va]))
        best = max(best, (acc, lam))
    A = np.linalg.solve(K + best[1] * np.eye(len(ytr)), Y)
    P = (Xte @ Xtr.T).toarray() @ A
    return classes[np.argmax(P, axis=1)], best[1]


def split_diag(ds: str, spec: str, seed: int, D, n_small: int = 100, n_tr: int = 300, n_te: int = 500,
               probes: bool = True) -> dict:
    """¿Dónde está el olvido de c2 en Split-Fashion? Mismo flujo que split_run (mismo
    generador: el modelo final es el mismo) y, al terminar cada tarea, una copia de los
    rasgos de V1 y del almacén. Al final, sobre las mismas imágenes de test (n_te por
    clase), exactitud de cada lectura (la proyección sobre V1 = sistema lento; la lectura
    del almacén = sistema rápido; el todo) contra una sonda lineal entrenada aparte
    (n_tr imágenes de entrenamiento por clase, las 10 clases balanceadas) sobre los
    mismos rasgos congelados: los del final y los de justo después de aprender cada tarea.
    Sonda final ~ sonda al aprender y lectura muy por debajo: sesgo de la lectura. Sonda
    final por debajo de la sonda al aprender: deriva de los rasgos. probes=False: sólo las
    lecturas y el sesgo de los errores (sin copias ni sondas)."""
    import copy
    pools, test = D
    enc = encoder()
    tasks = SPLIT[ds]; cls = np.array([c for t in tasks for c in t])
    rng = np.random.default_rng([seed, 555])
    small = {c: [enc(test[c][i].astype(np.float32) / 255) for i in rng.choice(len(test[c]), n_small, replace=False)]
             for c in cls}
    agent = build(spec)(seed)
    agent.on_phase(0)
    net = agent.net
    am = lambda V: int(cls[int(np.argmax(np.asarray(V)[cls]))])

    def three(s):
        V = agent.scores(s)
        Vs, Vq = _parts(net)
        return am(V), am(Vs), am(Vq)

    learn = {"full": {}, "slow": {}, "fast": {}}
    snaps = []
    born: list = []                                      # prototipos de cada tarea al terminarla

    def store_ids(t):
        """Identidad (instante de creación, etiqueta) de las neuronas del almacén cuya etiqueta
        (la guardada en el episodio; si no hay, la preferida por la lectura) es de las clases t."""
        H = net.heads[0]; L = H.layer; n = L.n
        lab = H.ep["y"][:n].astype(np.int64) if H.ep is not None else H.readout.preferred(np.arange(n))
        keep = np.isin(lab, t)
        return set(zip(L.born[:n][keep].tolist(), lab[keep].tolist()))

    t0 = time.time()
    for k, t in enumerate(tasks):
        items = [(c, i) for c in t for i in range(len(pools[c]))]
        for o in rng.permutation(len(items)):
            c, i = items[o]
            agent.sup(enc(pools[c][i].astype(np.float32) / 255), int(c))
        seen = [c for tt in tasks[:k + 1] for c in tt]
        for c in seen:                                   # (las mismas llamadas que split_run)
            r = np.array([three(s) for s in small[c]])
            if c in t:
                for j, name in enumerate(("full", "slow", "fast")):
                    learn[name][int(c)] = float(np.mean(r[:, j] == c))
        if probes:
            snaps.append((copy.deepcopy(net.areas[0]), copy.deepcopy(net.heads[0])))
        born.append(store_ids(t))
    secs = time.time() - t0
    hits = [three(enc(x.astype(np.float32) / 255))[0] == c for c in cls for x in test[c]]
    prng = np.random.default_rng([seed, 777])
    tr = [(c, pools[c][i]) for c in cls for i in prng.choice(len(pools[c]), n_tr, replace=False)]
    te = [(c, test[c][i]) for c in cls for i in prng.choice(len(test[c]), n_te, replace=False)]
    ytr = np.array([c for c, _ in tr]); yte = np.array([c for c, _ in te])
    Xtr_in = [enc(x.astype(np.float32) / 255) for _, x in tr]
    Xte_in = [enc(x.astype(np.float32) / 255) for _, x in te]
    out = dict(full=[], slow=[], fast=[])
    for s in Xte_in:
        f, sl, fa = three(s)
        out["full"].append(f); out["slow"].append(sl); out["fast"].append(fa)
    out = {k: np.array(v) for k, v in out.items()}
    import scipy.sparse as sps

    def v1_rows(area, X):
        rows = []
        for x in X:
            code = area.encode(np.asarray(x, dtype=np.float32).reshape(net.input_shape))
            idx, val = net._proj_input([code])
            rows.append((idx, val))
        area._cache = None
        return rows

    def head_rows(head, X):
        rows, pred = [], []
        for x in X:
            v = head.layer.forward(*head._as_sparse(x))
            h = head._votes(v)
            rows.append((np.asarray(v.winners, dtype=np.int64), np.asarray(h, dtype=np.float32)))
            pred.append(am(head.readout.potentials(v.winners, h)))
        return rows, np.array(pred)

    def mat(rows, dim):
        ind = np.concatenate([r[0] for r in rows]); dat = np.concatenate([r[1] for r in rows])
        ptr = np.concatenate([[0], np.cumsum([len(r[0]) for r in rows])])
        return sps.csr_matrix((dat.astype(np.float64), ind, ptr), shape=(len(rows), dim))

    pr = {}
    pix = lambda X: [(np.flatnonzero(np.ravel(x)), np.ravel(x)[np.flatnonzero(np.ravel(x))] /
                      max(float(np.linalg.norm(np.ravel(x))), 1e-9)) for x in X]
    lams = {}
    head_readout = {}
    if probes:
        pr["pix"], lams["pix"] = _ridge_probe(mat(pix(Xtr_in), 784), ytr, mat(pix(Xte_in), 784), cls, seed)
    for k, (A, H) in enumerate(snaps):
        dim = int(net.proj.W.shape[1])
        p, lam = _ridge_probe(mat(v1_rows(A, Xtr_in), dim), ytr, mat(v1_rows(A, Xte_in), dim), cls, seed)
        pr[f"v1_{k + 1}"] = p; lams[f"v1_{k + 1}"] = lam
        hdim = int(H.layer.n) + 1
        rtr, _ = head_rows(H, Xtr_in); rte, hp = head_rows(H, Xte_in)
        p, lam = _ridge_probe(mat(rtr, hdim), ytr, mat(rte, hdim), cls, seed)
        pr[f"head_{k + 1}"] = p; lams[f"head_{k + 1}"] = lam
        head_readout[k + 1] = hp
    acc = lambda pred, c_set: float(np.mean(pred[np.isin(yte, c_set)] == yte[np.isin(yte, c_set)]))
    row = dict(bench="diag", scenario=ds, model=spec, seed=seed, acc=float(np.mean(hits)), seconds=secs,
               neurons=agent.stats()["neurons"], evicted=int(agent.stats().get("evicted", 0)), lambdas=lams)
    last = np.array(tasks[-1])
    for k, t in enumerate(tasks):                        # supervivencia de los prototipos de cada tarea
        now = store_ids(t)
        row[f"proto_learn_t{k + 1}"] = float(len(born[k]))
        row[f"proto_kept_t{k + 1}"] = float(len(born[k] & now))
        row[f"proto_surv_t{k + 1}"] = float(len(born[k] & now) / max(len(born[k]), 1))
        row[f"proto_end_t{k + 1}"] = float(len(now))
    for k, t in enumerate(tasks):
        tag = f"t{k + 1}"
        for name in ("full", "slow", "fast"):
            row[f"end_{name}_{tag}"] = acc(out[name], t)
            row[f"learn_{name}_{tag}"] = float(np.mean([learn[name][c] for c in t]))
            m = np.isin(yte, t) & (out[name] != yte)
            later = np.array([c for tt in tasks[k + 1:] for c in tt])
            row[f"errlater_{name}_{tag}"] = float(np.mean(np.isin(out[name][m], later))) if m.any() and len(later) else 0.0
            row[f"errlast_{name}_{tag}"] = float(np.mean(np.isin(out[name][m], last))) if m.any() else 0.0
        if not probes:
            continue
        row[f"probe_pix_{tag}"] = acc(pr["pix"], t)
        row[f"probe_v1_end_{tag}"] = acc(pr[f"v1_{len(tasks)}"], t)
        row[f"probe_v1_learn_{tag}"] = acc(pr[f"v1_{k + 1}"], t)
        row[f"probe_head_end_{tag}"] = acc(pr[f"head_{len(tasks)}"], t)
        row[f"probe_head_learn_{tag}"] = acc(pr[f"head_{k + 1}"], t)
        row[f"readout_head_end_{tag}"] = acc(head_readout[len(tasks)], t)
    old = [f"t{k + 1}" for k in range(len(tasks) - 1)]
    for key in [k[:-3] for k in list(row) if k.endswith("_t1")]:
        row[f"{key}_old"] = float(np.mean([row[f"{key}_{t}"] for t in old]))
    return row


DIAG_KEYS = ["acc", "end_full_old", "end_slow_old", "end_fast_old", "learn_full_old", "learn_slow_old",
             "learn_fast_old", "probe_v1_end_old", "probe_v1_learn_old", "probe_head_end_old",
             "probe_head_learn_old", "readout_head_end_old", "probe_pix_old", "errlater_full_old",
             "errlater_slow_old", "errlater_fast_old", "errlast_slow_old", "errlast_fast_old",
             "end_full_t5", "end_slow_t5", "end_fast_t5", "neurons", "evicted", "seconds"]


DIAG_SEEDS = (10, 11, 12)


def phase_f6diag(a, data):
    """Diagnóstico de la causa del olvido de c2 en Split-Fashion antes de tocar nada (ver
    split_diag). Corre en el split de validación (500 imágenes por clase fuera del
    entrenamiento; semillas 10, 11 y 12), para que lo que se decida arreglar a partir de
    acá no salga de mirar el test. Regla fijada antes de medir, sobre las tareas
    viejas (1-4): si la sonda sobre los rasgos finales conserva lo viejo (cae menos de 0,03
    respecto de la sonda justo después de aprenderlo) y la lectura queda muy por debajo de
    la sonda, el olvido es sesgo de la lectura hacia lo reciente; si la sonda también cae
    0,03 o más, es deriva de los rasgos. Se mira por separado el sistema lento (V1 +
    proyección) y el rápido (almacén + su lectura)."""
    D = split_data(data)["val"]
    rows: list = []
    for seed in DIAG_SEEDS:
        row = cached(dict(b="diag", ds="fashion", spec=C2, seed=seed, split="val"),
                     lambda seed=seed: split_diag("fashion", C2, seed, D))
        rows.append(row)
        print(f"[f6diag] s{seed}: acc={row['acc']:.4f} " + " ".join(f"{k}={row[k]:.3f}" for k in DIAG_KEYS[1:18]),
              flush=True)
    keys = DIAG_KEYS + [k for k in rows[0] if k.startswith(("end_", "learn_", "probe_", "readout_", "err"))
                        and not k.endswith("_old") and k not in DIAG_KEYS]
    summary = agg(rows, ("bench", "scenario", "model"), keys)
    for d in summary:
        print("  " + fmt(d, DIAG_KEYS[:18]), flush=True)
    cfg = dict(seeds=DIAG_SEEDS, split="val", rule=phase_f6diag.__doc__, method=split_diag.__doc__,
               probe="ridge dual con objetivos +-1, lambda en {1e-3..100} elegido con el 20 % del entrenamiento "
                     "de la sonda; 300 imágenes de entrenamiento por clase (las 10), 500 de test por clase",
               note="readout_head_end = la lectura del almacén sobre los mismos rasgos que su sonda (pase sin "
                    "contexto); end_fast = el sistema rápido dentro del modelo")
    save("f6_diagnostico", dict(phase="f6diag", config=cfg, summary=summary, rows=rows), rows, keys)


ACE = "+proj.ace=true"
PROTECT = "+head.protect=true+readout.active_window=200"
FIX_CANDS = {"competencia entre presentes en la proyección (ace)": ACE,
             "almacén: proteger lo consolidado de clases ausentes (protect)": PROTECT}


def phase_f6fix(a, data):
    """Hipótesis que salen del diagnóstico (f6diag, en validación): los rasgos de V1 conservan
    lo viejo y la proyección lo pierde, con los errores yendo a clases más nuevas. La
    proyección de c2 ya no deprime a las clases ausentes (active_window=200), pero su error
    positivo usa la competencia contra todas las salidas: una clase ausente parecida baja
    p(objetivo) y la fila nueva crece sobre los rasgos compartidos.
    Candidatos (locales):
      ace      para lo que llega, la competencia de la proyección se resuelve sólo entre
               las clases presentes (entropía cruzada enmascarada de ER-ACE); el repaso
               sigue con el error completo.
      protect  en el almacén, las ganadoras comprometidas con una clase ausente no cambian
               ni su lectura ni sus pesos (proteger lo consolidado; pedido por si el almacén
               pierde rasgos: ver la supervivencia de prototipos y su sonda en f6diag).
    1) Validación (Split-Fashion, split de validación, semillas 10-12), regla fijada antes
       de mirar: se adopta el candidato de mayor exactitud media si supera a c2; si los dos
       la superan, se prueba también la suma y se queda el mejor de los tres.
    2) Lo adoptado se prueba una sola vez en test (semillas 3-5) en Split-Fashion y
       Split-MNIST, contra c2 y ER / ER-ACE de f6s (ninguno de los dos agrega estado)."""
    _PHASE["name"] = "f6diag"
    V = split_data(data)["val"]
    vrows: list = []

    def run(spec):
        for seed in DIAG_SEEDS:
            key = dict(b="diag", ds="fashion", spec=spec, seed=seed, split="val", probes=False)
            row = cached(key, lambda spec=spec, seed=seed: split_diag("fashion", spec, seed, V, probes=False))
            vrows.append(row)
            print(f"[f6fix] val {spec} s{seed}: acc={row['acc']:.4f} " + " ".join(
                f"{k}={row[k]:.3f}" for k in ("end_full_old", "end_slow_old", "end_fast_old", "learn_slow_old",
                                             "errlater_slow_old", "proto_surv_old", "end_full_t5")), flush=True)
        return float(np.mean([r["acc"] for r in vrows if r["model"] == spec]))

    score = {"c2": run(C2)}
    for name, mod in FIX_CANDS.items():
        score[name] = run(C2 + mod)
    better = [n for n in FIX_CANDS if score[n] > score["c2"]]
    mods = dict(FIX_CANDS)
    if len(better) == 2:
        mods["ace + protect"] = ACE + PROTECT
        score["ace + protect"] = run(C2 + ACE + PROTECT)
        better.append("ace + protect") if score["ace + protect"] > score["c2"] else None
    adopted = max(better, key=lambda n: score[n]) if better else None
    vkeys = ["acc", "end_full_old", "end_slow_old", "end_fast_old", "learn_full_old", "learn_slow_old",
             "learn_fast_old", "errlater_full_old", "errlater_slow_old", "errlast_slow_old", "proto_surv_old",
             "proto_learn_old", "proto_kept_old", "proto_end_old", "end_full_t5", "end_slow_t5", "end_fast_t5",
             "neurons", "evicted", "seconds"]
    vsum = agg(vrows, ("bench", "scenario", "model"), vkeys)
    for d in vsum:
        print(f"  val {d['model'][:60]:60s} " + fmt(d, vkeys[:11]), flush=True)
    out = dict(phase="f6fix", adopted=adopted is not None, adopted_name=adopted,
               adopted_mod=mods[adopted] if adopted else "", scores=score, candidates=mods,
               rule=phase_f6fix.__doc__, val_seeds=DIAG_SEEDS, validation=dict(summary=vsum, rows=vrows))
    if adopted:
        _PHASE["name"] = "f6s"
        T = split_data(data)["test"]
        rows: list = []
        split_bench([C2 + mods[adopted]], a.seeds, T, rows=rows, tag="f6fix")
        ref = json.loads((RESULTS / "consolidacion_f6_split.json").read_text())["rows"]
        rows += [dict(r, reference="f6s") for r in ref]
        keys = ["acc", "forgetting", "slow_acc", "fast_acc", "task1", "task2", "task3", "task4", "task5", "bytes",
                "neurons", "evicted", "seconds"]
        out["test"] = dict(seeds=a.seeds, summary=agg(rows, ("bench", "scenario", "model"), keys), rows=rows)
        for d in out["test"]["summary"]:
            print(f"  test {d['scenario']:8s} {d['model'][:60]:60s} " + fmt(d, ["acc", "forgetting"]), flush=True)
    (RESULTS / "consolidacion_f6_arreglo.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"[f6fix] puntajes de validación: {score}; adoptado: {adopted}", flush=True)


# ====================================================================== F7
VAL_SEEDS = (10, 11)
CAUSES = "+head.causes=true+head.cause_tau=500"
F7_BASE = C2 + STORED + OWN


def pair_rows(spec, seeds, data, *, tag, split, rows, cd=True, swap=True, chain=False, rename=False):
    """CD y cambio de etiqueta (y chainF) con el mismo modelo y el split pedido (reanudable)."""
    def cd_row(spec, seed):
        r = run_scenario("CD", spec, seed, data)
        row = scenario_row("CD", spec, seed, r); row["split"] = split
        row.update({f"c_{k}": v for k, v in cause_counters(r).items()})
        return row

    def sw_row(spec, seed):
        r = run_scenario("drift", spec, seed, data, phases=DRIFT)
        row = drift_row(spec, seed, r); row["split"] = split
        row.update({f"c_{k}": v for k, v in cause_counters(r).items()})
        return row

    def ch_row(spec, seed):
        r = run_scenario("chainF", spec, seed, data)
        row = scenario_row("chainF", spec, seed, r); row["split"] = split
        row.update({f"c_{k}": v for k, v in cause_counters(r).items()})
        return row

    def rn_row(spec, seed):
        r = run_scenario("rename", spec, seed, data, phases=RENAME)
        row = drift_row(spec, seed, r, changed=(10,), kept=(11, 12, 13), scenario="rename10_18")
        row["split"] = split
        row.update({f"c_{k}": v for k, v in cause_counters(r).items()})
        return row

    for seed in seeds:
        if cd:
            row = cached(dict(b="interf", sc="CD", spec=spec, seed=seed, split=split), lambda: cd_row(spec, seed))
            rows.append(row)
            print(f"[{tag}] {split} CD {spec[len(C2):]} s{seed}: " + " ".join(
                f"{k}={row[k]:.3f}" for k in ("old", "new", "all", "min", "slow_all") if k in row) +
                f" causas={[row.get('c_' + k) for k in ('relabeled', 'protected', 'new_causes')]}", flush=True)
        if swap:
            row = cached(dict(b="drift", sc="swap", spec=spec, seed=seed, split=split), lambda: sw_row(spec, seed))
            rows.append(row)
            print(f"[{tag}] {split} cambio {spec[len(C2):]} s{seed}: " + " ".join(
                f"{k}={row[k]:.3f}" for k in ("full_swapped_mid", "full_swapped_end", "full_kept_end",
                                                "full_kept_drop")) +
                f" causas={[row.get('c_' + k) for k in ('relabeled', 'protected', 'new_causes')]}", flush=True)
        if chain:
            row = cached(dict(b="interf", sc="chainF", spec=spec, seed=seed, split=split), lambda: ch_row(spec, seed))
            rows.append(row)
            print(f"[{tag}] {split} chainF {spec[len(C2):]} s{seed}: " + " ".join(
                f"{k}={row[k]:.3f}" for k in ("old", "new", "all", "min")), flush=True)
        if rename:
            row = cached(dict(b="drift", sc="rename", spec=spec, seed=seed, split=split), lambda: rn_row(spec, seed))
            rows.append(row)
            print(f"[{tag}] {split} renombre {spec[len(C2):]} s{seed}: " + " ".join(
                f"{k}={row[k]:.3f}" for k in ("full_swapped_mid", "full_swapped_end", "full_kept_end")), flush=True)


def cause_counters(r) -> dict:
    return {k: r.get("causes", {}).get(k, 0) for k in ("relabeled", "protected", "new_causes", "superseded", "reassigned",
                                                        "silenced")}


def val_score(rows, spec) -> float:
    """Criterio fijado antes de mirar resultados: media de cinco números de validación,
    CD (todas, viejas) y cambio de etiqueta (a los 200 pasos, al final, vecinos al final)."""
    cd = [r for r in rows if r["bench"] == "interf" and r["model"] == spec]
    sw = [r for r in rows if r["bench"] == "drift" and r["model"] == spec]
    vals = [np.mean([r["all"] for r in cd]), np.mean([r["old"] for r in cd]),
            np.mean([r["full_swapped_mid"] for r in sw]), np.mean([r["full_swapped_end"] for r in sw]),
            np.mean([r["full_kept_end"] for r in sw])]
    return float(np.mean(vals))


SWEEP_A = {"sin causas": "",
           "causas": CAUSES,
           "causas, corrimiento 0.06": CAUSES + "+head.cause_shift=0.06",
           "causas, racha 2": CAUSES + "+head.cause_streak=2",
           "causas, ritmo 0.5": CAUSES + "+head.cause_rho=0.5",
           "causas sin proteger el lento": CAUSES + "+top.cause_slow=false",
           "sólo proteger (nunca reconsolidar)": CAUSES + "+head.cause_shift=-9"}
SWEEP_B = {
    "recuerdo de respaldo (F1)": "+top.recall=fallback+top.recall_gain=0.5",
    "esquema congelado (F2)": "+top.schema=gate+top.schema_frozen=500",
    "autoexamen con margen (F4)": UNI + EQUAL + "+top.active_margin=0.5",
    "contraste (F4)": "+top.replay_contrast=true",
    "sueño micro priorizado (F5)": MICRO + "+top.sleep_focus=weak",
}


def phase_f7a(a, data):
    """Selección en validación (semillas 10 y 11, split de validación): primero la
    variante de causas latentes, después cada arreglo encima de la mejor, y por último
    la suma de los arreglos que mejoraron el criterio."""
    D = split_data(data)["val"]
    rows: list = []
    scores = {}
    for name, mod in SWEEP_A.items():
        pair_rows(F7_BASE + mod, VAL_SEEDS, D, tag="f7a", split="val", rows=rows)
        scores[F7_BASE + mod] = val_score(rows, F7_BASE + mod)
        print(f"[f7a] puntaje {name}: {scores[F7_BASE + mod]:.4f}", flush=True)
    best_a = max((F7_BASE + m for m in SWEEP_A.values()), key=lambda sp: scores[sp])
    good = []
    for name, mod in SWEEP_B.items():
        sp = best_a + mod
        pair_rows(sp, VAL_SEEDS, D, tag="f7a", split="val", rows=rows)
        scores[sp] = val_score(rows, sp)
        print(f"[f7a] puntaje {name}: {scores[sp]:.4f} (base {scores[best_a]:.4f})", flush=True)
        if scores[sp] > scores[best_a]:
            good.append(mod)
    chosen = best_a
    if len(good) > 1:
        sp = best_a + "".join(good)
        pair_rows(sp, VAL_SEEDS, D, tag="f7a", split="val", rows=rows)
        scores[sp] = val_score(rows, sp)
        print(f"[f7a] puntaje combinado: {scores[sp]:.4f}", flush=True)
        cands = [best_a + m for m in good] + [sp]
        chosen = max(cands, key=lambda c: scores[c])
    elif good:
        chosen = best_a + good[0]
    keys = sorted({k for r in rows for k in r if isinstance(r[k], (int, float)) and k != "seed"})
    summary = agg(rows, ("bench", "scenario", "model"), keys)
    out = dict(phase="f7a", chosen=chosen, best_causes=best_a, improving_fixes=good, scores=scores,
               score_definition="media de: CD todas, CD viejas, cambio a los 200 pasos, cambio al final, "
                                "vecinos al final (todo en validación)",
               config=dict(val_seeds=VAL_SEEDS, val_per_class=VAL_N, sweep_a=SWEEP_A, sweep_b=SWEEP_B,
                           base=F7_BASE),
               summary=summary, rows=rows)
    (RESULTS / "consolidacion_f7_validacion.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"[f7a] elegido: {chosen}", flush=True)


def overlap(net, test, pairs=((10, 16), (12, 14), (10, 12), (14, 16), (10, 13)), n=200, seed=0) -> dict:
    """¿La representación superpone clases parecidas? Coseno entre las medias de clase
    (vectores normalizados) en píxeles y en el código de V1, y redundancia del diccionario
    de V1 (coseno máximo medio de cada rasgo con otro). Nota cruzada de la ronda de
    predicción: V1 muy redundante."""
    enc = encoder()
    rng = np.random.default_rng([seed, 99])
    cls = sorted({c for p in pairs for c in p})
    mp, mv = {}, {}
    for c in cls:
        P, Vv = [], []
        for i in rng.choice(len(test[c]), n, replace=False):
            x = enc(test[c][i].astype(np.float32) / 255)
            p = x.ravel(); P.append(p / max(np.linalg.norm(p), 1e-9))
            code = net.areas[0].encode(np.asarray(x, dtype=np.float32).reshape(net.input_shape)).ravel()
            net.areas[0]._cache = None
            Vv.append(code / max(np.linalg.norm(code), 1e-9))
        mp[c] = np.mean(P, axis=0); mv[c] = np.mean(Vv, axis=0)
    cosm = lambda a, b: float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9))
    out = {f"pix_{a}_{b}": cosm(mp[a], mp[b]) for a, b in pairs}
    out.update({f"v1_{a}_{b}": cosm(mv[a], mv[b]) for a, b in pairs})
    A = net.areas[0]; W = A.W[:A.n][A.alive[:A.n]]
    if len(W) > 1:
        S = W @ W.T; np.fill_diagonal(S, -1.0)
        out["v1_redundancy"] = float(S.max(axis=1).mean())
    return out


FIXES = "+top.replay_contrast=true" + MICRO + "+top.sleep_focus=weak"
PARALLEL = "+head.cause_mode=parallel"
FINAL_CANDS = {"sin causas": "",
               "causas (reescribir)": CAUSES,
               "causas (reescribir), sin antigüedad": CAUSES + "+head.cause_est=0",
               "causas (paralelo)": CAUSES + PARALLEL,
               "causas (paralelo), sin antigüedad": CAUSES + PARALLEL + "+head.cause_est=0"}


def phase_f7a2(a, data):
    """Selección final en validación (semillas 10 y 11) con el objetivo duro como
    restricción y los cuatro casos a la vez: interferencia CD, cambio de etiqueta entre
    nombres establecidos (10 <-> 12), clases parecidas que llegan de a una (chainF) y el
    caso adversarial inverso, una clase que pasa a llamarse con un nombre recién aparecido
    (10 -> 18). El primer barrido (consolidacion_f7_validacion_barrido1.json) eligió por
    un promedio que cambiaba viejas de CD por velocidad y no miraba chainF. Regla:
      factible  CD todas >= sin causas - 0,01; CD viejas >= 0,80; chainF todas >= sin
                causas - 0,01; vecinos del cambio de etiqueta >= sin causas - 0,01
      se elige  el factible con mayor media de la exactitud de lo que cambió de nombre
                (a los 200 pasos y al final, en 10 <-> 12 y en 10 -> 18); si ninguno es
                factible, el de menor violación total. Después se prueban encima los dos
                arreglos que mejoraron en el primer barrido (contraste + sueño priorizado)
                y se quedan si siguen siendo factibles y mejoran ese objetivo."""
    D = split_data(data)["val"]
    rows: list = []
    table = {}

    def measure(name, sp):
        pair_rows(sp, VAL_SEEDS, D, tag="f7a2", split="val", rows=rows, chain=True, rename=True)
        mine = [r for r in rows if r["model"] == sp]
        cd = [r for r in mine if r["bench"] == "interf" and r["scenario"] == "CD"]
        ch = [r for r in mine if r["bench"] == "interf" and r["scenario"] == "chainF"]
        sw = [r for r in mine if r["bench"] == "drift" and r["scenario"] == "swap10_12"]
        rn = [r for r in mine if r["bench"] == "drift" and r["scenario"] == "rename10_18"]
        f = lambda rs, k: float(np.mean([r.get(k, 0.0) for r in rs]))
        t = dict(spec=sp, cd_all=f(cd, "all"), cd_old=f(cd, "old"), cd_new=f(cd, "new"),
                 chain_all=f(ch, "all"), chain_old=f(ch, "old"), swap_mid=f(sw, "full_swapped_mid"),
                 swap_end=f(sw, "full_swapped_end"), kept=f(sw, "full_kept_end"),
                 rename_mid=f(rn, "full_swapped_mid"), rename_end=f(rn, "full_swapped_end"),
                 rename_kept=f(rn, "full_kept_end"),
                 relabel_cd=f(cd, "c_relabeled"), relabel_chain=f(ch, "c_relabeled"),
                 superseded_cd=f(cd, "c_superseded"), superseded_chain=f(ch, "c_superseded"))
        t["objective"] = float(np.mean([t["swap_mid"], t["swap_end"], t["rename_mid"], t["rename_end"]]))
        table[name] = t
        print(f"[f7a2] {name}: " + " ".join(f"{k}={v:.3f}" for k, v in t.items() if k != "spec"), flush=True)

    def judge():
        base = table["sin causas"]
        for t in table.values():
            t["violation"] = (max(0.0, base["cd_all"] - 0.01 - t["cd_all"]) + max(0.0, 0.80 - t["cd_old"])
                              + max(0.0, base["chain_all"] - 0.01 - t["chain_all"])
                              + max(0.0, base["kept"] - 0.01 - t["kept"]))
            t["feasible"] = t["violation"] == 0.0
        feas = [n for n, t in table.items() if t["feasible"]]
        if feas:
            return feas, max(feas, key=lambda n: table[n]["objective"])
        return feas, min(table, key=lambda n: (table[n]["violation"], -table[n]["objective"]))

    for name, mod in FINAL_CANDS.items():
        measure(name, F7_BASE + mod)
    feas, best = judge()
    if best != "sin causas":
        measure(best + " + contraste + sueño priorizado", table[best]["spec"] + FIXES)
        feas, best = judge()
    keys = sorted({k for r in rows for k in r if isinstance(r[k], (int, float)) and k != "seed"})
    out = dict(phase="f7a2", chosen=table[best]["spec"], chosen_name=best, feasible=feas, table=table,
               rule=phase_f7a2.__doc__, first_sweep="consolidacion_f7_validacion_barrido1.json",
               config=dict(val_seeds=VAL_SEEDS, val_per_class=VAL_N, candidates=FINAL_CANDS, base=F7_BASE,
                           scenarios=dict(CD=SCENARIOS["CD"], chainF=SCENARIOS["chainF"], swap=DRIFT, rename=RENAME)),
               summary=agg(rows, ("bench", "scenario", "model"), keys), rows=rows)
    (RESULTS / "consolidacion_f7_validacion.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"[f7a2] factibles: {feas}; elegido: {best}: {table[best]['spec']}", flush=True)


def chosen_spec() -> str:
    return json.loads((RESULTS / "consolidacion_f7_validacion.json").read_text())["chosen"]


def ablations(spec: str) -> dict:
    """Quitar de a uno los componentes que el elegido agrega sobre c2."""
    mods = spec[len(C2):].split("+")[1:]
    groups = {"etiquetas guardadas": ["top.stored_labels=true"], "error propio del lento": ["top.slow_error=own"]}
    causes = [m for m in mods if m.startswith("head.cause") or m.startswith("top.cause_")]
    if causes:
        groups["causas latentes"] = causes
    for name, mod in SWEEP_B.items():
        parts = mod.split("+")[1:]
        if parts and all(p in mods for p in parts):
            groups[name] = parts
    out = {}
    for name, parts in groups.items():
        keep = [m for m in mods if m not in parts]
        if len(keep) < len(mods):
            out[f"sin {name}"] = C2 + "".join("+" + m for m in keep)
    return out


F7_TEST_SEEDS = (3, 4, 5)
CONTAMINATION = ("Semillas de test 0 y 1 contaminadas para F7: una elección anterior (primer barrido: "
                 "corrimiento 0,06 + contraste + sueño priorizado, sin cause_est) llegó a correr en test "
                 "con las semillas 0 (CD, cambio de etiqueta, chainF) y 1 (CD, cambio de etiqueta) y se "
                 "vieron esos números (CD 0,825 / 0,755; chainF 0,622) antes de descartarla; ese vistazo "
                 "motivó mirar chainF y agregar cause_est. Por eso todas las pruebas de F7 usan las "
                 "semillas nuevas 3, 4 y 5 (la 2 se descarta por prudencia) y corren una sola vez sobre "
                 "lo elegido en validación (semillas 10 y 11).")


def phase_f7b(a, data):
    """Prueba (split oficial de test, semillas nuevas 3-5; ver CONTAMINATION) de la
    configuración elegida en validación, contra c2 y ER-ACE con los mismos bytes, con
    ablaciones: interferencia CD, cambio de etiqueta 10 <-> 12, chainF y renombre 10 -> 18
    con la misma configuración."""
    D = split_data(data)["test"]
    spec = chosen_spec()
    rows: list = []
    for sp in (spec, C2, spec + ACE, C2 + ACE):      # ace (f6fix) también fuera de Split
        pair_rows(sp, a.seeds, D, tag="f7b", split="test", rows=rows, chain=True, rename=True)
    nb = int(np.mean([r["bytes"] for r in rows if r["bench"] == "interf" and r["scenario"] == "CD"
                      and r["model"] == spec]))
    er = f"erace+bytes={nb}+iters=3"
    pair_rows(er, a.seeds, D, tag="f7b", split="test", rows=rows, chain=True, rename=True)
    abl = {} if a.no_ref else ablations(spec)       # --no-ref: sin ablaciones ni superposición
    for name, sp in abl.items():                     # (chainF sólo para el elegido y las referencias)
        pair_rows(sp, a.seeds, D, tag="f7b", split="test", rows=rows)
    ov = []
    s0 = a.seeds[0]
    for sp in (() if a.no_ref else (spec, C2)):     # diagnóstico de representación (primera semilla de test)
        def go(sp=sp):
            r = run_scenario("CD", sp, s0, D, keep_agent=True)
            return dict(bench="overlap", scenario="CD", model=sp, seed=s0, **overlap(r["agent"].net, D[1]))
        ov.append(cached(dict(b="overlap", spec=sp, seed=s0, split="test"), go))
        print(f"[f7b] superposición {sp[len(C2):]}: " + " ".join(f"{k}={v:.3f}" for k, v in ov[-1].items()
                                                                if isinstance(v, float)), flush=True)
    for r in rows:
        r.setdefault("split", "test")
    rows += ov
    cfg = dict(seeds=a.seeds, chosen=spec, erace=er, ablations=abl, contamination=CONTAMINATION,
               ace_variants=[spec + ACE, C2 + ACE],
               protocol="entrenamiento sin las 500 imágenes por clase de validación; evaluación en test, "
                        "una sola vez, sobre la configuración elegida en f7a2",
               rename=RENAME,
               drift=DRIFT, interference={k: SCENARIOS[k] for k in ("CD", "chainF")})
    finish("f7b", rows, {}, cfg)


def phase_f7x(a, data):
    """Referencia externa para el elegido: Split-MNIST y Split-Fashion-MNIST por clases
    (las de c2, ER y ER-ACE están en consolidacion_f6_split.json)."""
    D = split_data(data)["test"]
    spec = chosen_spec()
    rows: list = []
    split_bench([spec], a.seeds, D, rows=rows, tag="f7x", match=("erace",))
    keys = ["acc", "forgetting", "slow_acc", "fast_acc", "task1", "task2", "task3", "task4", "task5", "bytes",
            "neurons", "evicted", "seconds"]
    summary = agg(rows, ("bench", "scenario", "model"), keys)
    for d in summary:
        print(f"  {d['scenario']:8s} {d['model'][-60:]:60s} " + fmt(d, ["acc", "forgetting"]), flush=True)
    cfg = dict(seeds=a.seeds, chosen=spec, tasks=SPLIT, published=PUBLISHED,
               protocol="un solo pase online por tarea (sin las 500 por clase de validación), test oficial "
                        "completo; argmax entre las 10 clases del conjunto")
    save("f7_split", dict(phase="f7x", config=cfg, summary=summary, rows=rows), rows, keys)


def stream_spec() -> str:
    """Configuración para los flujos largos: la elegida en CD/cambio de etiqueta, con el
    ajuste de plasticidad elegido en validación (ver phase_f7k)."""
    p = RESULTS / "consolidacion_f7_plasticidad.json"
    return json.loads(p.read_text())["chosen"] if p.exists() else chosen_spec()


def phase_f7k(a, data):
    """Flujo continuo reducido (escala 0,1).
    1) Validación (semillas 10 y 11): la plasticidad tardía bajaba con slow_error="own"
       (f1b: 0,932 de una red nueva). Candidatos: el elegido, el elegido con sueño en
       micro-fases y renormalización, el elegido con el error conjunto y, si f6fix
       adoptó un arreglo, el elegido con ese arreglo. Criterio fijado
       antes de mirar: final - olvido + min(plasticidad, 1).
    2) Test (semillas nuevas 3-5): el ganador contra c2 y ER-ACE con los mismos bytes."""
    S = split_data(data)
    base = chosen_spec()
    cands = {"elegido": base}
    if "sleep_every" in base:
        cands["elegido + renormalización"] = _with_mod(base, "top.sleep_downscale", 0.1)
    else:
        cands["elegido + sueño micro y renormalización"] = base + MICRO + "+top.sleep_downscale=0.1"
    if "top.slow_error=own" in base:
        cands["elegido con error conjunto"] = base.replace("+top.slow_error=own", "")
    fix = RESULTS / "consolidacion_f6_arreglo.json"
    if fix.exists() and json.loads(fix.read_text()).get("adopted"):    # arreglo adoptado en f6fix
        fx = json.loads(fix.read_text())
        cands[f"elegido + {fx['adopted_name']}"] = base + fx["adopted_mod"]
    vrows: list = []
    scores = {}
    for name, sp in cands.items():
        continual((sp.replace(C2, CONT, 1),), VAL_SEEDS, S["val"], scale=0.1, n_eval=30, log_rows=vrows,
                  tag="f7k-val", split="val")
        rs = [r for r in vrows if r["model"] == sp.replace(C2, CONT, 1)]
        scores[name] = float(np.mean([r["final_clean_known"] - r["forget_clean"] + min(r["plasticity_ratio"], 1.0)
                                      for r in rs]))
        print(f"[f7k] validación {name}: {scores[name]:.4f} " +
              " ".join(f"{k}={np.mean([r[k] for r in rs]):.3f}" for k in
                       ("final_clean_known", "forget_clean", "plasticity_ratio", "sim_after_D")), flush=True)
    best = max(cands, key=lambda k: scores[k])
    spec = cands[best]
    (RESULTS / "consolidacion_f7_plasticidad.json").write_text(json.dumps(dict(
        chosen=spec, chosen_name=best, candidates=cands, scores=scores, val_seeds=VAL_SEEDS,
        score="final_clean_known - forget_clean + min(plasticity_ratio, 1), flujo x0,1, split de validación",
        rows=vrows, summary=agg(vrows, ("bench", "scenario", "model"), CONT_KEYS)), indent=1, default=float))
    D = S["test"]
    rows: list = []
    cont = spec.replace(C2, CONT, 1)
    continual((cont, CONT), a.seeds, D, scale=0.1, n_eval=30, log_rows=rows, tag="f7k", split="test")
    nbc = int(np.mean([r["bytes_end"] for r in rows if r["bench"] == "continual" and r["model"] == cont]))
    continual((f"erace+bytes={nbc}+iters=3",), a.seeds, D, scale=0.1, n_eval=30, log_rows=rows, tag="f7k",
              split="test")
    cfg = dict(seeds=a.seeds, chosen=cont, chosen_name=best, validation_scores=scores, erace_bytes=nbc,
               reductions="flujo continuo a escala 0,1 con tc=0.1 y presupuesto 500 (como en f0); "
                          "entrenamiento sin las imágenes de validación")
    finish("f7k", rows, {}, cfg)


def _with_mod(spec: str, key: str, value) -> str:
    """spec con la opción `key` (p. ej. "top.replay" o "budget") reemplazada por `value`."""
    mods = [m for m in spec.split("+")[1:] if m.split("=")[0] != key]
    return "+".join([spec.split("+")[0]] + mods + [f"{key}={value}"])


def phase_f7s(a, data):
    """Escalado (regla del proyecto: «límite de hardware» sólo si la exactitud sigue
    subiendo con los recursos): CD con el elegido variando neuronas del almacén, repasos
    por paso y datos por fase (4 escalas cada uno, 3 semillas, test)."""
    D = split_data(data)["test"]
    spec = chosen_spec()
    rows: list = []
    axes = {"neuronas": [("budget", n, None) for n in (250, 500, 1000, 2000)],
            "repasos": [("top.replay", r, None) for r in (0.5, 1, 2, 4)],
            "datos": [(None, n, n) for n in (750, 1500, 3000, 6000)]}
    for axis, pts in axes.items():
        for key, val, steps in pts:
            sp = _with_mod(spec, key, val) if key else spec
            phases = [(cls, steps) for cls, _ in SCENARIOS["CD"]] if steps else None
            for seed in a.seeds:
                def go(sp=sp, seed=seed, phases=phases):
                    r = run_scenario("CD", sp, seed, D, phases=phases)
                    return scenario_row("CD", sp, seed, r, phases)
                row = cached(dict(b="scale", axis=axis, spec=sp, steps=steps, seed=seed, split="test"), go)
                row = dict(row, axis=axis, scale_value=val)
                rows.append(row)
                print(f"[f7s] {axis}={val} s{seed}: " + " ".join(f"{k}={row[k]:.3f}" for k in
                      ("all", "old", "new", "slow_all") if k in row) + f" n={row.get('neurons')}", flush=True)
    keys = ["all", "old", "new", "min", "slow_all", "fast_all", "neurons", "replays", "seconds"]
    summary = agg(rows, ("axis", "scale_value"), keys)
    for d in summary:
        print(f"  {d['axis']:8s} {d['scale_value']:>6} " + fmt(d, ["all", "old", "new", "slow_all", "neurons"]), flush=True)
    cfg = dict(seeds=a.seeds, chosen=spec, axes={k: [p[1] for p in v] for k, v in axes.items()},
               rule="si la curva sigue subiendo en la última escala, el límite es de recursos; si se aplana, "
                    "es de arquitectura",
               note="datos = pasos por fase de CD (750 a 6000); repasos por paso; presupuesto de neuronas del almacén")
    save("f7_escalado", dict(phase="f7s", config=cfg, summary=summary, rows=rows), rows, keys)


def phase_f7c(a, data):
    """Criterio del proyecto: flujo completo de 200 000 pasos, elegido contra ER-ACE con
    los mismos bytes (3 semillas). Si lo elegido en f7k no trae `ace` (f6fix), se mide
    también con `ace`: el criterio se juzga para los dos, sin elegir con el test.
    --no-ref: sólo las corridas de la red (para lanzar una semilla por proceso); la
    referencia se corre al final, con los bytes medios de las tres semillas."""
    D = split_data(data)["test"]
    spec = stream_spec()
    specs = [spec] + ([spec + ACE] if ACE not in spec else [])
    rows: list = []
    continual(specs, a.seeds, D, scale=1.0, n_eval=30, log_rows=rows, tag="f7c", split="test")
    if a.no_ref:
        return
    nb = int(np.mean([r["bytes_end"] for r in rows if r["model"] == spec]))
    continual((f"erace+bytes={nb}+iters=3",), a.seeds, D, scale=1.0, n_eval=30, log_rows=rows, tag="f7c", split="test")
    cfg = dict(seeds=a.seeds, chosen=spec, measured=specs, erace_bytes=nb, scale=1.0, steps=200000,
               criterion="exactitud final >= ER-ACE y olvido <= ER-ACE",
               protocol="entrenamiento sin las 500 imágenes por clase de validación; evaluación en test "
                        "(30 imágenes por clase y contexto)")
    finish("f7c", rows, {}, cfg)


# ====================================================================== F8: olvido residual con ace
F8_SPECS = {"c2+ace": C2 + ACE, "c2+ace, replay=3 (sonda de dosis)": C2 + ACE + "+replay=3"}
F8_SEEDS = (10, 11, 12)


def _fit_offsets(Z, y, iters: int = 300, lr: float = 0.5) -> np.ndarray:
    """Sesgo por clase de oráculo: b que minimiza la entropía cruzada de softmax(Z + b)
    (convexa en b), por descenso de gradiente. Z ya escalado por la temperatura."""
    b = np.zeros(Z.shape[1])
    Y = np.eye(Z.shape[1])[y]
    for _ in range(iters):
        L = Z + b; L = L - L.max(axis=1, keepdims=True)
        P = np.exp(L); P /= P.sum(axis=1, keepdims=True)
        b -= lr * (P - Y).mean(axis=0)
    return b


def _readout_diag(Z: np.ndarray, y: np.ndarray, tasks, prefix: str, seed: int) -> dict:
    """Z: (imágenes, 10 clases del conjunto, ya en el orden de `tasks`), y en 0..9. Exactitud
    en tareas viejas: sin restricción, restringida a las clases viejas, dentro de su tarea
    (de a dos) y con el sesgo por clase de oráculo (ajustado en una mitad balanceada y
    medido en la otra, las dos vueltas); fracción de los errores que van a clases más nuevas."""
    T = len(tasks); old = np.arange(2 * (T - 1)); is_old = y < 2 * (T - 1)
    out = {}
    pred = Z.argmax(1)
    out[f"{prefix}_old"] = float(np.mean(pred[is_old] == y[is_old]))
    out[f"{prefix}_new"] = float(np.mean(pred[~is_old] == y[~is_old]))
    out[f"{prefix}_all"] = float(np.mean(pred == y))
    out[f"{prefix}_old_restricted"] = float(np.mean(old[Z[is_old][:, old].argmax(1)] == y[is_old]))
    pair = (y // 2) * 2
    within = np.where(Z[np.arange(len(y)), pair] >= Z[np.arange(len(y)), pair + 1], pair, pair + 1)
    out[f"{prefix}_old_within_task"] = float(np.mean(within[is_old] == y[is_old]))
    err = is_old & (pred != y)
    out[f"{prefix}_old_err_to_newer"] = float(np.mean(pred[err] // 2 > y[err] // 2)) if err.any() else 0.0
    out[f"{prefix}_old_err_to_last"] = float(np.mean(pred[err] // 2 == T - 1)) if err.any() else 0.0
    rng = np.random.default_rng([seed, 808])
    fold = np.zeros(len(y), dtype=bool)
    for c in range(Z.shape[1]):
        i = np.flatnonzero(y == c); fold[rng.permutation(i)[:len(i) // 2]] = True
    s = Z.std() + 1e-9
    hits_cal = np.zeros(len(y), dtype=bool)
    for f in (fold, ~fold):
        b = _fit_offsets(Z[f] / s, y[f])
        hits_cal[~f] = ((Z[~f] / s + b).argmax(1) == y[~f])
    out[f"{prefix}_old_calibrated"] = float(np.mean(hits_cal[is_old]))
    out[f"{prefix}_all_calibrated"] = float(np.mean(hits_cal))
    out[f"{prefix}_mean_logit_by_task"] = [float(np.mean(Z[y // 2 == t][:, 2 * t:2 * t + 2].max(1)))
                                           for t in range(T)]
    return out


def f8_run(spec: str, seed: int, D, probe: bool = True) -> dict:
    """Split-Fashion (mismo flujo y mismo consumo del generador que split_run) con el
    modelo final guardado; repasos por clase y tarea; diagnóstico de la lectura al final."""
    pools, test = D
    enc = encoder()
    ds = "fashion"; tasks = SPLIT[ds]; cls = np.array([c for t in tasks for c in t])
    rng = np.random.default_rng([seed, 555])
    small = {c: [enc(test[c][i].astype(np.float32) / 255) for i in rng.choice(len(test[c]), 100, replace=False)]
             for c in cls}
    agent = build(spec)(seed)
    agent.on_phase(0)
    pos = {int(c): k for k, c in enumerate(cls)}
    row = dict(bench="f8diag", scenario=ds, model=spec, seed=seed)
    replays = np.zeros((len(tasks), len(cls)), dtype=np.int64)
    cortex = isinstance(agent, CortexAgent)
    cur = [0]
    if cortex:
        net = agent.net
        orig = net._replay_pattern

        def counted(x, c, space, mem=None, j=-1, **kw):
            replays[cur[0], pos[int(c)]] += 1
            return orig(x, c, space, mem, j, **kw)
        net._replay_pattern = counted

    def zs(s):
        V = np.asarray(agent.scores(s), dtype=np.float64)
        if not cortex:
            return V[cls], None, None
        Vs, Vq = _parts(agent.net)
        return V[cls], np.asarray(Vs, dtype=np.float64)[cls], np.asarray(Vq, dtype=np.float64)[cls]
    learn = {"full": {}, "slow": {}}
    t0 = time.time()
    for k, t in enumerate(tasks):
        cur[0] = k
        items = [(c, i) for c in t for i in range(len(pools[c]))]
        for o in rng.permutation(len(items)):
            c, i = items[o]
            agent.sup(enc(pools[c][i].astype(np.float32) / 255), int(c))
        for c in t:
            r = [zs(s) for s in small[c]]
            learn["full"][int(c)] = float(np.mean([z[0].argmax() == pos[int(c)] for z in r]))
            if cortex:
                learn["slow"][int(c)] = float(np.mean([z[1].argmax() == pos[int(c)] for z in r]))
    row["seconds"] = time.time() - t0
    old = [int(c) for t in tasks[:-1] for c in t]
    for name, d in learn.items():
        if d:
            row[f"learn_{name}_old"] = float(np.mean([d[c] for c in old]))
    X = [(pos[int(c)], enc(x.astype(np.float32) / 255)) for c in cls for x in test[c]]
    y = np.array([p for p, _ in X])
    Z = [zs(s) for _, s in X]
    row.update(_readout_diag(np.array([z[0] for z in Z]), y, tasks, "full", seed))
    if cortex:
        Zs = np.array([z[1] for z in Z]); Zq = np.array([z[2] for z in Z]); Zf = np.array([z[0] for z in Z])
        row.update(_readout_diag(Zs, y, tasks, "slow", seed))
        row.update(_readout_diag(Zq, y, tasks, "fast", seed))
        pf, ps, pq = Zf.argmax(1), Zs.argmax(1), Zq.argmax(1)
        err = (y < 2 * (len(tasks) - 1)) & (pf != y)            # errores del todo en lo viejo: ¿de quién?
        row["err_old_slow_agrees"] = float(np.mean(ps[err] == pf[err]))
        row["err_old_fast_agrees"] = float(np.mean(pq[err] == pf[err]))
        row["err_old_fast_was_right"] = float(np.mean(pq[err] == y[err]))
        row["err_old_slow_was_right"] = float(np.mean(ps[err] == y[err]))
        W = net.proj.W[:, :net.proj.n].astype(np.float64)
        row["proj_row_norm_by_task"] = [float(np.linalg.norm(W[list(t)], axis=1).mean()) for t in tasks]
        row["replays_by_task"] = replays.tolist()
        last = replays[-1]
        row["replay_frac_old_in_last_task"] = float(last[:-2].sum() / max(last.sum(), 1))
        row["replays_total"] = int(replays.sum())
        H = net.heads[0]; n = H.layer.n
        lab = H.labels(stored=net.stored_labels)[:n]
        row["store_by_task"] = [int(np.isin(lab, t).sum()) for t in tasks]
        row["reassigned"] = int(getattr(H, "reassigned", 0))
        if probe:                                            # sonda ridge sobre V1 final (cota lineal)
            import scipy.sparse as sps
            prng = np.random.default_rng([seed, 777])
            tr = [(pos[int(c)], pools[c][i]) for c in cls
                  for i in prng.choice(len(pools[c]), min(300, len(pools[c])), replace=False)]

            def rows_of(imgs):
                ind, dat, ptr = [], [], [0]
                for x in imgs:
                    code = net.areas[0].encode(np.asarray(x, dtype=np.float32).reshape(net.input_shape))
                    idx, val = net._proj_input([code])
                    ind.append(idx); dat.append(val); ptr.append(ptr[-1] + len(idx))
                net.areas[0]._cache = None
                return sps.csr_matrix((np.concatenate(dat).astype(np.float64), np.concatenate(ind), ptr),
                                      shape=(len(imgs), int(net.proj.W.shape[1])))
            Xtr = rows_of([enc(x.astype(np.float32) / 255) for _, x in tr])
            Xte = rows_of([s for _, s in X])
            p, _ = _ridge_probe(Xtr, np.array([c for c, _ in tr]), Xte, np.arange(len(cls)), seed)
            is_old = y < 2 * (len(tasks) - 1)
            row["probe_v1_old"] = float(np.mean(p[is_old] == y[is_old]))
            row["probe_v1_all"] = float(np.mean(p == y))
    return row


def phase_f8diag(a, data):
    """Diagnóstico del olvido residual de Split-Fashion con ace, sólo en validación
    (semillas 10-12; el test no se toca). Reglas fijadas antes de medir, sobre la lectura
    lenta en las tareas viejas, con G = sonda de V1 - lectura lenta:
      H1 calibración   si el sesgo por clase de oráculo recupera >= 50 % de G
      H4 direcciones   si la exactitud dentro de cada tarea vieja (de a dos) también cae
                       (lejos de la sonda), las filas perdieron dirección, no sólo escala
      H3 almacén       de los errores del todo en lo viejo, cuántos los decide el rápido
      H2 repaso        repasos por clase y tarea; dosis-respuesta con replay=3 (lo que
                       gasta ER-ACE con 3 iteraciones), como sonda y no como mecanismo
    La misma descomposición (sin las partes) se aplica a ER y ER-ACE con los mismos bytes."""
    D = split_data(data)["val"]
    rows = []
    for name, spec in F8_SPECS.items():
        for seed in a.seeds:
            row = cached(dict(b="f8diag", spec=spec, seed=seed, split="val"),
                         lambda spec=spec, seed=seed: f8_run(spec, seed, D, probe=(spec == C2 + ACE)))
            row = dict(row, variant=name); rows.append(row)
            print(f"[f8diag] {name} s{seed}: " + " ".join(f"{k}={row[k]:.3f}" for k in (
                "full_old", "slow_old", "slow_old_restricted", "slow_old_within_task", "slow_old_calibrated",
                "probe_v1_old", "fast_old", "err_old_fast_agrees", "replay_frac_old_in_last_task") if k in row),
                flush=True)
    nb = int(np.mean([r["bytes"] for r in json.loads((RESULTS / "consolidacion_f6_split.json").read_text())["rows"]
                      if r["scenario"] == "fashion" and r["model"] == C2]))
    for base in ("erace", "er"):
        sp = f"{base}+bytes={nb}+iters=3"
        for seed in a.seeds:
            row = cached(dict(b="f8diag", spec=sp, seed=seed, split="val"), lambda sp=sp, seed=seed: f8_run(sp, seed, D))
            row = dict(row, variant=base); rows.append(row)
            print(f"[f8diag] {base} s{seed}: " + " ".join(f"{k}={row[k]:.3f}" for k in (
                "full_old", "full_old_restricted", "full_old_within_task", "full_old_calibrated",
                "full_old_err_to_newer")), flush=True)
    keys = sorted({k for r in rows for k in r if isinstance(r[k], (int, float)) and k != "seed"})
    summary = agg(rows, ("bench", "scenario", "variant"), keys)
    for d in summary:
        print(f"  {d['variant']:36s} " + fmt(d, ["full_old", "slow_old", "slow_old_restricted", "slow_old_within_task",
                                                  "slow_old_calibrated", "probe_v1_old", "fast_old",
                                                  "full_old_restricted", "full_old_within_task",
                                                  "full_old_calibrated"]), flush=True)
    cfg = dict(seeds=a.seeds, split="val", specs=F8_SPECS, rule=phase_f8diag.__doc__,
               calibration="sesgo por clase que minimiza la entropía cruzada en una mitad balanceada de la "
                           "validación, medido en la otra mitad (dos vueltas); puntajes divididos por su desvío",
               probe="ridge dual sobre la volea de la proyección (V1 final), 300 imágenes por clase del flujo")
    save("f8_diagnostico", dict(phase="f8diag", config=cfg, summary=summary, rows=rows), rows, keys)


BAL = "+head.encoding=balanced"               # (ya es el valor por defecto: explícito para comparar)
OLD_ENC = "+head.encoding=error"


def phase_f9bal(a, data):
    """Codificación balanceada del almacén (BioElasticNet encoding="balanced", reservorio
    balanceado por clase de Chrysakis y Moens 2020) contra la causa medida en chainF (la
    primera clase queda con 160 episodios contra ~570 de las siguientes: con una sola
    clase presente no hay error que dispare la escritura) y en Split-Fashion (tareas 1-5:
    133, 282, 240, 527 y 818 episodios, con poda por edad). Sólo validación, semillas
    10-12, sobre la red única. Regla fijada antes: se adopta si lo viejo de chainF sube
    >= 0.05 y Split-Fashion (exactitud final) no baja más de 0.01; si no, se descarta."""
    _PHASE["name"] = "f8fix"                          # caché de f8fix (ahí está la corrida de validación,
                                                      # con «c2» = encoding="error", el valor de entonces)
    D = split_data(data)["val"]
    rows = []
    for sp in (C2 + OLD_ENC, C2 + BAL):
        for seed in F8_SEEDS:
            r1 = cached(dict(b="f8fix_split", spec=sp, seed=seed, split="val"), lambda sp=sp, seed=seed: f8_run(sp, seed, D, probe=False))
            r2 = cached(dict(b="f8fix_chain", spec=sp, seed=seed, split="val"),
                        lambda sp=sp, seed=seed: scenario_row("chainF", sp, seed, run_scenario("chainF", sp, seed, D)))
            rows.append(dict(r1, variant=sp, seed=seed)); rows.append(dict(r2, variant=sp, seed=seed))
            print(f"[f9bal] s{seed} {sp}: split={r1['full_all']:.3f} viejo={r1['full_old']:.3f} "
                  f"aprender={r1['learn_full_old']:.3f} chainF={r2['all']:.3f} chainF viejo={r2['old']:.3f} "
                  f"chainF mín={r2['min']:.3f}", flush=True)
    m = lambda sp, b, k: float(np.mean([r[k] for r in rows if r["variant"] == sp and r["bench"] == b]))
    d_chain = m(C2 + BAL, "interf", "old") - m(C2 + OLD_ENC, "interf", "old")
    d_split = m(C2 + BAL, "f8diag", "full_all") - m(C2 + OLD_ENC, "f8diag", "full_all")
    adopted = bool(d_chain >= 0.05 and d_split >= -0.01)
    out = dict(phase="f9bal", rule=phase_f9bal.__doc__, chainF_old_gain=d_chain, split_gain=d_split, adopted=adopted,
               summary={sp: {k: m(sp, b, k) for b, ks in (("f8diag", ("full_all", "full_old", "full_new",
                                                                     "learn_full_old", "slow_old", "fast_old")),
                                                         ("interf", ("all", "old", "new", "min", "drop")))
                             for k in ks} for sp in (C2 + OLD_ENC, C2 + BAL)}, rows=rows)
    (RESULTS / "consolidacion_f9_validacion.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"[f9bal] chainF viejo {d_chain:+.3f}; Split-Fashion {d_split:+.3f}; adoptado: {adopted}", flush=True)


def phase_f9test(a, data):
    """Prueba única (test, semillas 3-5) de la codificación balanceada, ya por defecto,
    elegida en validación (f9bal): CD, cambio de etiqueta, chainF y renombre con y sin ella;
    Split-MNIST y Split-Fashion con la red por defecto. Referencias: ER-ACE con los mismos
    bytes de f7b y de f6s (corridas acá, las mismas imágenes)."""
    D = split_data(data)["test"]
    rows: list = []
    for sp in (C2, C2 + OLD_ENC):
        pair_rows(sp, a.seeds, D, tag="f9test", split="test", rows=rows, chain=True, rename=True)
    _PHASE["name"] = "f9test_split"
    split_bench([C2], a.seeds, D, rows=rows, tag="f9test")
    for r in rows:
        r.setdefault("split", "test")
    ref = [dict(r, reference="f7b") for r in json.loads((RESULTS / "consolidacion_f7b.json").read_text())["rows"]
           if r["model"].startswith("erace")]
    ref += [dict(r, reference="f6s") for r in json.loads((RESULTS / "consolidacion_f6_split.json").read_text())["rows"]
            if r["model"].startswith(("erace", "er+"))]
    cfg = dict(seeds=a.seeds, default=C2, previous=C2 + OLD_ENC, rule=phase_f9test.__doc__,
               references="ER-ACE de consolidacion_f7b.json y ER/ER-ACE de consolidacion_f6_split.json")
    finish("f9test", rows + ref, {}, cfg)



# ====================================================================== F10: el almacén ante un cambio de asociación
class _Tagged(dict):
    """Pools que anotan la clase verdadera de la imagen que sale (para el diagnóstico)."""
    cur = [-1]

    def __getitem__(self, c):
        _Tagged.cur[0] = int(c)
        return dict.__getitem__(self, c)


def f10_drift_diag(spec: str, seed: int, D, phases, name: str, snaps=(3000, 3200, 3500, 4500)) -> dict:
    """Cambio de etiqueta o renombre con el almacén instrumentado: origen (clase verdadera)
    de cada episodio guardado, composición por etiqueta guardada en `snaps`, y cuántos
    repasos (pasivos y dirigidos a la confusión) usan en la fase 2 un episodio «viejo»
    (su etiqueta guardada ya no es la que el flujo da a su clase)."""
    pools, test = D
    tagged = _Tagged(pools)
    current = {c: c for ph in phases for c in ph[0]}
    after = dict(current); after.update(phases[-1][2])
    origin = np.full(1 << 16, -1, dtype=np.int64)
    out = dict(spec=spec, seed=seed, scenario=name, snaps={}, replay=dict(stale=0, fresh=0, dstale=0, dfresh=0))

    def factory(s):
        agent = build(spec)(s)
        net = agent.net; h = net.heads[0]; L = h.layer
        add, rem = L.on_add, L.on_remove

        def on_add(j):
            origin[j] = _Tagged.cur[0]; add(j)

        def on_rem(j, last):
            origin[j] = origin[last]; rem(j, last)
        L.on_add = on_add; L.on_remove = on_rem
        orig = net._replay_pattern
        conf = net._confusion
        flag = [False]

        def confusion(target, p):
            r = conf(target, p)
            flag[0] = r is not None and net.heads[0].watch >= 0
            return r

        def counted(x, c, space, mem=None, j=-1, **kw):
            if step_[0] > phases[0][1]:
                jj = j if j >= 0 else (h.watch if flag[0] else -1)
                if jj >= 0 and origin[jj] >= 0:
                    stale = after[int(origin[jj])] != int(c)
                    key = ("d" if j < 0 else "") + ("stale" if stale else "fresh")
                    out["replay"][key] += 1
            return orig(x, c, space, mem, j, **kw)
        net._confusion = confusion
        net._replay_pattern = counted
        return agent

    step_ = [0]

    def on_step(agent, k, t, step):
        step_[0] = step
        if step in snaps:
            h = agent.net.heads[0]; n = h.layer.n
            y = h.ep["y"][:n]; o = origin[:n]
            comp = {}
            for lab in sorted(set(int(v) for v in y if v >= 0)):
                m = y == lab
                comp[str(lab)] = {str(int(c)): int(np.sum(o[m] == c)) for c in np.unique(o[m])}
            out["snaps"][str(step)] = dict(n=int(n), comp=comp, evicted=int(h.layer.evicted),
                                           encoded=int(getattr(h, "encoded", 0)))
    r = run_scenario(name, spec, seed, (tagged, test), phases=phases, on_step=on_step, factory=factory)
    changed = (10, 12) if name == "swap" else (10,)
    kept = (11, 13) if name == "swap" else (11, 12, 13)
    row = drift_row(spec, seed, r, changed=changed, kept=kept, scenario=name)
    row.update(out)
    return row


def phase_f10diag(a, data):
    """Diagnóstico (validación, semilla 10): ¿por qué con la codificación balanceada el
    cambio de etiqueta y el renombre caen? Composición del almacén y repasos viejos."""
    D = split_data(data)["val"]
    rows = []
    for sp in (C2 + OLD_ENC, C2):
        for name, ph in (("swap", DRIFT), ("rename", RENAME)):
            for seed in a.seeds:
                row = cached(dict(b="f10diag", sc=name, spec=sp, seed=seed, split="val"),
                             lambda sp=sp, name=name, ph=ph, seed=seed: f10_drift_diag(sp, seed, D, ph, name))
                rows.append(row)
                print(f"[f10diag] {name} {sp} s{seed}: mitad={row['full_swapped_mid']:.3f} final={row['full_swapped_end']:.3f} "
                      f"lento={row['slow_swapped_end']:.3f} rápido={row['fast_swapped_end']:.3f} repasos={row['replay']}", flush=True)
                for st, d in row["snaps"].items():
                    print(f"    {st}: n={d['n']} desalojos={d['evicted']} " +
                          " ".join(f"{lab}:{c}" for lab, c in d["comp"].items() if lab in ("10", "12", "18")), flush=True)
    (RESULTS / "consolidacion_f10_diagnostico.json").write_text(json.dumps(dict(phase="f10diag", rows=rows), indent=1, default=float))



NO_RA = "+head.reassign=false"


def phase_f10val(a, data):
    """Reconsolidación del almacén por causa común (BioElasticNet `_reassign`, por defecto
    con la codificación balanceada) contra el cambio de etiqueta y el renombre. Validación,
    semillas 10-12, red única (main 8884bb6 + continuo3). Umbrales del test (k=16, 150 por
    lado, media >= 0,45, 50 observaciones) fijados antes con la estadística medida fuera
    del modelo (imágenes de Fashion: misma clase 0,50; par distinto más difícil 0,34-0,41).
    Regla fijada antes de medir: se adopta si (1) cambio 10<->12 final y (2) renombre
    10->18 final quedan al menos como con encoding="error"; (3) lo viejo de chainF queda
    >= +0,20 sobre "error"; (4) Split-Fashion (exactitud final) no baja más de 0,01 contra
    "error". Si no, encoding vuelve a "error" por defecto y la balanceada se borra.
    Referencias reutilizadas (mismo código en el camino supervisado; el fusionado de main
    sólo agrega el repaso al observar): chainF y Split-Fashion con "error" y con la
    balanceada sin reconsolidación, del registro f8fix (f9bal)."""
    D = split_data(data)["val"]
    rows = []
    _PHASE["name"] = "f10val"
    for sp in (C2 + OLD_ENC, C2, C2 + NO_RA):
        pair_rows(sp, a.seeds, D, tag="f10val", split="val", rows=rows, cd=False, swap=True, chain=sp == C2,
                  rename=True)
    for seed in a.seeds:
        r = cached(dict(b="f10val_split", spec=C2, seed=seed, split="val"), lambda seed=seed: f8_run(C2, seed, D, probe=False))
        rows.append(dict(r, variant=C2, seed=seed))
        print(f"[f10val] split s{seed}: {r['full_all']:.4f} viejo={r['full_old']:.4f} reconsolidados={r.get('reassigned')}", flush=True)
    old = [json.loads(l) for l in (CACHE / "f8fix.jsonl").read_text().splitlines()]
    ref = {}
    for d in old:
        k = json.loads(d["key"])
        if k["spec"] in ("c2", "c2+head.encoding=balanced") and k["seed"] in a.seeds:
            name = "error" if k["spec"] == "c2" else "balanced"
            ref.setdefault((name, k["b"]), []).append(d["row"])
    m = lambda sp, sc, key: float(np.mean([r[key] for r in rows if r.get("model") == sp and r.get("scenario") == sc]))
    new_split = [r for r in rows if r.get("bench") == "f8diag"]
    t = dict(
        swap_end=dict(error=m(C2 + OLD_ENC, "swap10_12", "full_swapped_end"), new=m(C2, "swap10_12", "full_swapped_end"),
                      balanced=m(C2 + NO_RA, "swap10_12", "full_swapped_end")),
        swap_mid=dict(error=m(C2 + OLD_ENC, "swap10_12", "full_swapped_mid"), new=m(C2, "swap10_12", "full_swapped_mid"),
                      balanced=m(C2 + NO_RA, "swap10_12", "full_swapped_mid")),
        rename_end=dict(error=m(C2 + OLD_ENC, "rename10_18", "full_swapped_end"), new=m(C2, "rename10_18", "full_swapped_end"),
                        balanced=m(C2 + NO_RA, "rename10_18", "full_swapped_end")),
        rename_mid=dict(error=m(C2 + OLD_ENC, "rename10_18", "full_swapped_mid"), new=m(C2, "rename10_18", "full_swapped_mid"),
                        balanced=m(C2 + NO_RA, "rename10_18", "full_swapped_mid")),
        chainF_old=dict(error=float(np.mean([r["old"] for r in ref[("error", "f8fix_chain")]])), new=m(C2, "chainF", "old"),
                        balanced=float(np.mean([r["old"] for r in ref[("balanced", "f8fix_chain")]]))),
        chainF_all=dict(error=float(np.mean([r["all"] for r in ref[("error", "f8fix_chain")]])), new=m(C2, "chainF", "all"),
                        balanced=float(np.mean([r["all"] for r in ref[("balanced", "f8fix_chain")]]))),
        split=dict(error=float(np.mean([r["full_all"] for r in ref[("error", "f8fix_split")]])),
                   new=float(np.mean([r["full_all"] for r in new_split])),
                   balanced=float(np.mean([r["full_all"] for r in ref[("balanced", "f8fix_split")]]))))
    checks = dict(swap=t["swap_end"]["new"] >= t["swap_end"]["error"], rename=t["rename_end"]["new"] >= t["rename_end"]["error"],
                  chainF=t["chainF_old"]["new"] - t["chainF_old"]["error"] >= 0.20,
                  split=t["split"]["new"] - t["split"]["error"] >= -0.01)
    adopted = bool(all(checks.values()))
    for k, d in t.items():
        print(f"[f10val] {k:11s} error={d['error']:.3f} balanceada={d['balanced']:.3f} nueva={d['new']:.3f}", flush=True)
    print(f"[f10val] criterios {checks}; adoptado: {adopted}", flush=True)
    (RESULTS / "consolidacion_f10_validacion.json").write_text(json.dumps(
        dict(phase="f10val", rule=phase_f10val.__doc__, table=t, checks=checks, adopted=adopted, rows=rows), indent=1, default=float))



def phase_f10test(a, data):
    """Prueba única (test, semillas 3-5) de la red por defecto con la reconsolidación del
    almacén por causa común (elegida en validación, f10val): CD, cambio de etiqueta 10<->12,
    chainF y renombre 10->18; Split-MNIST y Split-Fashion. Referencias: encoding="error"
    y la balanceada sin reconsolidación (filas de f9test, mismo código en el camino
    supervisado: `_reassign` sólo actúa con la balanceada) y ER-ACE de f7b y f6s."""
    D = split_data(data)["test"]
    rows: list = []
    _PHASE["name"] = "f10test"
    pair_rows(C2, a.seeds, D, tag="f10test", split="test", rows=rows, chain=True, rename=True)
    _PHASE["name"] = "f10test_split"
    split_bench([C2], a.seeds, D, rows=rows, tag="f10test")
    ref = []
    for line in (CACHE / "f9test.jsonl").read_text().splitlines():
        d = json.loads(line)
        k = json.loads(d["key"])
        if k["seed"] in a.seeds:
            name = "error" if k["spec"] == C2 + OLD_ENC else "balanceada sin reconsolidación"
            ref.append(dict(d["row"], model=k["spec"] if name == "error" else C2 + NO_RA, reference="f9test"))
    for r in rows:
        r.setdefault("split", "test")
    ref += [dict(r, reference="f7b") for r in json.loads((RESULTS / "consolidacion_f7b.json").read_text())["rows"]
            if r["model"].startswith("erace")]
    ref += [dict(r, reference="f6s") for r in json.loads((RESULTS / "consolidacion_f6_split.json").read_text())["rows"]
            if r["model"].startswith(("erace", "er+"))]
    cfg = dict(seeds=a.seeds, default=C2, rule=phase_f10test.__doc__,
               references="error y balanceada sin reconsolidación de results/consolidacion_cache/f9test.jsonl; "
                          "ER-ACE de consolidacion_f7b.json y ER/ER-ACE de consolidacion_f6_split.json")
    finish("f10test", rows + ref, {}, cfg)



# ====================================================================== F11: umbral calibrado dentro de la red
def f11_probe(sc: str, spec: str, seed: int, D) -> dict:
    """Mide dentro del almacén, en cada entrada etiquetada b: s(a, b) para cada clase a
    candidata (lo mismo que `_reassign`), la referencia de misma causa de b (sus propios
    episodios viejos contra los recientes, mitades por momento de guarda) y, para cada a,
    cuánto hace que una entrada de a la confirmó (su vecino más cercano es de a) contra su
    intervalo medio entre confirmaciones. No cambia nada de la red (corre en paralelo)."""
    phases = {"rename": RENAME, "swap": DRIFT}.get(sc)
    k = BioElasticNet.REASSIGN_K; MIN = BioElasticNet.REASSIGN_MIN
    rng = np.random.default_rng([seed, 99])
    pair, ref, conf, events = {}, {}, {}, []

    def factory(s_):
        agent = build(spec)(s_); h = agent.net.heads[0]
        orig = h._reassign; rel = h._relabel

        def probe(v, b):
            n = h.layer.n; t = h.layer.t
            if n and v.norm > 0:
                y = h.ep["y"][:n].astype(np.int64); et = h.ep["t"][:n]
                sim = (h.episodes[:n, v.idx].astype(np.float32) @ v.val.astype(np.float32)) / np.maximum(h.ep["norm"][:n], 1e-6)
                j = int(np.argmax(sim))
                c = conf.setdefault(b, dict(last=-1, gap=0.0))
                if y[j] == b:                                    # confirmación de b
                    if c["last"] >= 0:
                        g = t - c["last"]; c["gap"] = g if c["gap"] <= 0 else c["gap"] + 0.05 * (g - c["gap"])
                    c["last"] = t
                Bi = np.flatnonzero(y == b)
                if len(Bi) >= 2 * MIN:                           # referencia de misma causa
                    o = Bi[np.argsort(et[Bi], kind="stable")]
                    O, N = o[:len(o) // 2], o[len(o) // 2:]
                    m = min(len(O), len(N))
                    su = np.concatenate([sim[O[-m:]] if len(O) == m else sim[rng.choice(O, m, replace=False)], sim[N[:m]]])
                    sr = float(np.mean(np.argpartition(-su, k - 1)[:k] < m))
                    r = ref.setdefault(b, [0.0, 0.0]); r[1] += 1; r[0] += (sr - r[0]) / min(r[1], 100.0)
                if len(Bi) >= MIN:
                    cnt = np.bincount(y[y >= 0], minlength=h.readout.C)
                    for a in np.flatnonzero(cnt >= MIN).tolist():
                        if a == b:
                            continue
                        Ai = np.flatnonzero(y == a); mm = min(len(Ai), len(Bi))
                        As = Ai if len(Ai) == mm else rng.choice(Ai, mm, replace=False)
                        Bs = Bi if len(Bi) == mm else rng.choice(Bi, mm, replace=False)
                        su = np.concatenate([sim[As], sim[Bs]])
                        sab = float(np.mean(np.argpartition(-su, k - 1)[:k] < mm))
                        p = pair.setdefault((a, b), dict(m=0.0, n=0.0, hist=[]))
                        p["n"] += 1; p["m"] += (sab - p["m"]) / min(p["n"], 100.0)
                        ca = conf.get(a, dict(last=-1, gap=0.0))
                        if int(p["n"]) % 25 == 0:
                            p["hist"].append((t, round(p["m"], 3), round(ref.get(b, [float("nan")])[0], 3),
                                              t - ca["last"] if ca["last"] >= 0 else -1, round(ca["gap"], 1)))
            return orig(v, b)

        def r_(cols, a, b):
            ca = conf.get(a, dict(last=-1, gap=0.0))
            events.append((h.layer.t, a, b, len(cols), h.layer.t - ca["last"], round(ca["gap"], 1)))
            return rel(cols, a, b)
        h._reassign = probe; h._relabel = r_
        return agent

    r = run_scenario(sc, spec, seed, D, phases=phases, factory=factory)
    out = dict(scenario=sc, seed=seed, events=events,
               pairs={f"{a}->{b}": dict(m=round(p["m"], 3), n=int(p["n"]), hist=p["hist"]) for (a, b), p in pair.items()},
               ref={str(b): round(v[0], 3) for b, v in ref.items()},
               conf={str(b): dict(gap=round(c["gap"], 1)) for b, c in conf.items()})
    if phases:
        out["end"] = drift_row(spec, seed, r, changed=(10, 12) if sc == "swap" else (10,),
                               kept=(11, 13) if sc == "swap" else (11, 12, 13))["full_swapped_end"]
    else:
        out["end"] = scenario_row(sc, spec, seed, r)["all"]
    return out


def phase_f11diag(a, data):
    """Diagnóstico (validación) para calibrar el veredicto de `_reassign` dentro de la red:
    distribución de s(a, b), de la referencia de misma causa y de la confirmación de a en
    renombre, cambio de etiqueta, CD y chainF."""
    D = split_data(data)["val"]
    rows = []
    for sc in ("rename", "swap", "CD", "chainF"):
        for seed in a.seeds:
            row = cached(dict(b="f11diag", sc=sc, seed=seed, split="val"), lambda sc=sc, seed=seed: f11_probe(sc, C2, seed, D))
            rows.append(row)
            print(f"[f11diag] {sc} s{seed}: final={row['end']:.3f} eventos={row['events']} ref={row['ref']}", flush=True)
            for k_, p in sorted(row["pairs"].items(), key=lambda kv: -kv[1]["m"])[:4]:
                print(f"    {k_}: media={p['m']} n={p['n']} últimos={p['hist'][-3:]}", flush=True)
    (RESULTS / "consolidacion_f11_diagnostico.json").write_text(json.dumps(dict(phase="f11diag", rows=rows), indent=1, default=float))



FIXED = "+head.reassign=fixed"
F11_DRIFT_SEEDS = (10, 11, 12, 13, 14)


def phase_f11val(a, data):
    """(Medido en e331361; "calibrated" se sacó después por la regla: para reproducirlo,
    volver a ese commit. Con el código actual "c2" es "fixed".)
    Veredicto de `_reassign` calibrado dentro de la red (reassign="calibrated": referencia
    de misma causa = viejos contra recientes de las propias clases; de otra causa = el mayor
    s de las demás candidatas; decisión por la más cercana; y la clase vieja en silencio más
    allá de ln(confirmaciones/0,01) veces su intervalo) contra el umbral fijo 0,45 de F10
    ("fixed", main 1287cfc). Validación: semillas 10-12; cambio de etiqueta y renombre con
    10-14 (la falla de test fue una semilla sin veredicto).
    Regla fijada antes de medir; se adopta "calibrated" si:
      (1) CD todas >= la balanceada sin reconsolidación - 0,005 (sin costo de falsos positivos);
      (2) en renombre las 5 semillas tienen veredicto, y cambio y renombre finales >= "error";
      (3) cambio y renombre finales >= "fixed" - 0,02;
      (4) chainF viejo >= "error" + 0,20;  (5) Split-Fashion >= "error" - 0,01.
    Si no, queda "fixed" y se borra "calibrated"."""
    D = split_data(data)["val"]
    rows = []
    _PHASE["name"] = "f11val"
    pair_rows(C2, F11_DRIFT_SEEDS, D, tag="f11val", split="val", rows=rows, cd=False, swap=True, rename=True)
    pair_rows(C2, a.seeds, D, tag="f11val", split="val", rows=rows, cd=True, swap=False, chain=True)
    for sp in (C2 + FIXED, C2 + NO_RA):
        pair_rows(sp, a.seeds, D, tag="f11val", split="val", rows=rows, cd=True, swap=False)
    for sp in (C2 + FIXED, C2 + OLD_ENC):                 # 10-12 ya están en f10val ("c2" era "fixed")
        pair_rows(sp, [s_ for s_ in F11_DRIFT_SEEDS if s_ not in a.seeds], D, tag="f11val", split="val", rows=rows,
                  cd=False, swap=True, rename=True)
    for seed in a.seeds:
        r = cached(dict(b="f11val_split", spec=C2, seed=seed, split="val"), lambda seed=seed: f8_run(C2, seed, D, probe=False))
        rows.append(dict(r, variant=C2, seed=seed))
        print(f"[f11val] split s{seed}: {r['full_all']:.4f} reconsolidados={r.get('reassigned')}", flush=True)
    for line in (CACHE / "f10val.jsonl").read_text().splitlines():
        d = json.loads(line); k = json.loads(d["key"])
        if k["b"] == "drift":
            rows.append(dict(d["row"], model=C2 + FIXED if k["spec"] == C2 else k["spec"], reference="f10val"))
    ref = {}
    for line in (CACHE / "f8fix.jsonl").read_text().splitlines():
        d = json.loads(line); k = json.loads(d["key"])
        if k["spec"] == "c2" and k["seed"] in a.seeds:
            ref.setdefault(k["b"], []).append(d["row"])
    m = lambda sp, sc, key: float(np.mean([r[key] for r in rows if r.get("model") == sp and r.get("scenario") == sc
                                           and r.get("bench") in ("drift", "interf")]))
    news = [r for r in rows if r.get("model") == C2 and r.get("scenario") == "rename10_18"]
    t = dict(cd_all=dict(new=m(C2, "CD", "all"), fixed=m(C2 + FIXED, "CD", "all"), balanced=m(C2 + NO_RA, "CD", "all")),
             swap_end=dict(new=m(C2, "swap10_12", "full_swapped_end"), fixed=m(C2 + FIXED, "swap10_12", "full_swapped_end"),
                           error=m(C2 + OLD_ENC, "swap10_12", "full_swapped_end")),
             rename_end=dict(new=m(C2, "rename10_18", "full_swapped_end"), fixed=m(C2 + FIXED, "rename10_18", "full_swapped_end"),
                             error=m(C2 + OLD_ENC, "rename10_18", "full_swapped_end")),
             chainF_old=dict(new=m(C2, "chainF", "old"), error=float(np.mean([r["old"] for r in ref["f8fix_chain"]]))),
             split=dict(new=float(np.mean([r["full_all"] for r in rows if r.get("bench") == "f8diag"])),
                        error=float(np.mean([r["full_all"] for r in ref["f8fix_split"]]))))
    checks = {"1_cd": t["cd_all"]["new"] >= t["cd_all"]["balanced"] - 0.005,
              "2_veredicto": all(r.get("c_reassigned", 0) > 0 for r in news) and len(news) == len(F11_DRIFT_SEEDS)
              and t["swap_end"]["new"] >= t["swap_end"]["error"] and t["rename_end"]["new"] >= t["rename_end"]["error"],
              "3_fixed": t["swap_end"]["new"] >= t["swap_end"]["fixed"] - 0.02 and t["rename_end"]["new"] >= t["rename_end"]["fixed"] - 0.02,
              "4_chainF": t["chainF_old"]["new"] - t["chainF_old"]["error"] >= 0.20,
              "5_split": t["split"]["new"] - t["split"]["error"] >= -0.01}
    adopted = bool(all(checks.values()))
    for k_, d in t.items():
        print(f"[f11val] {k_:11s} " + " ".join(f"{n_}={v:.3f}" for n_, v in d.items()), flush=True)
    print(f"[f11val] renombre por semilla: {[(r['seed'], round(r['full_swapped_end'], 3), r.get('c_reassigned')) for r in news]}", flush=True)
    print(f"[f11val] criterios {checks}; adoptado: {adopted}", flush=True)
    (RESULTS / "consolidacion_f11_validacion.json").write_text(json.dumps(
        dict(phase="f11val", rule=phase_f11val.__doc__, table=t, checks=checks, adopted=adopted, rows=rows), indent=1, default=float))



# ====================================================================== F12: peso de cada sistema por su fiabilidad
def _cifar_rows(tag: str, split: str = "val") -> list:
    path = RESULTS / "split_cifar_cache" / f"cifar10_{split}{tag}.jsonl"
    return [json.loads(line)["row"] for line in path.read_text().splitlines()] if path.exists() else []


def phase_f12val(a, data):
    """Arbitraje por fiabilidad (Cortex._calibrate: cada votante pesa en la decisión según su
    ganancia calibrada en línea con sus propios errores de predicción) contra los votos sumados
    sin pesar (la red de d48dba9: Cortex.GAIN_LR = 0, idéntica bit a bit a los golden).
    Validación, semillas 10-12. Split-CIFAR-10 con M = 200 y 1000 sale de
    exp_split_cifar.py run cifar10 --split val --seeds 10 11 12 --models c2 --tag @fiab / @base
    (--gain-lr 0). Regla fijada antes de medir; se adopta si:
      (1) Split-CIFAR-10, con M = 200 y con M = 1000: exactitud del conjunto >= la del lento
          solo de la misma corrida y >= la del lento solo de la red de antes;
      (2) Split-MNIST, Split-Fashion (exactitud final), chainF y CD (todas) no bajan más de 0,01.
    Si no, se borra el mecanismo."""
    from bioelastic import Cortex
    D = split_data(data)["val"]
    rows = []
    for variant, lr in (("fiab", Cortex.GAIN_LR), ("base", 0.0)):
        saved = Cortex.GAIN_LR
        Cortex.GAIN_LR = lr
        try:
            _PHASE["name"] = f"f12val_{variant}"
            got: list = []
            pair_rows(C2, a.seeds, D, tag=f"f12val_{variant}", split="val", rows=got, cd=True, swap=False, chain=True)
            # (medición extra, no entra en la regla: cambio y renombre, para el veredicto de F13)
            pair_rows(C2, F11_DRIFT_SEEDS, D, tag=f"f12val_{variant}", split="val", rows=got, cd=False, swap=True,
                      rename=True)
            split_bench([C2], a.seeds, D, rows=got, tag=f"f12val_{variant}", split="val")
        finally:
            Cortex.GAIN_LR = saved
        rows += [dict(r, variant=variant) for r in got]
        rows += [dict(r, variant=variant, bench="split_cifar") for r in _cifar_rows("@" + variant)]

    def m(variant, key, **match):
        v = [r[key] for r in rows if r["variant"] == variant and all(r.get(k) == x for k, x in match.items())]
        return float(np.mean(v)) if v else float("nan")
    t = {}
    for M in (200, 1000):
        t[f"cifar_M{M}"] = dict(conjunto=m("fiab", "acc", bench="split_cifar", memory=M),
                                lento=m("fiab", "slow_acc", bench="split_cifar", memory=M),
                                rapido=m("fiab", "fast_acc", bench="split_cifar", memory=M),
                                antes=m("base", "acc", bench="split_cifar", memory=M),
                                lento_antes=m("base", "slow_acc", bench="split_cifar", memory=M))
    for ds in ("mnist", "fashion"):
        t[ds] = dict(fiab=m("fiab", "acc", bench="split", scenario=ds), base=m("base", "acc", bench="split", scenario=ds))
    for sc in ("chainF", "CD"):
        t[sc] = dict(fiab=m("fiab", "all", scenario=sc), base=m("base", "all", scenario=sc),
                     fiab_old=m("fiab", "old", scenario=sc), base_old=m("base", "old", scenario=sc))
    c = {f"1_cifar_M{M}": t[f"cifar_M{M}"]["conjunto"] >= max(t[f"cifar_M{M}"]["lento"], t[f"cifar_M{M}"]["lento_antes"])
         for M in (200, 1000)}
    c.update({f"2_{k}": t[k]["fiab"] - t[k]["base"] >= -0.01 for k in ("mnist", "fashion", "chainF", "CD")})
    adopted = bool(all(c.values()))
    for k_, d in t.items():
        print(f"[f12val] {k_:12s} " + " ".join(f"{n_}={v:.4f}" for n_, v in d.items()), flush=True)
    print(f"[f12val] criterios {c}; adoptado: {adopted}", flush=True)
    (RESULTS / "consolidacion_f12_validacion.json").write_text(json.dumps(
        dict(phase="f12val", rule=phase_f12val.__doc__, table=t, checks=c, adopted=adopted, rows=rows),
        indent=1, default=float))


F12_SEEDS5 = (10, 11, 12, 13, 14)


def phase_f12val5(a, data):
    """F12 v2 sobre main ef6666b (estabilidad5), validación con 5 semillas (10-14). Mismas
    claves de caché que f12val (f12val_fiab / f12val_base): lo ya medido con 10-12 se reusa
    (la red base de main con Cortex.GAIN_LR = 0 es la de d48dba9 para enseñanzas duras: los
    golden net, cortex_deep y cortex_wide no cambiaron entre d48dba9 y ef6666b).
    Split-CIFAR-10 sale de exp_split_cifar.py run cifar10 --models c2 --split val
    --seeds 10 11 12 13 14 --tag @fiab. Regla de Hernán, fijada antes de medir; se adopta si:
      (1) Split-CIFAR-10, con M = 200 y con M = 1000: conjunto >= lento solo (misma corrida);
      (2) cambio de etiqueta y renombre (cambiadas a los 200 pasos y al final, vecinas al
          final), Split-MNIST y Split-Fashion (exactitud final), chainF y CD (todas): la media
          con fiabilidad no baja más de 0,01 contra la base.
    Corre por bloques, de lo barato a lo caro, y se detiene en el primero que ya no pasa
    (`--part`: interf, drift, split o report)."""
    from bioelastic import Cortex
    D = split_data(data)["val"]
    seeds = list(F12_SEEDS5)
    parts = ("interf", "drift", "split") if a.part in (None, "all") else ((a.part,) if a.part != "report" else ())
    rows = []
    for variant, lr in (("fiab", Cortex.GAIN_LR), ("base", 0.0)):
        saved = Cortex.GAIN_LR
        Cortex.GAIN_LR = lr
        try:
            _PHASE["name"] = f"f12val_{variant}"
            got: list = []
            for part in ("interf", "drift", "split"):
                run = part in parts
                if part == "interf":
                    pair_rows(C2, seeds, D, tag=f"f12val_{variant}", split="val", rows=got, cd=True, swap=False,
                              chain=True) if run else got.extend(_cached_rows(f"f12val_{variant}", "interf"))
                elif part == "drift":
                    pair_rows(C2, seeds, D, tag=f"f12val_{variant}", split="val", rows=got, cd=False, swap=True,
                              rename=True) if run else got.extend(_cached_rows(f"f12val_{variant}", "drift"))
                else:
                    split_bench([C2], seeds, D, rows=got, tag=f"f12val_{variant}", split="val") if run else \
                        got.extend(_cached_rows(f"f12val_{variant}", "split"))
        finally:
            Cortex.GAIN_LR = saved
        rows += [dict(r, variant=variant) for r in got if r.get("seed") in seeds]
        if variant == "fiab":
            rows += [dict(r, variant=variant, bench="split_cifar") for r in _cifar_rows("@fiab")
                     if r.get("seed") in seeds]

    def m(variant, key, **match):
        v = [r[key] for r in rows if r["variant"] == variant and key in r
             and all(r.get(k) == x for k, x in match.items())]
        return (float(np.mean(v)) if v else float("nan")), len(v)
    t, n = {}, {}
    for M in (200, 1000):
        t[f"cifar_M{M}"] = {k: m("fiab", key, bench="split_cifar", memory=M)[0]
                            for k, key in (("conjunto", "acc"), ("lento", "slow_acc"), ("rapido", "fast_acc"))}
        n[f"cifar_M{M}"] = m("fiab", "acc", bench="split_cifar", memory=M)[1]
    for ds in ("mnist", "fashion"):
        t[ds] = dict(fiab=m("fiab", "acc", bench="split", scenario=ds)[0],
                     base=m("base", "acc", bench="split", scenario=ds)[0])
        n[ds] = (m("fiab", "acc", bench="split", scenario=ds)[1], m("base", "acc", bench="split", scenario=ds)[1])
    for sc in ("chainF", "CD"):
        t[sc] = dict(fiab=m("fiab", "all", scenario=sc)[0], base=m("base", "all", scenario=sc)[0],
                     fiab_old=m("fiab", "old", scenario=sc)[0], base_old=m("base", "old", scenario=sc)[0])
        n[sc] = (m("fiab", "all", scenario=sc)[1], m("base", "all", scenario=sc)[1])
    for sc, name in (("swap10_12", "cambio"), ("rename10_18", "renombre")):
        for key, short in (("full_swapped_mid", "200"), ("full_swapped_end", "final"), ("full_kept_end", "vecinas")):
            t[f"{name}_{short}"] = dict(fiab=m("fiab", key, scenario=sc)[0], base=m("base", key, scenario=sc)[0])
            n[f"{name}_{short}"] = (m("fiab", key, scenario=sc)[1], m("base", key, scenario=sc)[1])
    c = {}
    for M in (200, 1000):
        if n[f"cifar_M{M}"] == len(seeds):
            c[f"1_cifar_M{M}"] = t[f"cifar_M{M}"]["conjunto"] >= t[f"cifar_M{M}"]["lento"]
    for k in t:
        if not k.startswith("cifar") and n[k] == (len(seeds), len(seeds)):
            c[f"2_{k}"] = t[k]["fiab"] - t[k]["base"] >= -0.01
    complete = len(c) == 2 + len([k for k in t if not k.startswith("cifar")])
    adopted = bool(complete and all(c.values()))
    for k_, d in t.items():
        print(f"[f12val5] {k_:16s} n={n[k_]} " + " ".join(f"{n_}={v:.4f}" for n_, v in d.items()), flush=True)
    fails = [k for k, v in c.items() if not v]
    print(f"[f12val5] criterios {c}; completo: {complete}; no pasan: {fails}; adoptado: {adopted}", flush=True)
    (RESULTS / "consolidacion_f12_validacion5.json").write_text(json.dumps(
        dict(phase="f12val5", rule=phase_f12val5.__doc__, table=t, n=n, checks=c, complete=complete,
             failing=fails, adopted=adopted, rows=rows), indent=1, default=float))
    if fails:
        print("F12VAL5_NO_PASA", flush=True)
        raise SystemExit(3)


def phase_f13val5(a, data):
    """Veredicto de la reconsolidación con silencio de la causa vieja (BioElasticNet._silent,
    de agent/continuo5-veredicto be2dd05) sobre la red de agent/estabilidad5 (main ef6666b con
    Cortex._calibrate), contra esa misma red sin el silencio («fijo»: los registros de
    f12val_fiab, mismo código salvo el silencio). Validación, semillas 10-14, el mismo
    procedimiento que f12val5. Split-CIFAR-10 sale de exp_split_cifar.py run cifar10 --models c2
    --split val --seeds 10 11 12 13 14 --tag @silencio. Regla fijada antes de medir; queda por
    defecto si:
      (1) Split-CIFAR-10, M = 200 y 1000: conjunto >= lento solo (misma corrida), y el conjunto
          no baja más de 0,01 contra fijo;
      (2) cambio y renombre (cambiadas a los 200 pasos y al final, vecinas al final),
          Split-MNIST, Split-Fashion, chainF y CD (todas): no bajan más de 0,01 contra fijo;
      (3) lo que el silencio promete (regla de F13): CD con 0 recuerdos reconsolidados en cada
          semilla, y toda semilla de cambio y de renombre con veredicto en fijo lo tiene también.
    Si no, se borra el silencio. `--part`: interf, drift, split o report."""
    D = split_data(data)["val"]
    seeds = list(F12_SEEDS5)
    _PHASE["name"] = "f13val5_silencio"
    got: list = []
    for part in ("interf", "drift", "split"):
        run = a.part in (None, "all", part)
        if part == "interf":
            pair_rows(C2, seeds, D, tag="f13val5", split="val", rows=got, cd=True, swap=False, chain=True) \
                if run else got.extend(_cached_rows("f13val5_silencio", "interf"))
        elif part == "drift":
            pair_rows(C2, seeds, D, tag="f13val5", split="val", rows=got, cd=False, swap=True, rename=True) \
                if run else got.extend(_cached_rows("f13val5_silencio", "drift"))
        else:
            split_bench([C2], seeds, D, rows=got, tag="f13val5", split="val") if run else \
                got.extend(_cached_rows("f13val5_silencio", "split"))
    rows = [dict(r, variant="silencio") for r in got if r.get("seed") in seeds]
    rows += [dict(r, variant="silencio", bench="split_cifar") for r in _cifar_rows("@silencio") if r.get("seed") in seeds]
    for b in ("interf", "drift", "split"):
        rows += [dict(r, variant="fijo") for r in _cached_rows("f12val_fiab", b) if r.get("seed") in seeds]
    rows += [dict(r, variant="fijo", bench="split_cifar") for r in _cifar_rows("@fiab") if r.get("seed") in seeds]

    def m(variant, key, **match):
        v = [r[key] for r in rows if r["variant"] == variant and key in r
             and all(r.get(k) == x for k, x in match.items())]
        return (float(np.mean(v)) if v else float("nan")), len(v)

    def both(key, **match):
        (f, nf), (b, nb) = m("silencio", key, **match), m("fijo", key, **match)
        return dict(silencio=f, fijo=b), (nf, nb)
    t, n = {}, {}
    for M in (200, 1000):
        t[f"cifar_M{M}"], n[f"cifar_M{M}"] = both("acc", bench="split_cifar", memory=M)
        t[f"cifar_M{M}"]["lento"] = m("silencio", "slow_acc", bench="split_cifar", memory=M)[0]
    for ds in ("mnist", "fashion"):
        t[ds], n[ds] = both("acc", bench="split", scenario=ds)
    for sc in ("chainF", "CD"):
        t[sc], n[sc] = both("all", scenario=sc)
    for sc, name in (("swap10_12", "cambio"), ("rename10_18", "renombre")):
        for key, short in (("full_swapped_mid", "200"), ("full_swapped_end", "final"), ("full_kept_end", "vecinas")):
            t[f"{name}_{short}"], n[f"{name}_{short}"] = both(key, scenario=sc)

    def reas(variant, sc, key="c_reassigned"):
        return {r["seed"]: int(r.get(key, 0) or 0) for r in rows if r["variant"] == variant and r.get("scenario") == sc}
    ver = {f"{sc}_{v}": reas(v, sc) for sc in ("CD", "swap10_12", "rename10_18", "chainF") for v in ("silencio", "fijo")}
    ver["frenados"] = {sc: reas("silencio", sc, "c_silenced") for sc in ("CD", "swap10_12", "rename10_18", "chainF")}
    ver["split_reconsolidados"] = {f"{r['scenario']}_s{r['seed']}_{r['variant']}": r.get("reassigned")
                                  for r in rows if r.get("bench") in ("split", "split_cifar")}
    full = len(seeds)
    c = {}
    for M in (200, 1000):
        if n[f"cifar_M{M}"] == (full, full):
            d = t[f"cifar_M{M}"]
            c[f"1_cifar_M{M}"] = d["silencio"] >= d["lento"] and d["silencio"] - d["fijo"] >= -0.01
    for k in t:
        if not k.startswith("cifar") and n[k] == (full, full):
            c[f"2_{k}"] = t[k]["silencio"] - t[k]["fijo"] >= -0.01
    if len(ver["CD_silencio"]) == full:
        c["3_cd_sin_reconsolidar"] = all(x == 0 for x in ver["CD_silencio"].values())
    for sc in ("swap10_12", "rename10_18"):
        if len(ver[f"{sc}_silencio"]) == full:
            c[f"3_{sc}_veredicto"] = all(ver[f"{sc}_silencio"].get(s_, 0) > 0
                                         for s_, x in ver[f"{sc}_fijo"].items() if x > 0)
    n_rules = 2 + len([k for k in t if not k.startswith("cifar")]) + 3
    complete = len(c) == n_rules
    adopted = bool(complete and all(c.values()))
    for k_, d in t.items():
        print(f"[f13val5] {k_:16s} n={n[k_]} " + " ".join(f"{n_}={v:.4f}" for n_, v in d.items()), flush=True)
    for k_, d in ver.items():
        print(f"[f13val5] veredictos {k_}: {d}", flush=True)
    fails = [k for k, v in c.items() if not v]
    print(f"[f13val5] criterios {c}; completo: {complete}; no pasan: {fails}; adoptado: {adopted}", flush=True)
    (RESULTS / "consolidacion_f13_validacion5.json").write_text(json.dumps(
        dict(phase="f13val5", rule=phase_f13val5.__doc__, table=t, n=n, verdicts=ver, checks=c, complete=complete,
             failing=fails, adopted=adopted, rows=rows), indent=1, default=float))
    if fails:
        print("F13VAL5_NO_PASA", flush=True)
        raise SystemExit(3)


def _cached_rows(phase: str, bench: str) -> list:
    path = CACHE / f"{phase}.jsonl"
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        d = json.loads(line)
        if json.loads(d["key"]).get("b") == bench and json.loads(d["key"]).get("split") == "val" \
                and json.loads(d["key"]).get("spec") == C2:
            out.append(d["row"])
    return out


SCEN_STEPS = {k: sum(p[1] for p in v) for k, v in SCENARIOS.items()}

PHASES = {"f0": phase_f0, "f1": phase_f1, "f1b": phase_f1b, "f2": phase_f2, "f3": phase_f3, "f4": phase_f4, "f5": phase_f5, "f6": phase_f6, "f6s": phase_f6s, "f6cap": phase_f6cap, "f6iid": phase_f6iid, "f6diag": phase_f6diag, "f6fix": phase_f6fix, "f6cap0": phase_f6cap, "f7a": phase_f7a, "f7a2": phase_f7a2, "f7b": phase_f7b, "f7x": phase_f7x, "f7k": phase_f7k, "f7s": phase_f7s, "f7c": phase_f7c, "f8diag": phase_f8diag, "f9bal": phase_f9bal, "f9test": phase_f9test, "f10diag": phase_f10diag, "f10val": phase_f10val, "f10test": phase_f10test, "f11diag": phase_f11diag, "f11val": phase_f11val, "f12val": phase_f12val, "f12val5": phase_f12val5, "f13val5": phase_f13val5}


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=sorted(PHASES))
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--part", default=None, help="f12val5 y f13val5: interf, drift, split, report o all")
    ap.add_argument("--no-ref", action="store_true", help="f7c: sin la referencia ER-ACE; f7b: sin ablaciones ni superposición")
    a = ap.parse_args()
    if a.seeds is None:                              # las pruebas de F7 usan semillas no contaminadas
        a.seeds = list(F7_TEST_SEEDS) if a.phase in ("f6s", "f6cap", "f6cap0", "f6iid", "f6diag", "f6fix", "f7b", "f7x", "f7k", "f7s", "f7c", "f9test", "f10test") else (
            list(F8_SEEDS) if a.phase in ("f8diag", "f9bal", "f10diag", "f10val", "f11diag", "f11val", "f12val") else [0, 1, 2])
    _PHASE["name"] = a.phase
    PHASES[a.phase](a, load_data())


if __name__ == "__main__":
    main()
