"""Red única: todas las opciones del Thinker encendidas a la vez, contra cada una sola y
contra la red sin ellas, en la batería C0-C6 de exp_thinking_hard (multitarea mezclada, en
bloques y en bloques en orden inverso), casos no vistos con todo congelado.

  python experiments/exp_unica.py choques [--semillas 0,1,2] [--n 3000] [--sistemas a,b] [--salida nombre]
  (OMP_NUM_THREADS=1; resultados en results/<salida>.csv, por defecto unica_choques; reanudable por
  sistema y plan; dos procesos a la vez, con --salida distinta)
  python experiments/exp_unica.py causa_back --semillas 0,1,2   (RETROCEDER prohibida en la prueba)

Sistemas: «base» (todo apagado; con la orquesta, el juicio con su franja), cada opción sola, «R3»
(prev_io, back y cogmap), «R3+ts» y «todo» (R3 + task_sets + context), «todo-x» (todo menos x) y
«base_sin_orquesta» / «todo_sin_orquesta» (cada mecanismo en todas las consignas, la versión anterior).
"""
from __future__ import annotations

import argparse
import csv
import json
import time

import numpy as np

from common import RESULTS

BASE = dict(prev_io=False, back=False, task_sets=False, cogmap=False, context=False)
OPCIONES = ("prev_io", "back", "cogmap", "task_sets", "context")
TODO = {k: True for k in OPCIONES}


def sistemas() -> dict:
    out = {"base": dict(BASE)}
    for k in OPCIONES:
        out[k] = dict(BASE, **{k: True})
    out["back_sin_senal"] = dict(BASE, back="sin_senal")         # causal: la acción sin la señal de predecesores
    out["back_sin_coincidencia"] = dict(BASE, back=True, _post=dict(_back_match=False))   # causal
    out["back_sin_quedarse"] = dict(BASE, back=True, _post=dict(_back_keep=False))        # causal
    out["back_sin_conteo"] = dict(BASE, back=True, _post=dict(_back_count=False))         # causal
    out["R3"] = dict(BASE, prev_io=True, back=True, cogmap=True)
    out["R3+ts"] = dict(out["R3"], task_sets=True)
    out["todo"] = dict(TODO)
    for k in OPCIONES:
        out[f"todo-{k}"] = dict(TODO, **{k: False})
    # sin la orquesta: cada mecanismo encendido entra en todas las consignas (la versión anterior)
    out["base_sin_orquesta"] = dict(BASE, orchestra=False)
    out["todo_sin_orquesta"] = dict(TODO, orchestra=False)
    return out


def correr(over: dict, plan: str, semillas, n: int):
    import exp_thinking_hard as H
    W = H.World(32)
    tareas = (0, 1, 2, 3, 4, 5, 6)
    ev = [(f"C{t} {nombre}", fn) for t in tareas for nombre, fn in H.evals_for(W, t, t)]
    if plan == "mezclada":
        sched = H.plan_mixed(tareas, 7 * n // 2, n // 4)
    else:
        sched = H.plan_blocks(tareas, n // 2, n // 4, reverse=(plan == "inverso"))
    over = dict(over); post = over.pop("_post", {})

    def hacer(s):
        net = H.make_thinker(W, 7, seed=s, **over)
        for k, v in post.items():                  # pruebas causales: apaga un rasgo después de construir
            setattr(net, k, v)
        return net
    c0 = time.process_time()
    out, _ = H.run(W, hacer, sched, ev, list(semillas), 200)
    n_ep = len(semillas) * (len(sched) + 200 * len(ev))
    return out, (time.process_time() - c0) / n_ep * 1e3


def causa_back(semillas, n: int):
    """Prueba causal del choque de `back` en bloques en orden inverso: después de entrenar, C1
    se evalúa (a) como siempre y (b) con RETROCEDER prohibida en la prueba. Si (b) recupera C1, la causa es una política
    de C1 aprendida antes de que exista f, que usa RETROCEDER y nunca se vuelve a entrenar."""
    import exp_thinking_hard as H
    from bioelastic import thinker as T
    W = H.World(32)
    tareas = (0, 1, 2, 3, 4, 5, 6)
    sched = H.plan_blocks(tareas, n // 2, n // 4, reverse=True)
    ev = [(f"C{t} {nombre}", fn) for t in (1, 2, 4) for nombre, fn in H.evals_for(W, t, t)]
    filas = []
    for s in semillas:
        rng = np.random.default_rng(1000 + s)
        net = H.make_thinker(W, 7, seed=s, **dict(BASE, back=True))
        for i in range(len(sched)):
            task, cue = sched[i](rng) if callable(sched[i]) else sched[i]
            H.TASKS[task](W, net, rng, True, cue)
        net.reset(); net.plastic = False
        orig_allowed = T.Thinker._allowed
        for cond in ("normal", "sin_back"):
            if cond == "sin_back":
                T.Thinker._allowed = lambda self, *a, **k: (lambda x: x[x != T.BACK])(orig_allowed(self, *a, **k))
            try:
                for nombre, fn in ev:
                    r2 = np.random.default_rng(5000 + s)
                    acc = float(np.mean([fn(net, r2) for _ in range(200)]))
                    filas.append((s, cond, nombre, acc))
                    print(f"s{s} {cond:9s} {nombre:40s} {acc:.3f}", flush=True)
            finally:
                T.Thinker._allowed = orig_allowed
    return filas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grupo", choices=("choques", "causa_back"))
    ap.add_argument("--semillas", default="0,1,2")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--sistemas", default="")
    ap.add_argument("--planes", default="mezclada,bloques,inverso")
    ap.add_argument("--salida", default="unica_choques", help="nombre de los archivos en results/ (uno por proceso)")
    ap.add_argument("--extra", default="", help='opciones del Thinker sumadas a todos los sistemas, en JSON (p. ej. {"budget": 256})')
    a = ap.parse_args()
    sem = [int(x) for x in a.semillas.split(",")]
    if a.grupo == "causa_back":
        return causa_back(sem, a.n)
    todos = sistemas()
    if a.extra:
        todos = {k: dict(v, **json.loads(a.extra)) for k, v in todos.items()}
    elegidos = [s for s in a.sistemas.split(",") if s] or list(todos)
    partes = RESULTS / f"{a.salida}.parts.json"
    hechas = json.loads(partes.read_text()) if partes.exists() else {}
    for nombre in elegidos:
        for plan in a.planes.split(","):
            clave = f"{nombre}|{plan}|{a.n}|{a.semillas}"
            if clave in hechas:
                continue
            out, ms = correr(todos[nombre], plan, sem, a.n)
            hechas[clave] = dict(sistema=nombre, plan=plan, n=a.n, semillas=sem, opciones=dict(todos[nombre]),
                                 acc={k: [float(x) for x in v] for k, v in out.items()}, ms_cpu=ms)
            previas = json.loads(partes.read_text()) if partes.exists() else {}   # no pisar lo de otro proceso
            previas.update({k: v for k, v in hechas.items() if k not in previas})
            previas[clave] = hechas[clave]
            hechas = previas
            partes.write_text(json.dumps(hechas, indent=1, ensure_ascii=False))
            peor = min((float(np.mean(v)), k) for k, v in out.items())
            print(f"{nombre:16s} {plan:9s} peor {peor[1]} {peor[0]:.3f}  ms/ep {ms:.2f}", flush=True)
    with open(RESULTS / f"{a.salida}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["sistema", "plan", "n", "caso", "media", "desvio", "por_semilla", "ms_cpu_por_episodio"])
        for r in hechas.values():
            for caso, v in r["acc"].items():
                w.writerow([r["sistema"], r["plan"], r["n"], caso, round(float(np.mean(v)), 4),
                            round(float(np.std(v)), 4), " ".join(f"{x:.3f}" for x in v), round(r["ms_cpu"], 3)])


if __name__ == "__main__":
    main()
