"""Tiempo de CPU por paso (1 ms simulado) del núcleo: C -ffast-math con xorshift (como corre
dendritas hoy), C IEEE estricto con azar por contador (la referencia bit a bit del cambio) y
Rust con azar por contador (lo que entra en el cambio). Un proceso por medición, nice 19, de a
uno, rondas intercaladas en orden al azar. Mediana de 5 rondas; cada ronda: 2 presentaciones de
calentamiento y 20 medidas (getrusage, CPU de usuario).

python nucleo/bench.py           ->  results/rust_nucleo/tiempos.json
python nucleo/bench.py --instr   ->  results/rust_nucleo/instrucciones.json: instrucciones por paso
    contadas por valgrind/cachegrind (deterministas, insensibles a la contención), como diferencia
    entre una corrida con 3 presentaciones medidas y otra con 0 (mismo proceso de Python, misma
    construcción), con bibliotecas AVX2 (x86-64-v3) porque valgrind 3.22 no decodifica AVX-512.
    callgrind --toggle-collect=run no atribuye el costo de una biblioteca cargada con ctypes.
"""
from __future__ import annotations

import json
import random
import resource
import statistics as st
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results" / "rust_nucleo"
CONFIGS = {
    "fashion_784-300-10": ([784, 300, 10], {}),
    "fashion_d3_784-300x3-10": ([784, 300, 300, 300, 10], {}),
    "fashion_pop4_784-100-10": ([784, 100, 10], {"pop": 4, "noise": 0.05}),
    "paridad8_graduada_8-8x3-2": ([8, 8, 8, 8, 2], {"graded": 4, "gnorm": 1}),
    "graded_784-300-300-10": ([784, 300, 300, 10], {"graded": 3, "gnorm": 1}),
}
MODOS = ["c-fast", "c-contador", "rust"]


def una(modo, cfg, nmed=20):
    sys.path.insert(0, str(HERE))
    import numpy as np
    import dual
    from ref.dendritas import DendriticNet, Params
    from ref.dendritas import net as _net
    lib = dual.cargar(modo)
    _net._lib = lib
    _net._load = lambda: lib
    arq, kw = CONFIGS[cfg]
    p = Params(**dict(dict(graded=0, gnorm=0), **kw))   # configuraciones medidas con el default anterior
    net = DendriticNet(arq, arq[-1], p, seed=0)
    rng = np.random.default_rng(0)
    xs = [(rng.random(arq[0]) * (rng.random(arq[0]) > 0.5)).astype(np.float32) for _ in range(2 + nmed)]
    for k in range(2):
        if nmed < 20 and k == 1:
            break
        net.step(xs[k], k % arq[-1])
    r0 = resource.getrusage(resource.RUSAGE_SELF).ru_utime
    for k in range(2, 2 + nmed):
        net.step(xs[k], k % arq[-1])
    dt = resource.getrusage(resource.RUSAGE_SELF).ru_utime - r0
    print(json.dumps({"us_por_paso": dt / max(1, nmed * p.T) * 1e6, "pasos": nmed * p.T}))


def instr():
    import re
    out = {}
    for c in CONFIGS:
        for m in ("c-fast-v3", "c-contador-v3", "rust-v3"):
            # la primera presentación (calentamiento) entra en la cuenta de una corrida de 0 medidas
            def cg(nmed):
                pr = subprocess.run(["nice", "-n", "19", "valgrind", "--tool=cachegrind", "--cache-sim=no",
                                     "--cachegrind-out-file=/dev/null", sys.executable, __file__, "--una", m, c, str(nmed)],
                                    capture_output=True, text=True, check=True)
                return int(re.search(r"I\s+refs:\s*([\d,]+)", pr.stderr).group(1).replace(",", ""))
            T = Params_T(c)
            ins = (cg(3) - cg(0)) / (3 * T)
            out[f"{c}|{m}"] = ins
            print(c, m, f"{ins:.4g} instr/paso", flush=True)
    res = {c: {"instr_por_paso": {m: out[f"{c}|{m}"] for m in ("c-fast-v3", "c-contador-v3", "rust-v3")},
               "rust_sobre_c_estricto": out[f"{c}|rust-v3"] / out[f"{c}|c-contador-v3"]} for c in CONFIGS}
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "instrucciones.json").write_text(json.dumps({"nota": "instrucciones por paso (1 ms) dentro de run(), "
                                                        "callgrind, bibliotecas AVX2", "resumen": res}, indent=1))


def unsafe_decision():
    """Aplica results/rust_nucleo/regla_unsafe.json (fijada antes de medir)."""
    import math
    rnd = random.Random(11)
    modos = ["rust-seguro", "rust"]
    raw = {f"{c}|{m}": [] for c in CONFIGS for m in modos}
    for r in range(7):
        items = [(c, m) for c in CONFIGS for m in modos]
        rnd.shuffle(items)
        for c, m in items:
            out = subprocess.run(["nice", "-n", "19", sys.executable, __file__, "--una", m, c],
                                 capture_output=True, text=True, check=True).stdout
            raw[f"{c}|{m}"].append(json.loads(out.strip().splitlines()[-1])["us_por_paso"])
        print("ronda", r, "lista", flush=True)
    med = {k: st.median(v) for k, v in raw.items()}
    ratio = {c: med[f"{c}|rust-seguro"] / med[f"{c}|rust"] for c in CONFIGS}
    gan = math.exp(sum(math.log(x) for x in ratio.values()) / len(ratio)) - 1
    dec = "entra la insegura" if gan >= 0.05 else "se queda la segura"
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "unsafe.json").write_text(json.dumps({"regla": "results/rust_nucleo/regla_unsafe.json", "crudo": raw,
                                                 "mediana_us_por_paso": med, "segura_sobre_insegura": ratio,
                                                 "ganancia": gan, "decision": dec}, indent=1, ensure_ascii=False))
    for c in CONFIGS:
        print(c, round(med[f"{c}|rust-seguro"], 2), round(med[f"{c}|rust"], 2), round(ratio[c], 3))
    print("ganancia", round(gan, 4), "->", dec)


def Params_T(cfg):
    sys.path.insert(0, str(HERE))
    from ref.dendritas import Params
    return Params(**CONFIGS[cfg][1]).T


def main(argv):
    if argv and argv[0] == "--una":
        return una(argv[1], argv[2], int(argv[3]) if len(argv) > 3 else 20)
    if argv and argv[0] == "--instr":
        return instr()
    if argv and argv[0] == "--unsafe":
        return unsafe_decision()
    rnd = random.Random(7)
    raw = {f"{c}|{m}": [] for c in CONFIGS for m in MODOS}
    for r in range(5):
        items = [(c, m) for c in CONFIGS for m in MODOS]
        rnd.shuffle(items)
        for c, m in items:
            out = subprocess.run(["nice", "-n", "19", sys.executable, __file__, "--una", m, c],
                                 capture_output=True, text=True, check=True).stdout
            raw[f"{c}|{m}"].append(json.loads(out.strip().splitlines()[-1])["us_por_paso"])
        print("ronda", r, "lista", flush=True)
    res = {}
    for c in CONFIGS:
        res[c] = {m: {"mediana_us_por_paso": st.median(raw[f"{c}|{m}"]), "min": min(raw[f"{c}|{m}"]),
                      "max": max(raw[f"{c}|{m}"])} for m in MODOS}
        res[c]["rust_sobre_c_estricto"] = res[c]["rust"]["mediana_us_por_paso"] / res[c]["c-contador"]["mediana_us_por_paso"]
        res[c]["rust_sobre_c_fast"] = res[c]["rust"]["mediana_us_por_paso"] / res[c]["c-fast"]["mediana_us_por_paso"]
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "tiempos.json").write_text(json.dumps({"nota": __doc__.strip(), "crudo": raw, "resumen": res}, indent=1, ensure_ascii=False))
    for c, v in res.items():
        print(c, {m: round(v[m]["mediana_us_por_paso"], 1) for m in MODOS},
              "rust/c", round(v["rust_sobre_c_estricto"], 3), "rust/c-fast", round(v["rust_sobre_c_fast"], 3))


if __name__ == "__main__":
    main(sys.argv[1:])
