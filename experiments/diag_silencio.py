"""Diagnóstico de F13 (silencio de la causa vieja, BioElasticNet._silent): por qué baja el
cambio de etiqueta (10 <-> 12) en validación, sobre todo con la semilla 11 (final 0.58 contra
0.88 sin el silencio; results/consolidacion_f13_validacion5.json).

Corre el escenario de cambio con la red por defecto (c2) dos veces, con el silencio y sin él
(«fijo»: `_silent` siempre devuelve True, la red de agent/estabilidad5), y registra cada
veredicto que pasa el umbral: paso, par (a -> b), si el silencio lo frena y por qué (rama del
nombre o de la causa, f, m, entradas con el nombre a), y cada reconsolidación (cuántos recuerdos).

  OMP_NUM_THREADS=1 nice -n 10 python3 experiments/diag_silencio.py --seed 11

Necesita el código del silencio (commit 12af4f7 de agent/estabilidad5-veredicto; se borró
después porque no pasó la regla). Resultados en results/diag_silencio/.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from common import RESULTS
from exp_consolidation import C2, DRIFT, drift_row, load_data, run_scenario, split_data
from bioelastic.network import BioElasticNet

OUT = RESULTS / "diag_silencio"


def run(seed: int, variant: str, data) -> dict:
    log = []
    silent0, relabel0 = BioElasticNet._silent, BioElasticNet._relabel

    def silent(self, a, Ai):
        n_a = float(self._cf_n[a])
        y = self.ep["y"][:self.layer.n]
        f = len(Ai) / max(float(np.sum(y == a)), 1.0)
        m = n_a - float(self.ep["cf"][Ai].max()) if len(Ai) else 0.0
        gap = float(self.layer.t - self._cf_last[a]); K = float(np.log(max(n_a, 1.0) / self.REASSIGN_ALPHA))
        r = silent0(self, a, Ai)
        log.append(dict(ev="test", t=int(self.layer.t), a=int(a), n_a=n_a, Ai=int(len(Ai)),
                        a_all=int(np.sum(y == a)), f=f, m=m, gap=gap, K_gap=K * float(self._cf_g[a]),
                        silent=bool(r)))
        return True if variant == "fijo" else r

    def relabel(self, cols, a, b):
        log.append(dict(ev="relabel", t=int(self.layer.t), a=int(a), b=int(b), n=int(len(cols))))
        return relabel0(self, cols, a, b)
    BioElasticNet._silent, BioElasticNet._relabel = silent, relabel
    try:
        r = run_scenario("drift", C2, seed, data, phases=DRIFT)
    finally:
        BioElasticNet._silent, BioElasticNet._relabel = silent0, relabel0
    row = drift_row(C2, seed, r)
    return dict(row=row, log=log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    D = split_data(load_data())["val"]
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for variant in ("fijo", "silencio"):
        out = OUT / f"cambio_s{a.seed}_{variant}.json"
        if out.exists():
            res[variant] = json.loads(out.read_text())
        else:
            res[variant] = run(a.seed, variant, D)
            out.write_text(json.dumps(res[variant], indent=1, default=float))
        rw = res[variant]["row"]
        print(f"== {variant} s{a.seed}: a los 200 {rw['full_swapped_mid']:.3f}, final {rw['full_swapped_end']:.3f}, "
              f"vecinas {rw['full_kept_end']:.3f}", flush=True)
        tests = [e for e in res[variant]["log"] if e["ev"] == "test"]
        rel = [e for e in res[variant]["log"] if e["ev"] == "relabel"]
        print(f"   pruebas del silencio: {len(tests)}, frenadas {sum(not e['silent'] for e in tests)}; "
              f"reconsolidaciones: {len(rel)}", flush=True)
        for e in res[variant]["log"][:60]:
            if e["ev"] == "relabel":
                print(f"   t={e['t']} reconsolida {e['a']}->{e['b']}: {e['n']}", flush=True)
            else:
                print(f"   t={e['t']} prueba a={e['a']} silencio={e['silent']} f={e['f']:.2f} m={e['m']:.0f} "
                      f"n_a={e['n_a']:.0f} viejos={e['Ai']}/{e['a_all']} hueco={e['gap']:.0f} (K*g={e['K_gap']:.0f})",
                      flush=True)


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior()         # medición cerrada: su «default» es el de entonces, sin sueño (README 6.26)
    main()
