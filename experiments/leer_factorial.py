"""Tabla del observador del factorial (descriptivo): media por celda de cada señal en tramos de la vida.

    python experiments/leer_factorial.py JUEGO [--dir medicion] [--tramos 4]
"""
from __future__ import annotations

import argparse
import json

import numpy as np

import exp_factorial as XF


def tabla(juego: str, d: str, tramos: int = 4) -> dict:
    out = {}
    for c in XF.CELDAS:
        R = [json.loads(f.read_text()) for f in sorted((XF.SALIDA / d / juego / c).glob("s*.json"))]
        if not R:
            continue
        claves = [k for k in R[0]["observado"][0] if k != "t"]
        out[c] = {"n": len(R)}
        for k in claves:
            X = np.array([[np.nan if v[k] is None else v[k] for v in r["observado"]] for r in R], float)
            out[c][k] = [float(np.nanmean(p)) for p in np.array_split(X, tramos, axis=1)]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("juego")
    ap.add_argument("--dir", default="medicion")
    ap.add_argument("--tramos", type=int, default=4)
    a = ap.parse_args()
    T = tabla(a.juego, a.dir, a.tramos)
    for k in next(iter(T.values())):
        if k != "n":
            print(k)
            for c, v in T.items():
                print(f"  {c} n={v['n']}", " ".join(f"{x:9.4g}" for x in v[k]))
