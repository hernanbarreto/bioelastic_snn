"""¿Mirar adelante daña Atrapar, Pong o CartPole? Pares contra el candidato (cu_ZL), con las medidas de exp_version07. Diseño: semillas 542000 a 544999.

    python experiments/diag_adelante_dano.py correr|leer mundo,... desde hasta [fuerza o distancias:fuerza,...]
"""
from __future__ import annotations

import sys

import diag_cuerpo as C  # noqa: I001  primero: prepara el entorno del núcleo antes de NumPy
import numpy as np

K = C.V.X.CONDICIONES
SAL = C.SAL.parent / "diag" / "adelante_dano"


def brazos(F: list[str]) -> list[str]:
    for f in F:                             # fuerza, o distancias:fuerza
        h, _, q = f.rpartition(":")
        K[f"cu_A{f}"] = {**K["cu_ZL"], "adelante": int(h or 3), "adelante_fuerza": float(q)}
    return ["cu_ZL", *(f"cu_A{f}" for f in F)]


if __name__ == "__main__":
    que, M, a, b = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3]), int(sys.argv[4])
    B, S = brazos((sys.argv[5] if sys.argv[5:] else "10,30").split(",")), range(a, b)
    for m in M:
        if que == "correr":
            C.correr(m, S, B, SAL)
        R = {c: C.V.datos(m, c, S, SAL) for c in B}
        D = [s for s in S if all(s in r for r in R.values())]
        if len(D) < 2:
            continue
        Q = {c: C.medidas(m, {s: R[c][s] for s in D}) for c in B}
        print(f"\n== {m}, {len(D)} pares; más o menos, 97.5 %", flush=True)
        for k in Q[B[0]]:
            V = {c: np.array([Q[c][k][0][s] for s in D], float) for c in B}
            x = V[B[0]]
            f = [f"base {np.nanmean(x):.4g}"]
            for c in B[1:]:
                d = V[c] - x
                e = 2.3 * np.nanstd(d, ddof=1) / len(D) ** 0.5
                f.append(f"{c[3:]} {np.nanmean(V[c]):.4g} ({np.nanmean(d):+.3g} ± {e:.2g}{'*' if abs(np.nanmean(d)) > e else ''})")
            print(f"   {k:44s}", "  ".join(f), flush=True)
