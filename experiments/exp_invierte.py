"""invierte sobre la 0.8.0 en MountainCar y W4, de a pares (experiments/invierte_criterios.json). La batería: experiments/reales/exp_luz.py.

    BIOELASTIC_NUCLEO=1 python experiments/exp_invierte.py correr|leer mundo,...          # una vida por archivo; retoma; solo se lee la tanda completa
"""
from __future__ import annotations

import json
import sys

import mundos as M  # noqa: I001  primero: prepara el entorno del núcleo antes de NumPy
import numpy as np
from scipy import stats

CR = json.loads((M.X.RAIZ / "experiments" / "invierte_criterios.json").read_text())["juegos"]
SAL = M.X.RAIZ / "results" / "invierte"
M.CONDICIONES["invierte"] = {"invierte": True}
DECIDEN = {"montana": ("retorno", "sostiene"), "w4": ("muere",)}


def leer(m: str) -> None:
    S = list(range(*CR[m]))
    a, b = (M.datos(m, c, S, SAL) for c in ("0.8.0", "invierte"))
    if min(len(a), len(b)) < len(S):
        raise SystemExit(f"{m}: falta completar la tanda ({len(a)} y {len(b)} de {len(S)})")
    z = stats.norm.ppf(1 - 0.05 / 2 / 3)
    print(f"== {m}, {len(S)} pares, 98.3 %")
    for q in a[S[0]]:
        if not isinstance(a[S[0]][q], (int, float)) or q.startswith("_"):
            continue
        x, y = (np.array([float(v[s][q]) for s in S]) for v in (a, b))
        d = y - x
        e = z * d.std(ddof=1) / len(S) ** 0.5
        print(f"   {q:20s} {x.mean():.5g} a {y.mean():.5g}   {d.mean():+.4g} [{d.mean() - e:+.4g}, {d.mean() + e:+.4g}]{'  DECIDE' if q in DECIDEN[m] else ''}{' *' if abs(d.mean()) > e > 0 else ''}")


if __name__ == "__main__":
    for m_ in sys.argv[2].split(","):
        M.correr(m_, list(range(*CR[m_])), ["0.8.0", "invierte"], SAL) if sys.argv[1] == "correr" else leer(m_)
