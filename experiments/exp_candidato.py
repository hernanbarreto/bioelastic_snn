"""Confirmación de la 0.8.0 contra la 0.7.0 (experiments/candidato_criterios.json; registro 6.48).

    BIOELASTIC_NUCLEO=1 python experiments/exp_candidato.py correr|leer mundo,...

Una vida por archivo, en results/version08/<mundo>/<brazo>/; retoma. Solo se lee la tanda completa, una vez.
"""
from __future__ import annotations

import json
import subprocess
import sys

import mundos as M  # noqa: I001  primero: prepara el entorno del núcleo antes de NumPy
import numpy as np

RAIZ = M.X.RAIZ
CR = json.loads((RAIZ / "experiments" / "candidato_criterios.json").read_text())
SAL = RAIZ / "results" / "version08"
B = {"base": "cu_base", "cand": "cu_ZL"}                                     # la carpeta de cada una: los nombres con que se midieron
M.CONDICIONES.update(cu_base=M.CONDICIONES["0.7.0"], cu_ZL=M.CONDICIONES["0.8.0"])


def codigo() -> str:
    """El último commit que tocó el código, y si hay cambios sueltos."""
    g = lambda *a: subprocess.run(["git", *a, "--", "bioelastic", "nucleo/tasas/src", "experiments"], cwd=RAIZ, capture_output=True, text=True, check=True).stdout.strip()  # noqa: E731
    return g("log", "-1", "--format=%h") + ("+cambios" if g("status", "--porcelain") else "")


def firmar() -> None:
    """Cada vida guarda con qué código se corrió. Las de elegir van de a muchas en un archivo: ahí queda solo en corridas.log."""
    M.FIRMA["_commit"] = codigo()
    SAL.mkdir(parents=True, exist_ok=True)
    with (SAL / "corridas.log").open("a") as f:
        f.write(f"{M.FIRMA['_commit']} {' '.join(sys.argv[2:])}\n")


def semillas(m: str) -> list[int]:
    return list(range(*CR["mundos"][m]))


def leer(m: str) -> None:
    S = semillas(m)
    R = {b: M.datos(m, c, S, SAL) for b, c in B.items()}
    if any(len(r) < len(S) for r in R.values()):
        raise SystemExit(f"{m}: falta completar la tanda {({b: len(r) for b, r in R.items()})}")
    Q = {b: M.medidas(m, r) for b, r in R.items()}
    T = {k: {b: np.array([Q[b][k][0][s] for s in S], float) for b in R} for k in Q["base"]}
    igual = sum(all(np.array_equal(v["base"][i], v["cand"][i], equal_nan=True) for v in T.values()) for i in range(len(S)))
    print(f"\n== {m}, {len(S)} pares. 97.5 %; * lo excluye el 0. E: en una proporción, la parte que falla crece la mitad o más. Con todas las medidas iguales, {igual}")
    for k, v in T.items():
        x = v["cand"] - v["base"]
        x = x[np.isfinite(x)]
        u, w = np.nanmean(v["base"]), np.nanmean(v["cand"])
        if len(x) < 3 or not x.any():
            print(f"   {k:50s} {u:.5g} igual")
            continue
        i = M.X.ic(x)
        e = 0 <= min(np.nanmin(v["base"]), np.nanmin(v["cand"])) and max(np.nanmax(v["base"]), np.nanmax(v["cand"])) <= 1 and 1 - w >= 1.5 * (1 - u)
        d = [np.nanpercentile(v[b], 90 if any(q in k for q in ("domina", "pasos", "falla", "volver") if k != "volver_40") else 10) for b in B]
        print(f"   {k:50s} {u:.5g} a {w:.5g}  {x.mean():+.4g} [{i[0]:+.4g}, {i[1]:+.4g}]{'*' if i[0] * i[1] > 0 else ''}{' E' if e else ''}   décimo peor {d[0]:.4g} a {d[1]:.4g}")
    if m == "acrobot":
        print("   trabadas", {b: int((v < -130).sum()) for b, v in T["retorno"].items()})
    if "llega" in T:
        print("   no lo dominan", {b: int((v < 1).sum()) for b, v in T["llega"].items()})


if __name__ == "__main__":
    if sys.argv[1] == "correr":
        firmar()
    for m_ in sys.argv[2].split(","):
        M.correr(m_, semillas(m_), list(B.values()), SAL) if sys.argv[1] == "correr" else leer(m_)
