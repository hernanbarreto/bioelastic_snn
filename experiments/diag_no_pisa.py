"""Diseño: una rama a medias solo se sigue cambiando si lo que ve es lo normal de ella (ramas.no_pisa), sobre la 0.8.0 y en sus vidas ya leídas.

    BIOELASTIC_NUCLEO=1 python experiments/diag_no_pisa.py correr|leer mundo desde hasta carpeta vidas_de_la_0.8.0
    BIOELASTIC_NUCLEO=1 python experiments/diag_no_pisa.py igual          # Python y el núcleo, en dos vidas donde actúa

La 0.8.0 no se corre de nuevo: sus vidas son las de la confirmación (<carpeta>/<mundo>/cu_ZL). Corta a los 18 minutos y retoma.
"""
import json
import os
import sys
import time
from pathlib import Path

import mundos as M  # noqa: I001  primero: prepara el entorno del núcleo antes de NumPy
import numpy as np

from bioelastic.mundo import cerebro as C

T0 = time.time()


def ramas(r: dict) -> dict:
    H = [x[1] for x in r["ramas"]]
    return {"ramas totales": r["ramas_guardadas"]["total"], "borradas": H.count("borra"), "pasos de la vida": r["pasos"]}


def leer(m, S, nueva: Path, vieja: Path) -> None:
    A, B = M.datos(m, "cu_ZL", S, vieja), M.datos(m, "no_pisa", S, nueva)
    S = [s for s in S if s in A and s in B]
    limpio = lambda r: {k: v for k, v in r.items() if "segundo" not in k and k not in ("codigo", "_commit", "cond")}  # noqa: E731
    Z = [s for s in S if limpio(A[s]) != limpio(B[s])]
    print(f"== {m}: {len(S)} vidas, distintas {len(Z)}. La 0.8.0, con no_pisa, diferencia al 97.5 %")
    Qa, Qb = (M.medidas(m, {s: R[s] for s in S}) for R in (A, B))
    T = {k: [[Q[k][0][s] for s in S] for Q in (Qa, Qb)] for k in Qa if k in Qb}
    if "ramas" in A[S[0]] and isinstance(A[S[0]]["ramas"], list):
        T.update({k: [[ramas(R[s])[k] for s in S] for R in (A, B)] for k in ramas(A[S[0]])})
    for k, (a, b) in T.items():
        a, b = np.array(a, float), np.array(b, float)
        d = (b - a)[np.isfinite(b - a)]
        if len(d) < 3 or not d.any():
            continue
        i = M.X.ic(d)
        cero = f"   en 0: {int((a == 0).sum())} a {int((b == 0).sum())}; bajo 0.8: {int((a < .8).sum())} a {int((b < .8).sum())}" if "final" in k and np.nanmax(a) <= 1 else ""
        print(f"   {k:44s} {np.nanmean(a):.5g} a {np.nanmean(b):.5g}  {d.mean():+.4g} [{i[0]:+.4g}, {i[1]:+.4g}]{'*' if i[0] * i[1] > 0 else ''}   sube {int((d > 0).sum())}, baja {int((d < 0).sum())}{cero}")


if __name__ == "__main__":
    M.CONDICIONES.update(cu_ZL={}, no_pisa={})
    if sys.argv[1] == "igual":
        C.DE_LO_NUEVO["no_pisa"] = True
        K = M.X.criterios("familia") if M.X.criterios.__code__.co_argcount else M.X.criterios()
        for x in ("carro", "pong'"):
            K["desafios"][x] = {**K["desafios"][x], "tope": 5000, "quedarse": 0}
        for s in (90, 91, 92):
            r = []
            for motor in "01":
                os.environ["BIOELASTIC_NUCLEO"] = motor
                v = json.loads(json.dumps(M.X.vivir_motor("familia", "no_pisa", s, K), default=float))
                r.append({k: x for k, x in v.items() if "segundo" not in k and k not in ("motor", "codigo", "con_mapa")})
            print(s, "igual" if r[0] == r[1] else [k for k in r[0] if r[0][k] != r[1].get(k)], [x[1:] for x in r[1]["ramas"]][-12:], flush=True)
        raise SystemExit
    m, S, nueva, vieja = sys.argv[2], range(int(sys.argv[3]), int(sys.argv[4])), Path(sys.argv[5]), Path(sys.argv[6])
    if sys.argv[1] == "correr":
        C.DE_LO_NUEVO["no_pisa"] = True
        for s in S:
            if not (nueva / m / "no_pisa" / f"s{s}.json").exists() and time.time() - T0 < 1080:
                M.correr(m, [s], ["no_pisa"], nueva)
    leer(m, S, nueva, vieja)
