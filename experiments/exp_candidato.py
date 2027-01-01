"""Confirmación del candidato contra la 0.7.0 (experiments/candidato_criterios.json; registro 6.47).

    BIOELASTIC_NUCLEO=1 python experiments/exp_candidato.py correr|leer mundo,...

Una vida por archivo, en results/candidato/<mundo>/<brazo>/; retoma. Solo se lee la tanda completa, una vez.
"""
from __future__ import annotations

import json
import sys

import diag_cuerpo as C  # noqa: I001  primero: prepara el entorno del núcleo antes de NumPy
import diag_memoria as D
import exp_version07 as V
import numpy as np

RAIZ = D.J.N.RAIZ
CR = json.loads((RAIZ / "experiments" / "candidato_criterios.json").read_text())
SAL = RAIZ / "results" / "candidato"
B = {"base": "cu_base", "cand": "cu_ZL"}
K = V.X.CONDICIONES
D.brazo = D.J.brazo = V.A.brazo = V.A.J.brazo = lambda b: dict(K[B.get(b, b)])
SUELTOS = ("w4", "buscar", "esquivar", "sesion", "breakout")


def semillas(m: str) -> list[int]:
    return list(range(*CR["mundos"][m]))


def suelta(m: str, b: str, s: int) -> dict:
    if m in ("w4", "buscar", "esquivar"):
        return D.vida(m, B[b], s)
    from bioelastic.mundo import nucleo
    k = V.X.con_cuerpo(dict(K[B[b]]), "pong" if m == "sesion" else m)
    if m == "sesion":                                                       # los primeros 20 minutos de Pong, como bancos060.py
        from bioelastic.mundo.pong import metricas, recortar
        q = metricas(recortar(nucleo.vida("pong", s, 10_000, cerebro=k), 10_000))["resto"]
        return {"largo": q["largo_medio"], "tasa": q["tasa_golpe"], "golpes": q["golpes"], "errores": q["errores"]}
    from exp_bateria import _criterios, metricas_vida
    q = metricas_vida("breakout", nucleo.vida("breakout", s, 200_000, cerebro=k), _criterios())
    return {"ladrillos": q["final"], "criterio": float(q["llega"]), "pasos": q["pasos_hasta"], "episodios": q["episodios"]}


def correr(m: str) -> None:
    if m not in SUELTOS:
        C.correr(m, semillas(m), list(B.values()), SAL)
        return
    for s in semillas(m):
        for b in B:
            f = SAL / m / B[b] / f"s{s}.json"
            if not f.exists():
                D.J.N.XF._guardar(f, suelta(m, b, s))
                print(m, b, s, flush=True)


def leer(m: str) -> None:
    S = semillas(m)
    R = {b: ({s: json.loads(f.read_text()) for s in S if (f := SAL / m / c / f"s{s}.json").exists()} if m != "elegir" else V.datos(m, c, S, SAL)) for b, c in B.items()}
    if any(len(r) < len(S) for r in R.values()):
        raise SystemExit(f"{m}: falta completar la tanda {({b: len(r) for b, r in R.items()})}")
    if m in SUELTOS:
        T = {k: {b: np.array([r[s][k] for s in S], float) for b, r in R.items()} for k in R["base"][S[0]]}
    else:
        Q = {b: C.medidas(m, r) for b, r in R.items()}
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
        i = D.J.N.XV.ic(x, 0.975)
        e = 0 <= min(np.nanmin(v["base"]), np.nanmin(v["cand"])) and max(np.nanmax(v["base"]), np.nanmax(v["cand"])) <= 1 and 1 - w >= 1.5 * (1 - u)
        d = [np.nanpercentile(v[b], 90 if any(q in k for q in ("domina", "pasos", "falla", "volver") if k != "volver_40") else 10) for b in B]
        print(f"   {k:50s} {u:.5g} a {w:.5g}  {x.mean():+.4g} [{i[0]:+.4g}, {i[1]:+.4g}]{'*' if i[0] * i[1] > 0 else ''}{' E' if e else ''}   décimo peor {d[0]:.4g} a {d[1]:.4g}")
    if m == "acrobot":
        print("   trabadas", {b: int((v < -130).sum()) for b, v in T["retorno"].items()})
    if "llega" in T:
        print("   no lo dominan", {b: int((v < 1).sum()) for b, v in T["llega"].items()})


if __name__ == "__main__":
    for m_ in sys.argv[2].split(","):
        (correr if sys.argv[1] == "correr" else leer)(m_)
