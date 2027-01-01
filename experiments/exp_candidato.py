"""Confirmación del candidato contra la 0.7.0 (experiments/candidato_criterios.json; registro 6.47).

    BIOELASTIC_NUCLEO=1 python experiments/exp_candidato.py correr|leer mundo,...

Una vida por archivo, en results/candidato/<mundo>/<brazo>/; retoma. Solo se lee la tanda completa, una vez.
"""
from __future__ import annotations

import json
import subprocess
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


def codigo() -> str:
    """El último commit que tocó el código, y si hay cambios sueltos."""
    g = lambda *a: subprocess.run(["git", *a, "--", "bioelastic", "nucleo/tasas/src", "experiments"], cwd=RAIZ, capture_output=True, text=True, check=True).stdout.strip()  # noqa: E731
    return g("log", "-1", "--format=%h") + ("+cambios" if g("status", "--porcelain") else "")


def firmar() -> None:
    """Cada vida guarda con qué código se corrió."""
    de = codigo()
    for x in {id(z): z for z in (V.X, V.EN, D.J.N.XF)}.values():
        if hasattr(x, "_guardar"):
            x._guardar = lambda f, d, antes=x._guardar: antes(f, {**d, "_commit": de})
    vive = V.X.vivir_motor                                                   # las vidas de guion las guarda enteras exp_desafios.py

    def con_examen(nombre, cond, s, K=None):                                 # el examen congelado de la 0.7.0, que sigue percibiendo (enmienda 1)
        K = K or V.X.criterios()
        K["guiones"][nombre]["examen_anota"] = True
        return {**vive(nombre, cond, s, K), "_commit": de}
    V.X.vivir_motor = con_examen
    SAL.mkdir(parents=True, exist_ok=True)
    with (SAL / "corridas.log").open("a") as f:                              # elegir guarda de a muchas en un archivo: ahí queda solo acá
        f.write(f"{de} {' '.join(sys.argv[2:])}\n")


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
        T = {k: {b: np.array([r[s][k] for s in S], float) for b, r in R.items()} for k in R["base"][S[0]] if k != "_commit"}
    else:
        if m.startswith("quietud"):                                          # un solo juego, sin examen al final
            R = {b: {s: {"sabe_final": {}, **x} for s, x in r.items()} for b, r in R.items()}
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
    if sys.argv[1] == "correr":
        firmar()
    for m_ in sys.argv[2].split(","):
        (correr if sys.argv[1] == "correr" else leer)(m_)
