"""Ubicarse y elegir, en dos escalones sobre la red vigente (experiments/escalon5_criterios.json; registro 6.41).

    exp_escalon5.py correr mundo|elegir|w4 | leer mundo|elegir|w4        # con BIOELASTIC_NUCLEO=1; retoma. Solo se lee la tanda completa
"""
from __future__ import annotations

import json
import sys

import exp_mapa as M  # noqa: I001  primero: prepara el entorno del núcleo antes de NumPy
import exp_conjunta as J
import numpy as np
from scipy.stats import binomtest

EN, G, Q, T, X = M.EN, M.G, M.Q, M.T, M.X
CR = json.loads((X.RAIZ / "experiments" / "escalon5_criterios.json").read_text())
SALIDA = X.RAIZ / "results" / "escalon5"
CONDS = CR["w4"]["brazos"]
PARES = [("hr_ubica", "hr"), ("hr_nunca", "hr_ubica"), ("hr_nunca", "hr")]


def semillas(m: str) -> range:
    return range(*(CR[m]["semillas"] if m in ("elegir", "w4") else CR["mundos"][m]))


def de(m: str, c: str) -> range:
    """Las semillas de ese brazo: en los juegos sueltos el tercero se corre en las primeras 30, salvo que alguna no sea la misma vida."""
    S = semillas(m)
    if c != "hr_nunca" or m not in T.SUELTOS:
        return S
    a, b = (datos(m, x, S[:30]) for x in ("hr_nunca", "hr_ubica"))
    return S if len(a) == len(b) == 30 and a != b else S[:30]


def datos(m: str, c: str, S) -> dict:
    return {s: json.loads(f.read_text()) for s in S if (f := SALIDA / m / c / f"s{s}.json").exists()}


def vida_w4(c: str, s: int) -> dict:
    return {k: float(v) for k, v in J.N.medidas("w4", J.N.vida_w4(X.con_cuerpo(X.CONDICIONES[c], "w4"), s)).items()}


def correr(m: str) -> None:
    S = semillas(m)
    if m == "elegir":
        for i in range(S.start, S.stop, 10):
            for c in CONDS:
                G.correr([G.cadena(s, M.llegadas(s), c) for s in range(i, i + 10)], SALIDA / m / f"{c}.jsonl")
    elif m == "w4" or m in T.SUELTOS:
        for _ in range(2):                              # la segunda vuelta solo corre algo si el tercer brazo no salió idéntico
            for c in CONDS:
                for s in de(m, c):
                    f = SALIDA / m / c / f"s{s}.json"
                    if not f.exists():
                        EN._guardar(f, vida_w4(c, s) if m == "w4" else Q.vida(m, c, s))
    else:
        X.SALIDA = SALIDA
        X.correr(m, CONDS, S, EN.criterios(m)[1])


def leer(m: str) -> None:
    S, out = semillas(m), {}
    if m == "elegir":
        R = {c: {r["semilla"]: r["R"] for r in map(json.loads, (SALIDA / m / f"{c}.jsonl").read_text().splitlines())} for c in CONDS}
        if any(s not in R[c] for c in CONDS for s in S):
            raise SystemExit("falta completar la tanda")
        p = lambda c, x, n: [G.medidas(R[c][s][f"{x} -> {n}"])["p100"] for s in S]  # noqa: E731
        for n, D in M.DE.items():
            for c in CONDS:
                v = {q: p(c, x, n) for q, x in D.items()}
                vale, elige = (X.comparar(v[q], v["nueva"], 1, techo=True) for q in ("techo", "estorba ultima"))
                print(f"## {n}, {c}:", "NO MIDE" if vale["ic"][0] <= 0 else "ELIGE" if elige["ic"][0] > 0 else "NO ELIGE", {q: round(float(np.mean(x)), 3) for q, x in v.items()})
                out[f"{n}, {c}: solo la que ayuda contra recién nacida"], out[f"{n}, {c}: estorba última contra recién nacida"] = vale, elige
    else:
        L = {c: datos(m, c, de(m, c)) for c in CONDS}
        if any(len(L[c]) < len(de(m, c)) for c in CONDS):
            raise SystemExit("falta completar la tanda")
        for a, b in PARES:
            s_ = [s for s in S if s in L[a] and s in L[b]]
            if m == "w4" or m in T.SUELTOS:
                print(f"## {m}: {a} y {b}, vidas idénticas {sum(L[a][s] == L[b][s] for s in s_)} de {len(s_)}")
            if m == "w4" or len(s_) < len(S):
                continue
            A, B = (T.medidas(m, {s: L[c][s] for s in s_}, EN.criterios(m)[1]) for c in (a, b))
            for k, (x, signo, prop) in A.items():
                V = [s for s in s_ if np.isfinite(x[s]) and np.isfinite(B[k][0][s])]
                out[f"{k}: {a} contra {b}"] = X.comparar([x[s] for s in V], [B[k][0][s] for s in V], signo, techo=prop)
            if m == "acrobot":
                x, y = (np.array([L[c][s]["final"] < -130 for s in s_]) for c in (a, b))
                i, j = int((x & ~y).sum()), int((y & ~x).sum())
                print(f"## trabadas: {a} {x.sum()}, {b} {y.sum()}; se traban {i} y se destraban {j}, p {binomtest(i, i + j).pvalue if i + j else 1:.3f}")
    print("##", m)
    for k, v in out.items():
        T._linea(k, v)
    EN._guardar(SALIDA / f"informe_{m}.json", out)


if __name__ == "__main__":
    {"correr": correr, "leer": leer}[sys.argv[1]](*sys.argv[2:])
