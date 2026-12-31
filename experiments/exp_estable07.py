"""¿El mapa cuesta estabilidad en Acrobot y MountainCar? (estable07_criterios.json)

    BIOELASTIC_NUCLEO=1 python experiments/exp_estable07.py correr|leer acrobot|montana|ampliacion
"""
from __future__ import annotations

import json
import sys

import exp_version07 as V  # noqa: I001  primero: prepara el entorno del núcleo antes de NumPy
import numpy as np
from scipy.stats import binomtest, norm

X = V.X
CR = json.loads((X.RAIZ / "experiments" / "estable07_criterios.json").read_text())
SAL = X.RAIZ / "results" / "estable07"
X.CONDICIONES["desvia"] = {**X.CONDICIONES["hr_todo"], "averigua": 0.05}
MEDIDAS = {"acrobot": {"lenta": lambda r: float(r["retorno"] < -130), "sostiene": lambda r: float(r["llega"] > 0 and r["sostiene"] > 0)},
           "montana": {"sostiene": lambda r: float(r["llega"] > 0 and r["sostiene"] > 0)}}


def cual(que: str) -> tuple[str, list[int], list[str]]:
    if que == "ampliacion":
        A = CR["ampliacion_montana"]
        return "montana", list(range(*A["semillas"])), A["brazos"]
    return que, list(range(*CR["mundos"][que])), list(CR["brazos"])


def correr(que: str) -> None:
    m, S, B = cual(que)
    V.correr(m, S, B, SAL)


def leer(que: str) -> dict:
    m, S, B = cual(que)
    D = {b: V.datos(m, b, S, SAL) for b in B}
    if any(len(d) < len(S) for d in D.values()):
        raise SystemExit("falta completar la tanda")
    if que == "ampliacion":
        P = V.semillas(m)                                               # las de la 0.6.0, traídas de 6759c6e6
        D, S = {b: {**V.datos(m, b, P), **D[b]} for b in B if b == "hr_todo"} | {"hr": {**V.datos(m, "hr", P, SAL), **D["hr"]}}, P + S
    out, z = {}, norm.ppf(1 - 0.025 / 2)
    for a, b in ((x, y) for i, y in enumerate(B) for x in B[i + 1:]):
        V_ = [s for s in S if s in D[a] and s in D[b]]
        for k, f in MEDIDAS[m].items():
            x, y = (np.array([f(D[c][s]) for s in V_]) for c in (a, b))
            mas, menos, d = int((x > y).sum()), int((x < y).sum()), x - y
            e = z * d.std(ddof=1) / len(d) ** 0.5
            out[f"{k}: {a} contra {b}"] = {"n": len(V_), a: int(x.sum()), b: int(y.sum()), "puntos": [100 * float(q) for q in (d.mean(), d.mean() - e, d.mean() + e)],
                                           "solo": [mas, menos], "p": float(binomtest(mas, mas + menos).pvalue) if mas + menos else 1.0}
            q = out[f"{k}: {a} contra {b}"]
            print(f"{que}, {k}: {a} {q[a]} contra {b} {q[b]} de {q['n']}: {q['puntos'][0]:+.1f} puntos [{q['puntos'][1]:+.1f}, {q['puntos'][2]:+.1f}], solo {mas} y {menos}, p {q['p']:.3f}")
        for k, s_ in (("retorno", 1), ("domina", -1)):
            c = X.comparar([D[a][s][k] for s in V_], [D[b][s][k] for s in V_], s_)
            out[f"{k}: {a} contra {b}"] = c
            print(f"{que}, {k}: {a} {c['pieza']:.1f} contra {b} {c['default']:.1f}, mejora {c['mejora']:+.1f} [{c['ic'][0]:+.1f}, {c['ic'][1]:+.1f}]")
    V.EN._guardar(SAL / f"informe_{que}.json", out)
    return out


if __name__ == "__main__":
    {"correr": correr, "leer": leer}[sys.argv[1]](sys.argv[2])
