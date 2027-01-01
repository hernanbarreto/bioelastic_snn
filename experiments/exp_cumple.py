"""Cumplir (ramas.cumple) sobre el candidato (QMSAVC y despierta): una rama guardada a medias que después alcanza pasa a ser sabida.

    BIOELASTIC_NUCLEO=1 python experiments/exp_cumple.py correr|leer mundo desde hasta carpeta [vidas del candidato ya corridas]

Las dos vidas son la misma hasta la primera vez que una a medias alcanza. Por eso se corre el candidato en todas las semillas, y con la pieza solo donde eso
pasa; en las demás no hay nada que comparar. Mundos: los de diag_cuerpo.py y los de exp_desafios.py.
"""
import json
import sys

import diag_cuerpo as C  # noqa: I001  primero: prepara el entorno del núcleo antes de NumPy
import exp_version07 as V
import numpy as np

V.X.CONDICIONES["cu_cumple"] = {**V.X.CONDICIONES["cu_QMSAVCD"], "ramas": dict(V.X.CONDICIONES["cu_QMSAVCD"]["ramas"], cumple=True)}
SALE, CUMPLE = "cu_QMSAVCD", "cu_cumple"


def primera(r: dict):
    """(paso, rama) de la primera guardada a medias que después alcanza, o None."""
    ya = []
    for t, que, i in r["ramas"]:
        if que in ("guarda", "guarda a medias"):
            ya.append(que == "guarda")
        elif que == "borra" and 0 <= i < len(ya):
            ya.pop(i)
        elif que == "alcanza" and 0 <= i < len(ya) and not ya[i]:
            return t, i
    return None


def medidas(r: dict) -> dict:
    g, F = r["ramas_guardadas"], r["fases"]
    toca = (primera(r) or (r["pasos"],))[0]
    out = {f"final {k}": v["acierto"] for k, v in r["sabe_final"].items()}
    out |= {"final, el peor": min(out.values()), "completas": g["completas"], "ramas": g["total"], "borradas": g["borradas"], "energía": sum(f["energia_aprender"] for f in F) / r["pasos"]}
    fin, n = 0, [0, 0]
    for f in F:                                          # los intentos de las fases que empiezan después de la primera vez que una a medias alcanza
        fin, antes = fin + f["pasos"] if "pasos" in f else r["pasos"], fin
        if antes >= toca:
            n[0], n[1] = n[0] + sum(int(x) for x in f["intentos"]), n[1] + len(f["intentos"])
    return {k: float(v) for k, v in out.items()} | {"acierto en las fases que siguen": n[0] / n[1] if n[1] else float("nan")}


if __name__ == "__main__":
    que, m, S, sal = sys.argv[1], sys.argv[2], range(int(sys.argv[3]), int(sys.argv[4])), C.Path(sys.argv[5])
    ya = C.Path(sys.argv[6]) if len(sys.argv) > 6 else sal / m / SALE
    if que == "correr":
        for s in S:
            if not (ya / f"s{s}.json").exists():
                C.correr(m, [s], [SALE], sal)
            if primera(json.loads((ya / f"s{s}.json").read_text())) and not (sal / m / CUMPLE / f"s{s}.json").exists():
                C.correr(m, [s], [CUMPLE], sal)
    A = {s: json.loads((ya / f"s{s}.json").read_text()) for s in S}
    T = [s for s in S if primera(A[s])]
    R = {s: json.loads((sal / m / CUMPLE / f"s{s}.json").read_text()) for s in T}
    for s in T:                                          # hasta ahí tienen que ser la misma
        t = primera(A[s])[0]
        assert [e for e in A[s]["ramas"] if e[0] < t] == [e for e in R[s]["ramas"] if e[0] < t], s
    x, y = ({s: medidas(q[s]) for s in T} for q in (A, R))
    print(f"== {m}: pasa en {len(T)} de {len(S)} vidas. En esas, el candidato y con la pieza, 97.5 %")
    for k in x[T[0]]:
        a, b = (np.array([q[s][k] for s in T]) for q in (x, y))
        d = (b - a)[np.isfinite(b - a)]
        if len(d) < 3:
            continue
        e = 2.28 * d.std(ddof=1) / len(d) ** 0.5
        print(f"   {k:36s} {np.nanmean(a):.5g} a {np.nanmean(b):.5g}  {d.mean():+.4g} [{d.mean() - e:+.4g}, {d.mean() + e:+.4g}]{'*' if abs(d.mean()) > e else ''}   mejor {int((d > 0).sum())}, peor {int((d < 0).sum())}")
