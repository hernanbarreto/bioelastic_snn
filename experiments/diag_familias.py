"""Diseño: cuánto tarda y cuántas veces cambia de actos en las familias, donde los actos nunca cambian. Vidas ya leídas; guarda en results/familias/.

    BIOELASTIC_NUCLEO=1 python experiments/diag_familias.py familia|familia_muda|secuencia desde hasta brazo,...
"""
import json
import sys

import diag_cuerpo as C  # noqa: I001
import numpy as np

V, SAL = C.V, C.V.X.RAIZ / "results" / "familias"
X = V.X.CONDICIONES
T = X["cu_V2"]
ram = lambda **k: {**T, "ramas": dict(T["ramas"], **k)}  # noqa: E731
suf = lambda **k: {**T, "suficiencia": dict(T["suficiencia"], **k)}  # noqa: E731
X.update(cu_sin_antes=suf(mejorando=False, ya=False, cierra=False), cu_sin_vieron=ram(vieron=False), cu_sin_reparte={**T, "reparte_sabe": False}, cu_sin_descansa=suf(descansa=False),
         cu_sin_examen={**T, "suficiencia": X["cu_base"]["suficiencia"], "reparte_sabe": False})
m, S, B = sys.argv[1], range(int(sys.argv[2]), int(sys.argv[3])), sys.argv[4].split(",")
V.X.SALIDA = SAL
K = V.EN.criterios(m)[1]
V.X.correr(m, [f"cu_{b}" for b in B], S, K)
R = {b: [json.loads((SAL / m / f"cu_{b}" / f"s{s}.json").read_text()) for s in S] for b in B}
n = 3 if m.startswith("familia") else 5
ME = {"domina": lambda r: sum(float(V.X.hasta_dominar(f, K)) for f in r["fases"][:n])}
for i in range(n):
    ME[f"  fase {i + 1}"] = lambda r, i=i: float(V.X.hasta_dominar(r["fases"][i], K))
for g in R[B[0]][0]["sabe_final"]:
    ME[f"sabe al final {g}"] = lambda r, g=g: r["sabe_final"][g]["acierto"]
ME["cambia de actos"] = lambda r: sum(e[1] == "actos" for e in r["ramas"])
ME["ramas"] = lambda r: r["ramas_guardadas"]["total"]
print(f"== {m}, {len(S)} vidas, ± al 97.5 %")
for k, f in ME.items():
    y = np.array([f(r) for r in R[B[0]]], float)
    o = []
    for b in B:
        d = np.array([f(r) for r in R[b]], float) - y
        e = 2.28 * d.std(ddof=1) / len(d) ** 0.5
        o.append(f"{b} {(d + y).mean():.5g}" + ("" if b == B[0] else f" ({d.mean():+.3g} ± {e:.2g}{'*' if abs(d.mean()) > e else ''})"))
    print(f"   {k:26s}", "  ".join(o))
for b in B:
    z = []
    for r in R[b]:
        t = np.cumsum([0] + [f["pasos"] for f in r["fases"]]) - 4000
        z += [int(np.searchsorted(t, e[0], side="right")) for e in r["ramas"] if e[1] == "actos"]
    print(f"   {b}: vidas que cambian {sum(any(e[1] == 'actos' for e in r['ramas']) for r in R[b])}; en qué fase", dict(zip(*[x.tolist() for x in np.unique(z, return_counts=True)])))
