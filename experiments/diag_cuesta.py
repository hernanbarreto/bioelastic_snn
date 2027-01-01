"""¿Cuánto aprendizaje cuestan los exámenes que no aprueba, y dónde queda lo que sabe? Familia sin símbolo, vidas ya leídas; guarda en results/cuesta/.

    BIOELASTIC_NUCLEO=1 python experiments/diag_cuesta.py desde hasta brazo
"""
import json
import os
import sys

os.environ["BIOELASTIC_MODOS"] = "1"
import diag_cuerpo as C  # noqa: E402,I001
import numpy as np  # noqa: E402

V, m = C.V, "familia_muda"
S, b = range(int(sys.argv[1]), int(sys.argv[2])), sys.argv[3]
V.X.SALIDA = V.X.RAIZ / "results" / "cuesta"
K = V.EN.criterios(m)[1]
V.X.correr(m, [f"cu_{b}"], S, K)
R = [json.loads((V.X.SALIDA / m / f"cu_{b}" / f"s{s}.json").read_text()) for s in S]
J = [f["nombre"] for f in R[0]["fases"][:3]]
for k, g in enumerate(J):
    falla, aprueba, n, antes = [], [], [], []
    for r in R:
        ini = sum(f["pasos"] for f in r["fases"][:k])
        fin = ini + float(V.X.hasta_dominar(r["fases"][k], K))                    # los pasos hasta dominarlo
        x = [e for e in r["examenes"] if ini <= e[0] < fin]
        falla.append(sum(min(e[1], fin) - e[0] for e in x if not e[2]))
        aprueba.append(sum(min(e[1], fin) - e[0] for e in x if e[2]))
        n.append(sum(not e[2] for e in x))
        antes.append(sum(min(c, fin) - a for (a, q), (c, _) in zip(r["cambios_sabe"], [*r["cambios_sabe"][1:], [10 ** 9, 0]]) if q and ini <= a < fin))
    print(f"{g}: hasta dominarlo, por vida: exámenes que no aprueba {np.mean(n):.2f}, {np.mean(falla):.0f} pasos (vidas con alguno {np.mean(np.array(n) > 0):.2f}); en los que aprueba {np.mean(aprueba):.0f}; dándose por sabida sin haberlo dominado {np.mean(antes):.0f} pasos")
# dónde queda lo que sabe: cada rama sola, y la red viva, al terminar
L = []
for r in R:
    q = r["fases"][-1].get("solas", {"ramas": []})
    L.append([max([x["acierto"].get(J[1], 0) for x in q["ramas"]] or [0]), r["sabe_final"][J[1]]["acierto"]])
L = np.array(L)
print("CartPole: alguna rama sola 0.8 o más", (L[:, 0] >= 0.8).mean(), "| la red al final, media", L[:, 1].mean().round(3), "| la red sí y ninguna rama sola", ((L[:, 1] >= 0.8) & (L[:, 0] < 0.8)).mean(), "| mejor rama sola, cuartiles", np.percentile(L[:, 0], [10, 25, 50, 75]).round(2))
