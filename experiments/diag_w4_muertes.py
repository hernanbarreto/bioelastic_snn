"""Lectura exploratoria de las 136 vidas guardadas de W4 (después de ver el resultado; no confirma nada): cuándo mueren y qué
falla antes. Solo lee. python experiments/diag_w4_muertes.py"""
import os

import numpy as np

os.environ.setdefault("PIEZA", "sil")
import diag_w4 as W  # noqa: E402
import medir_silencio as MS  # noqa: E402

N = W.P.C._necesidad()
A, B = ([N._hecho(f"{N.PREFIJO}_{c}_s{s}") for s in range(5000, 5136)] for c in ("sil", "vm"))
a = MS.analizar("w4")
print("regla preinscrita, primera mirada:", {k: (v["estado"], round(v["dif"], 4), np.round(v["ic975"], 4).tolist(), round(v["margen"], 4))
                                             for k, v in a["nivel_1"].items()}, a["regla_8"])
for n, R in (("sil", A), ("default", B)):
    v = np.array([r["vida"] for r in R if r["murio"]])
    print(n, "mueren", len(v), "por tramo de la vida [4-8k, 8-14k, 14-22k, 22-30k]", np.histogram(v, [4000, 8000, 14000, 22000, 30001])[0].tolist())
    fin = []
    for r in R:
        if r["murio"]:
            t = [(x, k) for x, k in zip(r["cambios_t"], r["cambios_tipo"]) if x <= r["vida"]]
            if t:
                u = [x for x in t if x[1] == "nueva"]
                fin.append((t[-1][1], r["vida"] - t[-1][0], r["vida"] - u[-1][0] if u else None))
    print("   último cambio antes de morir:", {k: sum(f[0] == k for f in fin) for k in ("nueva", "vuelve")}, "pasos desde la última estación nueva, mediana",
          np.median([f[2] for f in fin if f[2] is not None]))
ic = lambda x, d=4: W.ic(x, d)  # noqa: E731
pares = {"todas": list(range(136)), "muere solo con la pieza": [i for i in range(136) if A[i]["murio"] and not B[i]["murio"]],
         "muere solo el default": [i for i in range(136) if B[i]["murio"] and not A[i]["murio"]]}
hasta = lambda r, T: r["pred_real_acierto_tercios"]  # noqa: E731
f = {
    "saturadas u apagadas, media de la vida": lambda r: np.mean([x[2] for x in r["serie_actividad"]]),
    "saturadas u apagadas, última ventana": lambda r: r["serie_actividad"][-1][2],
    "saturadas u apagadas, hasta 8 000": lambda r: np.mean([x[2] for x in r["serie_actividad"] if x[0] <= 8000]),
    "acierto con estación que vuelve": lambda r: r["acierto_por_tipo"].get("vuelve"),
    "acierto con estación nueva": lambda r: r["acierto_por_tipo"].get("nueva"),
    "acierto, primer tercio": lambda r: r["pred_real_acierto_tercios"][0],
    "acierto, último tercio": lambda r: r["pred_real_acierto_tercios"][2],
    "E al destete (paso 4 000)": lambda r: r["serie_E_cada_100"][39],
    "ración de la crianza": lambda r: r["racion"],
    "modo aprender": lambda r: r["modo_aprender_media"],
    "sinapsis por paso": lambda r: r["sinapsis"] / r["vida"],
}
for n, ii in pares.items():
    print("\n", n, len(ii))
    for k, g in f.items():
        x = [(g(A[i]), g(B[i])) for i in ii]
        x = [(p, q) for p, q in x if p is not None and q is not None and p == p and q == q]
        print(f"   {k:42s} sil {np.mean([p for p, _ in x]):.4f} default {np.mean([q for _, q in x]):.4f}  dif {ic([p - q for p, q in x])}")

# la crianza (pasos 0 a 4 000), desde el libro de energía al destete: aciertos = ingreso / 0.08, errores = penalidad / 0.04
print("\nCrianza")
cri = {"apuestas acertadas": lambda r: r["flujos_destete"]["ingreso"] / 0.08, "apuestas erradas": lambda r: r["flujos_destete"]["penalidad"] / 0.04,
       "acierto al apostar": lambda r: (r["flujos_destete"]["ingreso"] / 0.08) / max(r["flujos_destete"]["ingreso"] / 0.08 + r["flujos_destete"]["penalidad"] / 0.04, 1),
       "gasto": lambda r: r["flujos_destete"]["gasto"], "dolor": lambda r: r["flujos_destete"]["dolor"]}
temprano = [i for i in range(136) if A[i]["vida"] < 8000]
for n, ii in (("todas", range(136)), ("mueren con la pieza antes de 8 000", temprano)):
    print(" ", n, len(ii))
    for k, g in cri.items():
        x = [(g(A[i]), g(B[i])) for i in ii if A[i]["flujos_destete"] and B[i]["flujos_destete"]]
        print(f"     {k:22s} sil {np.mean([p for p, _ in x]):.3f} default {np.mean([q for _, q in x]):.3f} dif {ic([p - q for p, q in x], 3)}")
x = np.array([r["vida"] < 8000 for r in A]), np.array([r["vida"] < 8000 for r in B])
q = W.comparar(np.zeros(136), np.zeros(136), *x)
print("  mueren antes de 8 000: sil", x[0].sum(), "default", x[1].sum(), "McNemar", q["mcnemar_solo_a"], q["mcnemar_solo_b"], f"p {q['p_a_mejor']:.5f}")
vivos = [i for i in range(136) if not x[0][i] and not x[1][i]]
print("  vida entre las que pasan de 8 000 en las dos:", len(vivos), ic([A[i]["vida"] - B[i]["vida"] for i in vivos], 0),
      "mueren", sum(A[i]["murio"] for i in vivos), "contra", sum(B[i]["murio"] for i in vivos))
print("\nPiloto, por tramos: necesidad N S, sesgo, actos cambiados")
X = [np.load(W.SALIDA / f"sil_1000_s{s}.npz")["reg"] for s in W.SEM]
for t0, t1 in ((0, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 30000)):
    y = [z[t0:t1] for z in X if len(z) > t0]
    print(f"  {t0}-{t1}: {np.mean([z[:, 1].mean() for z in y]):.3f}  {np.mean([z[:, 2].mean() for z in y]):.3f}  {np.mean([(z[:, 3] != z[:, 4]).mean() for z in y]):.3f}")
