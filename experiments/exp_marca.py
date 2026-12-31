"""Competir contra la propia mejor marca (marca_criterios.json). Prototipo solo en Rust, con la variable MARCA.

    BIOELASTIC_NUCLEO=1 python experiments/exp_marca.py correr|leer mundo [ampliacion]
"""
from __future__ import annotations

import json
import os
import sys

import exp_rival as R  # noqa: I001  primero: prepara el núcleo
import exp_conjunta as C
import numpy as np
from scipy.stats import binomtest

X, EN = R.X, R.EN
CR = json.loads((X.RAIZ / "experiments" / "marca_criterios.json").read_text())
SAL = X.RAIZ / "results" / "marca"
MARCA = {"base": None, "marca": "0.25,3,-1", "control": "9,3,-1", "imposible": "0,3,-1"}
MENOS = {"vida_pasos", "vida_energia", "tarda", "domina", "gasto"}
MIRA = {"acrobot": ("vida_pasos", "vida_energia", "tarda", "llega", "llega_peor"), "montana": ("vida_pasos", "vida_energia", "tarda", "llega", "llega_peor"),
        "pong": ("domina", "acierto_final", "nivel", "sabe_azar", "gasto"), "carro": ("domina", "acierto_final", "retorno", "sabe_azar", "gasto")}


def entera(juego: str, r: dict) -> dict:
    ep, m = np.array(r["ep"]), R.MITAD[juego]
    llega = ep[:, 2] == 1
    guarda = next((h[0] for h in r["ramas"] or [] if h[1].startswith("guarda")), None)
    q = llega[ep[:, 0] >= guarda] if guarda is not None else llega[len(llega) // 4:]
    fin = llega & (ep[:, 0] >= 1.5 * m)
    return {"vida_pasos": float(ep[:, 1].sum() / max(llega.sum(), 1)), "vida_energia": float(r["gastado"][-1] / max(llega.sum(), 1)), "tarda": float(np.median(ep[fin, 1])) if fin.any() else 500.0,
            "llega": float(q.mean()), "llega_peor": float(min(q[i:i + 50].mean() for i in range(0, max(len(q) - 49, 1), 10))), "busca": sum(h[1] == "practica" for h in r["ramas"] or []),
            "guarda": guarda}


def correr(j: str, S) -> None:
    for s in S:
        for b in CR["mundos"][j]["brazos"]:
            f = SAL / j / b / f"s{s}.json"
            if f.exists():
                continue
            os.environ.pop("MARCA", None)
            if MARCA[b]:
                os.environ["MARCA"] = MARCA[b]
            r = entera(j, R.vida(j, "hr", s, [(0, 0)])) if j in R.MITAD else C.vida_juego(j, X.con_cuerpo(dict(X.CONDICIONES["hr"]), j), s)
            EN._guardar(f, {k: v for k, v in r.items() if v is None or isinstance(v, (int, float))})
        print(j, s, flush=True)


def leer(j: str, S) -> None:
    D = {b: {s: json.loads((SAL / j / b / f"s{s}.json").read_text()) for s in S} for b in CR["mundos"][j]["brazos"]}
    print("##", j, len(S), "vidas")
    for a, b in [(a, "base") for a in D if a != "base"] + [("marca", "control")]:
        for k in MIRA[j]:
            x, y = ([D[c][s][k] for s in S] for c in (a, b))
            r = X.comparar(x, y, -1 if k in MENOS else 1, techo=k in ("llega", "llega_peor", "acierto_final", "sabe_azar"))
            print(f"  {k}: {a} contra {b}  {r['pieza']:.4g} contra {r['default']:.4g}  mejora {r['mejora']:+.4g} [{r['ic'][0]:+.4g}, {r['ic'][1]:+.4g}] {r['estado']}")
        if j == "acrobot":
            t = {c: np.array([D[c][s]["tarda"] > 130 for s in S]) for c in (a, b)}
            sale, entra = int((t[b] & ~t[a]).sum()), int((t[a] & ~t[b]).sum())
            print(f"  terminan trabadas: {a} {t[a].sum()}, {b} {t[b].sum()}; salen {sale}, se traban {entra}, p {binomtest(sale, sale + entra).pvalue if sale + entra else 1:.4f}")
    if "guarda" in D["base"][S[0]]:
        print("  nunca guardan:", {b: sum(v["guarda"] is None for v in D[b].values()) for b in D}, "búsquedas por vida:", {b: round(float(np.mean([v["busca"] for v in D[b].values()])), 1) for b in D})


if __name__ == "__main__":
    q = CR["mundos"][sys.argv[2]]
    S = [s for t in ("primera", *sys.argv[3:4]) for s in range(*q[t])]
    {"correr": correr, "leer": leer}[sys.argv[1]](sys.argv[2], S)
