"""El marco propio que separa el cuerpo del mundo (README 6.39). Preinscripción en cuerpo_criterios.json.

    exp_cuerpo.py correr primera|ampliacion [condición,condición] | leer
"""
from __future__ import annotations

import json
import sys

import exp_transferencia2 as T
import numpy as np

CR = json.loads((T.G.X.RAIZ / "experiments" / "cuerpo_criterios.json").read_text())
T.SALIDA = T.G.X.RAIZ / "results" / "transferencia" / "cuerpo"
T.G.SALIDA = T.SALIDA / "x"
LLEGADAS = [x for x in T.G.ESCALERA if x[1] in CR["llegadas"]]


def correr(tanda: str, conds=None) -> None:
    a, b = CR["semillas"][tanda]
    for i in range(a, b, 20):
        for c in conds or CR["condiciones"]:
            T.G.escalera(c, i, i + 20, CR["condiciones"][c], "mudo", LLEGADAS, {"con_cuerpo": True})


def leer() -> None:
    V, out = {c: T.vidas(c) for c in CR["condiciones"]}, {}
    V = {c: v for c, v in V.items() if len(v) > 1}
    for c, A in V.items():
        out[c] = {"n": len(A)}
        print(f"\n== {c}, n={len(A)}")
        for de, a in LLEGADAS:
            if de not in ("atrapar", "pong") or "espejo" in a:
                continue
            r = {(b, k): T.contra(A, f"{de} -> {a}", A, f"{b} -> {a}", k) for b in ("nueva", "carro") for k in ("p20", "p100", "pasos")}
            t = any(r["nueva", k]["gana"] and r["carro", k]["gana"] for k in ("p20", "p100")) and not any(
                r[b, k]["estado"] == "daña" for b in ("nueva", "carro") for k in ("p20", "p100"))
            out[c][f"{de} -> {a}"] = {"transfiere": t, **{f"{k} contra {b}": x for (b, k), x in r.items()}}
            print(f"  {de} -> {a}: {'TRANSFIERE' if t else 'no transfiere'}")
            for (b, k), x in r.items():
                print("    " + T._linea(f"{k} contra {b}", x))
    g = lambda M, s, de, a, k: M[s][f"{de} -> {a}"][k] - M[s][f"carro -> {a}"][k]  # noqa: E731
    print("\n== diferencia de las ventajas sobre CartPole")
    for B in ("sorteado", "todas", "nada"):
        if "cuerpo" in V and B in V:
            S = sorted(set(V["cuerpo"]) & set(V[B]))
            for de, a in (("atrapar", "pong'"), ("pong", "atrapar'"), ("pong", "pong'"), ("atrapar", "atrapar'")):
                for k in ("p20", "p100"):
                    x = [g(V["cuerpo"], s, de, a, k) - g(V[B], s, de, a, k) for s in S]
                    i = T.ic(x, 0.975)
                    out.setdefault("ventajas", {})[f"{de} -> {a}, cuerpo menos {B}, {k}"] = {"dif": float(np.mean(x)), "ic975": i}
                    print(f"  {de} -> {a}, cuerpo menos {B}, {k}: {np.mean(x):+.3f} [{i[0]:+.3f}, {i[1]:+.3f}]")
    print("\n== el mismo mundo, una red contra otra")
    for A, B in (("cuerpo", "nada"), ("cuerpo", "todas"), ("cuerpo", "sorteado"), ("cuerpo", "cuerpo_sin_soltar")):
        if A in V and B in V:
            for de, a in LLEGADAS:
                if B in ("nada", "sorteado", "todas") and de != "nueva":
                    continue
                for k in ("p100", "pasos"):
                    r = T.contra(V[A], f"{de} -> {a}", V[B], f"{de} -> {a}", k)
                    out.setdefault("redes", {})[f"{de} -> {a}, {A} contra {B}, {k}"] = r
                    print("  " + T._linea(f"{de} -> {a}, {A} contra {B}, {k}", r))
    (T.SALIDA / "informe.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior("0.3.0")      # medido contra ese default (README 6.39)
    {"correr": correr, "leer": leer}[sys.argv[1]](*sys.argv[2:3], *[x.split(",") for x in sys.argv[3:4]])
