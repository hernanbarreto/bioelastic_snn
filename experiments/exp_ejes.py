"""El marco propio con ejes: una dimensión en los dos sentidos y dos dimensiones con cinco actos (README 6.39). Preinscripción en ejes_criterios.json.

    exp_ejes.py una|dos primera|ampliacion [condición,condición] | leer        # condición: base_nombre, como 040_ejes
"""
from __future__ import annotations

import json
import sys

import exp_transferencia2 as T
import numpy as np

from bioelastic.mundo import buscar as B
from bioelastic.mundo import pong as PG
from bioelastic.mundo.juegos import AgenteCerebro

CR = json.loads((T.G.X.RAIZ / "experiments" / "ejes_criterios.json").read_text())
T.SALIDA = T.G.X.RAIZ / "results" / "transferencia" / "ejes"
T.G.SALIDA = T.SALIDA / "x"
UNA, DOS = CR["una_dimension"], CR["dos_dimensiones"]
LLEGADAS = [x for x in T.G.ESCALERA if x[1] in UNA["llegadas"]]


def condiciones(q: dict) -> dict:
    return {f"{b}_{c}": {**kb, **CR["comun"], **kw} for b, kb in CR["bases"].items() for c, kw in q["condiciones"].items()}


def una(tanda: str, conds=None) -> None:
    a, b = UNA["semillas"][tanda]
    for i in range(a, b, 20):
        for c, kw in condiciones(UNA).items():
            if not conds or c in conds:
                T.G.escalera(c, i, i + 20, kw, "mudo", LLEGADAS, {"con_cuerpo": True})


def fase(ag, E: float, semilla: int, desde: int, pasos: int):
    m = B.MundoBuscar(semilla, (0, 1), desde, E0=E)
    o = m.observar()
    while m.t < pasos:
        o = m.paso(ag.paso(o), ag.spikes, ag.sinapsis)
    return [v for _, v in m.intentos], m.E


def dos(tanda: str, conds=None) -> None:
    f = T.SALIDA / "dos.jsonl"
    f.parent.mkdir(parents=True, exist_ok=True)
    ya = {(r["c"], r["semilla"]) for r in map(json.loads, f.read_text().splitlines())} if f.exists() else set()
    antes, despues = DOS["pasos"]
    for s in range(*DOS["semillas"][tanda]):
        for c, kw in condiciones(DOS).items():
            if (conds and c not in conds) or (c, s) in ya:
                continue
            PG.VERSIONES[c] = {"sueno": None, **kw}
            sabe, nueva = AgenteCerebro(B.Interfaz, s, c), AgenteCerebro(B.Interfaz, s, c)
            I, E = fase(sabe, 0.5, s + 100000, 0, antes)
            J, N = fase(sabe, E, s + 200000, 44, despues)[0], fase(nueva, 0.5, s + 200000, 44, despues)[0]
            with f.open("a") as h:
                h.write(json.dumps({"c": c, "semilla": s, "pasado": I, "llega": J, "nueva": N}) + "\n")


def _medida(x: list, y: list, conf: float = 0.975) -> dict:
    i = T.ic(np.subtract(x, y), conf)
    return {"n": len(x), "a": float(np.mean(x)), "b": float(np.mean(y)), "dif": float(np.mean(np.subtract(x, y))), "ic975": i, "gana": i[0] > 0}


def leer() -> None:
    out = {}
    for b in CR["bases"]:
        V = {c: T.vidas(f"{b}_{c}") for c in UNA["condiciones"]}
        if any(len(v) < 2 for v in V.values()):
            continue
        o, A = out.setdefault(b, {}), V["ejes"]
        print(f"\n==== una dimensión, base {b}, n={ {c: len(v) for c, v in V.items()} }")
        for de in ("atrapar", "pong"):
            for a in UNA["llegadas"]:
                r = {(q, k): T.contra(A, f"{de} -> {a}", A, f"{q} -> {a}", k) for q in ("nueva", "carro") for k in ("p20", "p100", "pasos")}
                t = any(r["nueva", k]["gana"] and r["carro", k]["gana"] for k in ("p20", "p100")) and not any(
                    r[q, k]["estado"] == "daña" for q in ("nueva", "carro") for k in ("p20", "p100"))
                S = sorted(set(A) & set(V["sorteado"]))
                g = lambda M, s: M[s][f"{de} -> {a}"]["p100"] - M[s][f"carro -> {a}"]["p100"]  # noqa: B023, E731
                v = _medida([g(A, s) for s in S], [g(V["sorteado"], s) for s in S])
                o[f"{de} -> {a}"] = {"transfiere": t, "ventaja sobre CartPole contra sorteado, p100": v, **{f"{k} contra {q}": x for (q, k), x in r.items()}}
                print(f"  {de} -> {a}: {'TRANSFIERE' if t else 'no transfiere'}; ventaja contra sorteado {v['dif']:+.3f} [{v['ic975'][0]:+.3f}, {v['ic975'][1]:+.3f}]")
                for (q, k), x in r.items():
                    print("    " + T._linea(f"{k} contra {q}", x))
        for otra, N in (("nada", [f"nueva -> {a}" for a in UNA["llegadas"]] + ["pasado carro"]),
                        ("ajeno", [f"{de} -> {a}" for de in ("nueva", "atrapar", "pong") for a in UNA["llegadas"]])):
            for n in N:
                for k in ("pasos",) if n == "pasado carro" else ("p100", "pasos"):
                    o[f"{n}, ejes contra {otra}, {k}"] = r = T.contra(A, n, V[otra], n, k)
                    print("  " + T._linea(f"{n}, ejes contra {otra}, {k}", r))
    f = T.SALIDA / "dos.jsonl"
    R = [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []
    for b in CR["bases"]:
        D = {c: {r["semilla"]: r for r in R if r["c"] == f"{b}_{c}"} for c in DOS["condiciones"]}
        S = sorted(set.intersection(*map(set, D.values())))
        if len(S) < 2:
            continue
        p = lambda c, k, x: [float(np.mean(D[c][s][k][x])) for s in S]  # noqa: B023, E731
        ini, fin = slice(0, 200), slice(-400, None)
        v = {c: np.subtract(p(c, "llega", ini), p(c, "nueva", ini)) for c in D}
        o = out.setdefault(f"{b} dos dimensiones", {})
        print(f"\n==== dos dimensiones, base {b}, n={len(S)}")
        for n, x, y in [(f"{c}: la que ya jugó contra la recién nacida, 200 intentos", p(c, "llega", ini), p(c, "nueva", ini)) for c in D] + [
                (f"ventaja de ejes contra la de {c}", v["ejes"], v[c]) for c in ("sorteado", "nada")] + [
                (f"final de los {DOS['pasos'][0]} pasos, ejes contra {c}", p("ejes", "pasado", fin), p(c, "pasado", fin)) for c in ("nada", "sorteado")] + [
                ("recién nacida, últimos 200 intentos, ejes contra nada", p("ejes", "nueva", slice(-200, None)), p("nada", "nueva", slice(-200, None)))]:
            o[n] = r = _medida(x, y)
            if "contra la" not in n and "ventaja" not in n:
                corte = min(0.1 * r["b"], 0.5 * (1 - r["b"]))
                r["estado"] = "daña" if r["ic975"][1] < 0 and r["dif"] <= -corte else "no daña" if r["ic975"][0] > -corte else "duda"
            print(f"  {n:62s} {r['a']:.3f} {r['b']:.3f} {r['dif']:+.3f} [{r['ic975'][0]:+.3f}, {r['ic975'][1]:+.3f}] {'GANA' if r['gana'] else r.get('estado', 'no')}")
    (T.SALIDA / "informe.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior("0.3.0")      # medido contra ese default (README 6.39)
    {"una": una, "dos": dos, "leer": leer}[sys.argv[1]](*sys.argv[2:3], *[x.split(",") for x in sys.argv[3:4]])
