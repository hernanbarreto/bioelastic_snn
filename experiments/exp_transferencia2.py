"""Transferencia por distancia creciente y de quién es el mérito (README 6.39). Preinscripción en anticipo_criterios.json.

    exp_transferencia2.py correr primera|ampliacion [condición,condición]   # vidas de dos desafíos; retoma de la caché
    exp_transferencia2.py leer
    exp_transferencia2.py recien primera|ampliacion [mundo,mundo]           # la recién nacida en los juegos y en W4
    exp_transferencia2.py leer_recien
    exp_transferencia2.py sol primera|ampliacion, leer_sol                  # soltar sola (enmienda 1)
"""
from __future__ import annotations

import json
import os
import sys

import con_nucleo

con_nucleo.preparar_entorno()

import diag_transferencia as G  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

CR = json.loads((G.X.RAIZ / "experiments" / "anticipo_criterios.json").read_text())
SALIDA = G.X.RAIZ / "results" / "transferencia" / "medicion"
G.SALIDA = SALIDA / "x"             # escalera() escribe en el hermano «piloto»: acá, dentro de medicion


def correr(tanda: str, conds=None) -> None:
    a, b = CR["semillas"][tanda]
    for i in range(a, b, 20):       # de a 20 semillas por condición: un corte deja pares
        for c in conds or CR["condiciones"]:
            q = CR["condiciones"][c]
            G.escalera(c, i, i + 20, CR["piezas"][q["cerebro"]], q["simbolo"])


def vidas(c: str) -> dict:
    f = SALIDA / "piloto" / f"{c}.jsonl"
    if not f.exists():
        return {}
    R = [json.loads(x) for x in f.read_text().splitlines()]
    return {r["semilla"]: {n: G.medidas(v) for n, v in r["R"].items()} for r in R}


def ic(d, conf: float) -> list[float]:
    d = np.asarray(d, float)
    h = stats.t.ppf(0.5 + conf / 2, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5
    return [float(d.mean() - h), float(d.mean() + h)]


def contra(A: dict, a: str, B: dict, b: str, k: str) -> dict:
    """Más alto es mejor. A y B son vidas pareadas por semilla."""
    S = sorted(set(A) & set(B))
    g = -1 if k == "pasos" else 1
    x, y = (g * np.array([M[s][n][k] for s in S]) for M, n in ((A, a), (B, b)))
    d, i = x - y, ic(x - y, 0.975)
    corte = 0.1 * abs(y.mean()) if k == "pasos" else min(0.1 * abs(y.mean()), 0.5 * (1 - y.mean()))
    e = "daña" if i[1] < 0 and d.mean() <= -corte else "no daña" if i[0] > -corte else "duda"
    return {"n": len(S), "a": float(g * x.mean()), "b": float(g * y.mean()), "dif": float(d.mean()), "ic975": i, "ic9875": ic(d, 0.9875),
            "gana": bool(ic(d, 0.9875)[0] > 0), "estado": e}


def _linea(n: str, r: dict) -> str:
    f = (lambda v: f"{v:+.0f}") if abs(r["a"]) > 2 or abs(r["b"]) > 2 else (lambda v: f"{v:+.3f}")
    return f"{n:54s} {f(r['a'])[1:]:>7s} {f(r['b'])[1:]:>7s} {f(r['dif'])} [{f(r['ic975'][0])}, {f(r['ic975'][1])}] {'GANA' if r['gana'] else r['estado']}"


def leer() -> dict:
    V, out = {c: vidas(c) for c in CR["condiciones"]}, {}
    V = {c: v for c, v in V.items() if len(v) > 1}
    for c, A in V.items():
        o = out[c] = {"n": len(A), "medias": {n: {k: float(np.mean([v[n][k] for v in A.values()])) for k in ("sabe", "p20", "p100", "pasos", "domina")}
                                               for n in next(iter(A.values()))}}
        print(f"\n== {c}, n={len(A)}   (llegada, y contra qué; pasos: positivo es menos pasos)")
        for de, a in G.ESCALERA:
            if de not in ("atrapar", "pong") or "espejo" in a:
                continue
            r = {(b, k): contra(A, f"{de} -> {a}", A, f"{b} -> {a}", k) for b in ("nueva", "carro") for k in ("p20", "p100", "pasos")}
            t = any(r["nueva", k]["gana"] and r["carro", k]["gana"] for k in ("p20", "p100")) and not any(
                r[b, k]["estado"] == "daña" for b in ("nueva", "carro") for k in ("p20", "p100"))
            o[f"{de} -> {a}"] = {"transfiere": t, **{f"{k} contra {b}": x for (b, k), x in r.items()}}
            print(f"  {de} -> {a}: {'TRANSFIERE' if t else 'no transfiere'}")
            for (b, k), x in r.items():
                print("    " + _linea(f"{k} contra {b}", x))
    d = out["entre"] = {}
    ventaja = lambda M, s, de, a, k: M[s][f"{de} -> {a}"][k] - M[s][f"carro -> {a}"][k]  # noqa: E731
    for A, B in (("ant", "ant_permutado"), ("ant", "ant_azar"), ("verdad", "ant"), ("ant", "default"), ("marco_mudo", "marco_azar_mudo"), ("marco_mudo", "sol_mudo")):
        if A in V and B in V:
            S = sorted(set(V[A]) & set(V[B]))
            for de, a in (("atrapar", "pong'"), ("pong", "pong'"), ("atrapar", "atrapar'"), ("pong", "atrapar'")):
                for k in ("p20", "p100"):
                    x = [ventaja(V[A], s, de, a, k) - ventaja(V[B], s, de, a, k) for s in S]
                    d[f"ventaja de {de} sobre carro en {a}, {A} menos {B}, {k}"] = {"dif": float(np.mean(x)), "ic975": ic(x, 0.975)}
    print("\n== diferencia de las ventajas")
    for n, r in d.items():
        print(f"  {n:78s} {r['dif']:+.3f} [{r['ic975'][0]:+.3f}, {r['ic975'][1]:+.3f}]")
    m = out["entre_cerebros"] = {}
    print("\n== el mismo mundo, un cerebro contra otro")
    for A, B, L in (("sol", "default", ("atrapar -> atrapar espejo", "atrapar -> atrapar' espejo", "nueva -> atrapar espejo", "nueva -> atrapar'", "nueva -> pong'")),
                    ("ant", "default", ("atrapar -> atrapar espejo", "atrapar -> atrapar' espejo", "nueva -> atrapar'", "nueva -> pong'")),
                    ("ant", "sol", ("nueva -> atrapar'", "nueva -> pong'")), ("ant", "verdad", ("nueva -> atrapar'", "nueva -> pong'", "atrapar -> pong'", "pong -> pong'")),
                    ("marco_mudo", "sol_mudo", ("nueva -> atrapar'", "nueva -> pong'")), ("marco_mudo", "marco_azar_mudo", ("nueva -> atrapar'", "nueva -> pong'"))):
        if A in V and B in V:
            for n in L:
                for k in ("p20", "p100", "pasos"):
                    m[f"{n}, {A} contra {B}, {k}"] = r = contra(V[A], n, V[B], n, k)
                    print("  " + _linea(f"{n}, {A} contra {B}, {k}", r))
    (SALIDA / "informe.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


# ------------------------------------------------------------------ la recién nacida, sin transferencia
def _banco(cual: str = "ant"):
    os.environ["FORMA"], os.environ["PIEZA"] = "sus", "sil"
    import medir_silencio as M
    q = CR["aparte_recien_nacida"] if cual == "ant" else {"verdad_en": [], **CR["enmienda_1"]["sol_sola"]}
    M.P.C.SALIDA = M.P.SALIDA = SALIDA / "recien"
    N = M.C._necesidad()
    N.SALIDA = SALIDA / "recien" / "w4"
    M.SEM = {m: {"primera": [a, b], "ampliacion": [b, c]} for m, (a, b, c) in q["mundos"].items()}
    for c, kw in q["condiciones"].items():
        if c != "default":
            M.P.VERSIONES[c] = kw
    return M, q


def recien(tanda: str, mundos=None, cual: str = "ant") -> None:
    M, q = _banco(cual)
    for m in mundos or q["mundos"]:
        M.correr(m, tanda, [c for c in q["condiciones"] if c != "verdad" or m in q["verdad_en"]])


def leer_recien(cual: str = "ant") -> dict:
    M, q = _banco(cual)
    out = {}
    for m in q["mundos"]:
        for c in q["condiciones"]:
            if c == "default" or (c == "verdad" and m not in q["verdad_en"]):
                continue
            M.FORMA = c
            a = M.analizar(m)
            if not a:
                continue
            out[f"{m} {c}"] = a
            print(f"\n{m} {c} n={a['n']} {a['binario']}")
            for n in ("nivel_1", "nivel_2"):
                for k, x in a.get(n, {}).items():
                    t = a["techo"].get(k, x)["estado"]
                    print(f"   {k}: {x['sil']:.3f} default {x['default']:.3f} dif {x['dif']:+.3f} IC97.5 [{x['ic975'][0]:+.3f}, {x['ic975'][1]:+.3f}] "
                          f"{x['estado']}{' (techo: ' + t + ')' if k in a['techo'] else ''}{' · GANA' if x['gana_9875'] else ''}")
            for k in ("regla_8", "tempranas", "spikes"):
                if k in a:
                    print("   ", k, a[k])
    (SALIDA / "recien" / f"informe_{cual}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior("0.3.0")      # medido contra ese default (README 6.37)
    f = {"correr": correr, "leer": leer, "recien": recien, "leer_recien": leer_recien,
         "sol": lambda t, m=None: recien(t, m, "sol"), "leer_sol": lambda: leer_recien("sol")}[sys.argv[1]]
    f(*sys.argv[2:3], *[x.split(",") for x in sys.argv[3:4]])
