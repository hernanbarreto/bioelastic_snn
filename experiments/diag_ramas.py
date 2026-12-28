"""¿De dónde sale el costo de cambiar en «recordar antes de aprender»? Con las vidas de la secuencia ya medidas.

    python experiments/diag_ramas.py reparto            # los fallos de las visitas, según qué hacía la red. No corre nada
    python experiments/diag_ramas.py solas SEMILLA ...  # repite una vida, verifica que es la misma y examina cada rama sola

Resultados: results/desafios/diag_ramas/
"""
from __future__ import annotations

import collections
import copy
import json
import sys

import exp_desafios as X
import numpy as np

SALIDA = X.SALIDA / "diag_ramas"
DESAFIOS = ("carro", "bajo", "alto")


def tramos(r: dict):
    """Lo que hacía la red en cada momento, y de qué desafío es cada rama guardada."""
    en = lambda t: next((f["nombre"] for f in r["fases"] if f["t0"] <= t < f["t1"]), r["fases"][-1]["nombre"])  # noqa: E731
    origen, rama, estado, t0, seg = [], None, "aprende", 4001, []
    for t, que, n in r["ramas"]:
        T = t + 4000                              # las ramas cuentan desde el fin del período crítico
        seg.append((t0, T, estado, rama))
        if que.startswith("guarda"):
            x = en(max(T - 700, 0) if "medias" in que else T)
            if n > len(origen):
                origen.append(x)
                rama = len(origen) - 1
            else:
                rama = rama if isinstance(rama, int) else 0
                origen[rama] = x
            estado = "reposo"
        elif que == "prueba":
            rama, estado = n, "prueba"
        elif que == "alcanza":
            estado = "sostiene"
        elif que == "aprende":
            rama, estado = n, "aprende"
        t0 = T
    return [*seg, (t0, r["pasos"], estado, rama)], origen


def reparto(cond: str = "suf_ram") -> dict:
    A, B = X.cargar("secuencia", cond), X.cargar("secuencia", "default")
    out = {}
    for x in DESAFIOS:
        c, n = collections.Counter(), 0
        for r in A.values():
            seg, origen = tramos(r)
            for f in (f for f in r["fases"][5:] if f["nombre"] == x):
                n += 1
                S = [g for g in seg if g[1] > f["t0"] and g[0] < f["t1"]]
                F = [f["t0"] + u for u in f["t_fallos"]]
                for i, (a, b, estado, rama) in enumerate(S):
                    if a <= f["t0"]:
                        k = "seguía aprendiendo lo de antes, sin notar el cambio" if estado == "aprende" else "en reposo, hasta notarlo"
                    elif estado == "aprende":
                        k = "sale a aprender"
                    else:
                        cae = i < len(S) - 1 and S[i + 1][2] != "sostiene" and estado == "prueba"
                        k = ("prueba y descarta " if cae else "se queda con ") + ("la suya" if origen[rama] == x else "otra")
                    c[k] += sum(a <= z < b or (z == b and i == len(S) - 1) for z in F)
        d = [f["intentos"].count("0") for r in B.values() for f in r["fases"][5:] if f["nombre"] == x]
        out[x] = {"fallos_por_visita_default": float(np.mean(d)), "por_visita": {k: v / n for k, v in c.most_common()}}
    return out


def solas(s: int) -> dict:
    """Los exámenes tras el Pong alto y al final: lo que hace la red al recordar, contra cada rama sola."""
    C, caja, examinar = X.criterios(), [], X.examinar

    def anota(ag, d, *a, **k):
        caja.append(copy.deepcopy(ag))
        return examinar(ag, d, *a, **k)
    X.examinar = anota
    try:
        v = X.vivir("secuencia", "suf_ram", s, C)
    finally:
        X.examinar = examinar
    g = X.cargar("secuencia", "suf_ram", [[s, s + 1]])[s]
    igual = [f["intentos"] for f in v["fases"]] == [f["intentos"] for f in g["fases"]] and v["sabe_final"] == g["sabe_final"]
    out = {"s": s, "igual": igual, "momentos": {}}
    for nombre, ag in (("tras alto", caja[3]), ("final", caja[-3])):
        q = copy.deepcopy(ag)
        if not q.red.sabe:
            q.red.ram.guardar(False)
        o = out["momentos"][nombre] = {"ramas": [bool(r.alcanza) for r in q.red.ram.R]}
        for x in DESAFIOS:
            o[x] = {"examen": [examinar(ag, C["desafios"][x], s, 4000)["acierto"]], "solas": []}
            for r in q.red.ram.R:
                z = copy.deepcopy(q)
                for w, a in zip(z.red.ram.vivos, r.pesos):
                    w[...] = a
                z.red.ram = z.red.suf = None
                o[x]["solas"].append(examinar(z, C["desafios"][x], s, 4000)["acierto"])
    return out


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior("0.3.0")      # medido contra ese default (README 6.37)
    SALIDA.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "solas":
        for s in map(int, sys.argv[2:]):
            (SALIDA / f"s{s}.json").write_text(json.dumps(solas(s)))
    out = reparto()
    R = [json.loads(f.read_text()) for f in sorted(SALIDA.glob("s*.json"))]
    out["solas"] = {m: {x: {"examen": float(np.mean([r["momentos"][m][x]["examen"][0] for r in R])),
                            "la_mejor_rama_sola": float(np.mean([max(r["momentos"][m][x]["solas"]) for r in R]))} for x in DESAFIOS}
                    for m in ("tras alto", "final")} if R else {}
    out["vidas_solas"], out["todas_iguales"] = len(R), all(r["igual"] for r in R)
    (SALIDA / "resumen.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(X._redondo(out), indent=1, ensure_ascii=False))
