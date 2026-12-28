"""El dos por dos de la vuelta y la exploración, y el crítico que lee solo la entrada, en la vida de desafíos (README 6.36 y 6.37), en Rust.
Criterios: experiments/capas_juegos_sus_criterios.json, «desafios».

  PRUEBA=sus python experiments/desafios_capas.py medir | veredicto
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["PRUEBA"] = "sus"
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_desafios as X  # noqa: E402
import juegos_capas as J  # noqa: E402
from exp_capas import RAIZ, ic, importa  # noqa: E402

C = J.CRIT["desafios"]
SAL = RAIZ / "results" / "capas" / "desafios_sus"


def una(guion, r, crit):
    F = r["fases"]
    base = F[:len(crit["guiones"][guion]["fases"])]
    # lo que sabe de cada desafío al final de las fases: la última copia congelada que lo jugó
    sabe = {}
    for f in base:
        sabe.update({k: v["acierto"] for k, v in f["sabe"].items()})
    m = {"rapidez": -float(sum(X.hasta_dominar(f, crit) for f in base)), "sabe": float(np.mean(list(sabe.values()))), "domina": float(np.mean([f["domina"] for f in base]))}
    if len(F) > len(base):
        m["visitas"] = float(np.mean([f["acierto"] for f in F[len(base):]]))
    return m


def main(q):
    T = json.loads((RAIZ / "results" / "mundo" / "necesidad_cap" / "tasas.json").read_text())
    crit, V = X.criterios(), {}
    a, z = C["semillas"]
    for g in C["guiones"]:
        D = {}
        for s in range(a, z + 1, 20):
            for b in C["brazos"]:
                f = SAL / f"{g}_{b}_{s}_{s + 19}.json"
                if q == "medir" and not f.exists():
                    X.CONDICIONES["_capas"] = J.cerebro(b, T)
                    R = [{"semilla": i, **una(g, X.vivir_nucleo(g, "_capas", i), crit)} for i in range(s, s + 20)]
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.with_suffix(".tmp").write_text(json.dumps(R))
                    f.with_suffix(".tmp").replace(f)
                    print("  ", g, b, s, {k: round(float(np.mean([x[k] for x in R])), 3) for k in R[0] if k != "semilla"}, flush=True)
                if f.exists():
                    D.setdefault(b, {}).update({r["semilla"]: r for r in json.loads(f.read_text())})
        if q != "veredicto" or len(D) < len(C["brazos"]):
            continue
        for b in D:
            print(f"{g:10s} {b:15s} n {len(D[b])}", {k: round(float(np.mean([r[k] for r in D[b].values()])), 3) for k in next(iter(D[b].values())) if k != "semilla"})
        for k in ("rapidez", "sabe") + (("visitas",) if "visitas" in next(iter(D["default"].values())) else ()):
            for x, y in C["pares"]:
                s = sorted(set(D[x]) & set(D[y]))
                u, v = (np.array([D[w][i][k] for i in s]) for w in (x, y))
                d, lo, hi = ic(u - v, J.CRIT["confianza"])
                grave = -d >= 0.1 * abs(v.mean()) if k == "rapidez" else importa(u.mean(), v.mean())
                r = "gana" if lo > 0 else "sin diferencia demostrada" if hi >= 0 else "daña" if grave else "pierde menos del margen"
                V[f"{g}: {x} - {y}, {k}"] = dict(n=len(s), dif=d, ic=[lo, hi], resultado=r)
                print(f"  {x} - {y}, {k}: {d:+.4g} [{lo:+.4g}, {hi:+.4g}]: {r}")
    if q == "veredicto":
        SAL.mkdir(parents=True, exist_ok=True)
        (SAL / "veredicto.json").write_text(json.dumps(V, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior("0.3.0")      # medido contra ese default (README 6.37)
    main(sys.argv[1])
