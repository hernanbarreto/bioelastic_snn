"""Breakout y buscar, tercera parte: con la jugada a la vista el premio tampoco la encuentra. ¿Qué parte de cómo aprende del premio lo frena?
Diseño: semillas 151400 a 151499, la red de la 0.6.0 y un cambio por vez. Se mide la vida al final y la copia congelada eligiendo lo mejor, que separa
lo que sabe del azar con que elige.

    python experiments/diag_credito.py correr mundo,... condición,... desde hasta | leer        mundos: breakout, ideal (ve dónde cae la pelota), buscar
"""
from __future__ import annotations

import collections
import json
import sys
import time

import diag_breakout_por_que as P          # fija el entorno antes de importar NumPy  # noqa: I001
import numpy as np

SAL = P.RAIZ / "results" / "diag" / "credito"
CONDICIONES = {
    "base": {}, "traza 0.95": {"genes": {"lam": 0.95}}, "traza 0.98": {"genes": {"lam": 0.98}}, "traza 0.5": {"genes": {"lam": 0.5}},
    "azar mitad": {"genes": {"temperatura": 0.25}}, "azar quinto": {"genes": {"temperatura": 0.1}},
    "tasa x3": {"genes": {"eta_actor": 0.06, "eta_critico": 0.06}}, "tasa /3": {"genes": {"eta_actor": 0.0067, "eta_critico": 0.0067}},
    "sin soltar": {"soltar": 0.0}, "sin marco": {"marco": 0.0}, "sin repaso inverso": {"rastro": 0.0}, "horizonte fijo": {"horizonte": 0.0},
}


def vida(mundo: str, k: dict, s: int) -> dict:
    T, X = (50_000, 9_000) if mundo == "buscar" else (300_000, 30_000)
    cfg = P.BK.ConfigBreakout(ve_caida=True) if mundo == "ideal" else None
    r = P.nucleo.vida("buscar" if mundo == "buscar" else "breakout", s, T, cerebro=k, cfg=cfg, examen=X)
    if mundo == "buscar":
        ok = lambda E: float(np.mean([e[2] > 0 for e in E]))  # noqa: E731
        return {"vida": ok([e for e in r["episodios"] if e[1] > 0.8 * T]), "mejor": ok(r["examen"]["mejor"]["episodios"]), "azar": ok(r["examen"]["azar"]["episodios"])}
    # el episodio cortado al final del examen no se cuenta: con muchos ladrillos baja un poco el valor
    m = lambda E: float(np.mean([e[2] for e in E])) if E else float("nan")  # noqa: E731
    return {"vida": m([e for e in r["episodios"] if e[1] > 0.8 * T]), **{q: m(r["examen"][q]["episodios"]) for q in ("mejor", "azar")}}


def leer() -> None:
    V = collections.defaultdict(dict)
    for f in SAL.glob("*/*/s*.json"):
        V[f.parts[-3], f.parts[-2]][int(f.stem[1:])] = json.loads(f.read_text())
    for m in ("breakout", "ideal", "buscar"):
        base = V.get((m, "base"), {})
        for c in CONDICIONES:
            R = V.get((m, c.replace(" ", "_").replace("/", "-")))
            if R:
                S = sorted(set(R) & set(base))
                d = [R[s]["mejor"] - base[s]["mejor"] for s in S]
                print(f"  {m:9s} {c:20s} n{len(R):3d}  vida {np.mean([r['vida'] for r in R.values()]):.3g}  congelada con azar {np.nanmean([r['azar'] for r in R.values()]):.3g}  lo mejor {np.nanmean([r['mejor'] for r in R.values()]):.3g} (mediana {np.nanmedian([r['mejor'] for r in R.values()]):.3g})"
                      + (f"  contra base {np.nanmean(d):+.3g} ± {1.96 * np.nanstd(d, ddof=1) / len(d) ** 0.5:.2g}" if c != "base" and len(S) > 1 else ""))


if __name__ == "__main__":
    if sys.argv[1] == "leer":
        leer()
    else:
        a, b = map(int, sys.argv[4:6])
        for c in (list(CONDICIONES) if sys.argv[3] == "todas" else sys.argv[3].split(",")):
            for m in sys.argv[2].split(","):
                for s in range(a, b):
                    f = SAL / m / c.replace(" ", "_").replace("/", "-") / f"s{s}.json"
                    if f.exists():
                        continue
                    t0 = time.time()
                    r = vida(m, CONDICIONES[c], s)
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.write_text(json.dumps(r))
                    print(m, c, s, {k: round(v, 3) for k, v in r.items()}, f"{time.time() - t0:.0f} s", flush=True)
