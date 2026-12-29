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
    # buscar_marco_criterios.json: por qué estorba el marco en buscar
    "solo eje 1": {"marco_ejes": ((1, 2),)}, "solo eje 2": {"marco_ejes": ((3, 4),)}, "marco 3": {"marco": 3.0}, "marco 1": {"marco": 1.0}, "marco sorteado": {"marco_azar": True},
    "marco comun": {"marco_rama": False}, "sin ramas": {"ramas": 0, "suficiencia": None, "soltar": 0.01, "soltar_por": "siempre", "marco": 6.0, "marco_ejes": ((1, 2), (3, 4))},
}


def vida(mundo: str, k: dict, s: int) -> dict:
    T, X = (50_000, 9_000) if mundo == "buscar" else (300_000, 30_000)
    cfg = P.BK.ConfigBreakout(ve_caida=True) if mundo == "ideal" else None
    r = P.nucleo.vida("buscar" if mundo == "buscar" else "breakout", s, T, cerebro=k, cfg=cfg, examen=X)
    if mundo == "buscar":
        ok = lambda E: float(np.mean([e[2] > 0 for e in E]))  # noqa: E731
        return {"vida": ok([e for e in r["episodios"] if e[1] > 0.8 * T]), "mejor": ok(r["examen"]["mejor"]["episodios"]), "azar": ok(r["examen"]["azar"]["episodios"]), "desvio": r["desvio"], "ramas": r.get("ramas_guardadas")}
    # el episodio cortado al final del examen no se cuenta: con muchos ladrillos baja un poco el valor
    m = lambda E: float(np.mean([e[2] for e in E])) if E else float("nan")  # noqa: E731
    return {"vida": m([e for e in r["episodios"] if e[1] > 0.8 * T]), **{q: m(r["examen"][q]["episodios"]) for q in ("mejor", "azar")}, "desvio": r["desvio"]}


def ic(d) -> str:
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return "?"
    b = d[np.random.default_rng(0).integers(len(d), size=(10_000, len(d)))].mean(1)
    return f"{d.mean():+.3g} [{np.percentile(b, 2.5):+.3g}, {np.percentile(b, 97.5):+.3g}]"


def leer(a: int = 0, b: int = 10 ** 9) -> None:
    """Las tres medidas y cuánto se desvía de lo que prefiere al final de la vida; las diferencias con la base, pareadas."""
    V = collections.defaultdict(dict)
    for f in SAL.glob("*/*/s*.json"):
        if a <= int(f.stem[1:]) < b:
            V[f.parts[-3], f.parts[-2]][int(f.stem[1:])] = json.loads(f.read_text())
    for m in ("breakout", "ideal", "enseñadas", "buscar"):
        base = V.get((m, "base"), {})
        for c in CONDICIONES:
            R = V.get((m, c.replace(" ", "_").replace("/", "-")))
            if R:
                S, q = sorted(set(R) & set(base)), lambda k: [r[k] for r in R.values() if k in r]  # noqa: B023
                print(f"  {m:9s} {c:18s} n{len(R):3d} | viviendo {np.nanmean(q('vida')):.3f} | congelada con azar {np.nanmean(q('azar')):.3f} | lo mejor {np.nanmean(q('mejor')):.3f}, mediana {np.nanmedian(q('mejor')):.3f}"
                      + (f", sin un fallo {sum(x == 1 for x in q('mejor'))}" if m == "buscar" else "") + (f" | se desvía {np.mean(q('desvio')):.3f}" if q("desvio") else "")
                      + (f" || viviendo {ic([R[s]['vida'] - base[s]['vida'] for s in S])}, lo mejor {ic([R[s]['mejor'] - base[s]['mejor'] for s in S])}" if c != "base" and S else ""))


if __name__ == "__main__":
    if sys.argv[1] == "leer":
        leer(*map(int, sys.argv[2:4]))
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
                    print(m, c, s, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}, f"{time.time() - t0:.0f} s", flush=True)
