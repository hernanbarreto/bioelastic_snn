"""¿Más unidades o más capas pagan? Solo en los juegos donde las ocultas trabajan (Breakout está en diag_breakout07.py): CartPole, MountainCar y Acrobot.
Al precio de la red chica: cada disparo y cada sinapsis cuestan lo que hace que la red entera gaste parecido. Con el premio hasta las ocultas y sin él.
Diseño: semillas 431000 a 431999. Mide el resultado medio de los episodios del primer quinto de la vida (qué rápido aprende), del último y de la copia congelada.

    python experiments/diag_tamano07.py correr desde hasta | leer
"""
from __future__ import annotations

import json
import sys

import diag_breakout07 as D
import numpy as np

SAL, T = D.P.RAIZ / "results" / "diag" / "tamano07", 60_000
N = ((32, 32), (64, 64), (128, 128), (64, 64, 64))
C = {f"{b} {'-'.join(map(str, n))}": {**k, "ocultas": n} for b, k in (("base", {}), ("premio", D.PR)) for n in N}
J = ("carro", "montana", "acrobot")


def una(m: str, c: str, s: int) -> dict:
    k, cfg = dict(C[c]), D.nucleo._mundo(m)[0]()
    f = 64 / sum(k["ocultas"])
    cfg = type(cfg)(por_spike=cfg.por_spike * f, por_sinapsis=cfg.por_sinapsis * f * f)
    k["precios"] = (cfg.basal, cfg.por_spike, cfg.por_sinapsis)
    r = D.nucleo.vida(m, s, T, cerebro=k, cfg=cfg, examen=10_000)
    v = lambda E: float(np.mean([e[2] for e in E])) if E else float("nan")  # noqa: E731
    return {"primero": v([e for e in r["episodios"] if e[1] <= T / 5]), "ultimo": v([e for e in r["episodios"] if e[1] > 0.8 * T]), **{q: v(r["examen"][q]["episodios"]) for q in ("mejor", "azar")},
            "desvio": r["desvio"], "gasto": r["gasto"]}


if __name__ == "__main__":
    if sys.argv[1] == "correr":
        for s in range(*map(int, sys.argv[2:4])):
            for m in J:
                for c in C:
                    f = SAL / m / c.replace(" ", "_") / f"s{s}.json"
                    if not f.exists():
                        f.parent.mkdir(parents=True, exist_ok=True)
                        f.write_text(json.dumps(una(m, c, s)))
    else:
        for m in J:
            for c in C:
                R = [json.loads(f.read_text()) for f in sorted((SAL / m / c.replace(" ", "_")).glob("s*.json"))]
                if R:
                    print(f"{m:8s} {c:18s} n{len(R):3d} " + " | ".join(f"{q} {np.nanmean([r[q] for r in R]):7.2f} ± {np.nanstd([r[q] for r in R], ddof=1) / len(R) ** .5 if len(R) > 1 else 0:5.2f}" for q in ("primero", "ultimo", "mejor", "azar", "gasto")) + f" | se desvía {np.mean([r['desvio'] for r in R]):.3f}")
