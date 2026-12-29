"""La lectura de premio_ocultas_criterios.json, escrita antes de leer: una vez, con todos los mundos completos.

    python experiments/leer_premio_ocultas.py            # dice qué falta y no lee nada hasta que esté todo
"""
from __future__ import annotations

import json

import diag_credito as D          # fija el entorno antes de importar NumPy  # noqa: I001
import numpy as np

C = json.loads((D.P.RAIZ / "experiments" / "premio_ocultas_criterios.json").read_text())
S = {m: list(range(*r)) for m, r in C["semillas"].items()}
S["w4"] = [*range(153_000, 154_000), *range(340_000, 342_000)]          # enmiendas 1 y 3
A, B = "base", "premio_0.03_0"
# qué decide en cada mundo: (medida, margen del límite inferior, o None si solo no tiene que ser peor)
JUZGA = {"w4": [("vida", -300.0), ("mejor", -0.005), ("azar", None)], "breakout": [("vida", 0.0), ("mejor", 0.0)], "buscar": [("vida", None), ("mejor", None)],
         "secuencia": [("vida", -0.03), ("vuelve", -0.03), ("mejor", None)], "calle": [("vida", None), ("vuelve", -0.03), ("mejor", None)], "pong_sube": [("vida", None)],
         **{f: [("vida", None), ("mejor", None)] for f in ("familia_muda", "familia", "familia_espejo")},
         **{f: [("vida", None), ("mejor", None)] for f in ("acrobot", "montana", "carro", "atrapar")}}
SOLO_INFORMA = {"montana": ["primera"], "pong_sube": ["acierto_16"], "breakout": ["azar", "desvio"], "buscar": ["azar", "desvio"], "carro": ["azar", "desvio"], "acrobot": ["azar"], "atrapar": ["azar"]}


def vidas(m: str, c: str) -> dict:
    return {s: json.loads(f.read_text()) for s in S[m] if (f := D.SAL / m / c / f"s{s}.json").exists()}


def compara(a: list, b: list) -> tuple:
    d = np.subtract(b, a)
    d = d[np.isfinite(d)]
    q = d[np.random.default_rng(0).integers(len(d), size=(20_000 if len(d) < 1000 else 4_000, len(d)))].mean(1)
    return float(np.nanmean(a)), float(np.nanmean(b)), float(d.mean()), float(np.percentile(q, 1.25)), float(np.percentile(q, 98.75)), len(d)


if __name__ == "__main__":
    V = {m: (vidas(m, A), vidas(m, B)) for m in S}
    falta = {m: [len(S[m]) - len(x) for x in v] for m, v in V.items() if any(len(x) < len(S[m]) for x in v)}
    if falta:
        raise SystemExit(f"falta, y no se lee nada: {falta}")
    malas, out = [], {}
    for m, (a, b) in V.items():
        print(f"\n== {m}, {len(a)} pares; intervalos del 97.5 %")
        filas = [(k, g, True) for k, g in JUZGA[m]] + [(k, None, False) for k in SOLO_INFORMA.get(m, [])]
        for k, margen, decide in filas:
            T = [s for s in S[m] if k in a[s] and k in b[s]]
            x = compara([a[s][k] for s in T], [b[s][k] for s in T])
            out[f"{m}, {k}"] = x
            que = "" if not decide else "GANA" if x[3] > 0 else "DAÑA" if x[4] < 0 else "en duda" if margen is not None and x[3] < margen else "no daña"
            if que in ("DAÑA", "en duda"):
                malas.append((m, k, que))
            print(f"   {k:10s} n{x[5]:5d}  {x[0]:.5g} → {x[1]:.5g}  {x[2]:+.4g} [{x[3]:+.4g}, {x[4]:+.4g}] {que}")
        for j in a[S[m][0]].get("sabe", {}):
            x = compara([a[s]["sabe"][j] for s in S[m]], [b[s]["sabe"][j] for s in S[m]])
            out[f"{m}, sabe al final {j}"] = x
            que = "DAÑA" if x[4] < 0 else "GANA" if x[3] > 0 else "no daña"
            if que == "DAÑA":
                malas.append((m, f"sabe {j}", que))
            print(f"   sabe {j:18s} {x[0]:.4f} → {x[1]:.4f}  {x[2]:+.4f} [{x[3]:+.4f}, {x[4]:+.4f}] {que}")
    gana = all(out[f"breakout, {k}"][3] > 0 for k in ("vida", "mejor"))
    print("\nBreakout gana:", gana, "| daños o dudas:", malas or "ninguno", "| pasa:", gana and not malas)
    (D.P.RAIZ / "results" / "version06" / "premio_ocultas.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
