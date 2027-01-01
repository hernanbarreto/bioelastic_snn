"""Cuenta, desde las vidas guardadas del camino, lo que se publica de buscar y ahorrar.

    python experiments/leer_busca.py results/busca/diseno/camino_455000
"""
import json
import sys
from pathlib import Path

D = Path(sys.argv[1])
for v in sorted(p for p in D.iterdir() if p.is_dir()):
    for c in sorted(p for p in v.iterdir() if p.is_dir()):
        R = [json.loads(f.read_text()) for f in sorted(c.glob("s*.json"))]
        U = [r["fases"][-1] for r in R]
        P = [u["por"] for u in U]                                             # por dónde terminó cada intento de la última fase: c corto, l largo, x no llegó
        peor = sorted(min((1 - p[i:i + 50].count("x") / 50 for i in range(len(p) - 49)), default=1.0) for p in P)
        gasto = []                                                            # energía por llegada en el último cuarto
        for u in U:
            k = [i for i, t in enumerate(u["t_intentos"]) if t > 0.75 * u["pasos"]]
            gasto.append((u["gastado"][k[-1]] - u["gastado"][k[0] - 1]) / max(sum(u["por"][i] != "x" for i in k), 1))
        que = [h[1] for r in R for h in r["ramas"]]
        print(f"{v.name:9s} {c.name:26s} vidas {len(R)} | prueban el corto {sum('c' in p for p in P)}, terminan por él (90 de los últimos 100) {sum(p[-100:].count('c') >= 90 for p in P)}"
              f" | busca {que.count('busca')}, falla buscando {que.count('busca falla')} de {sum(len(f['por']) for r in R for f in r['fases'])} intentos"
              f" | fallos en la última fase {sum(p.count('x') for p in P)} | peor tramo de 50: mediana {peor[len(peor) // 2]:.2f}, mínimo {peor[0]:.2f} | energía por llegada {sum(gasto) / len(gasto):.4f}")
