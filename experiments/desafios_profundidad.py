"""Más capas en la vida de desafíos, con la vuelta que aprende (README 6.36 y 6.37), en Rust.
Criterios: experiments/desafios_profundidad_criterios.json.

  BIOELASTIC_NUCLEO=1 python experiments/desafios_profundidad.py piloto | medir | ampliar | veredicto
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import desafios_capas as D  # noqa: E402
import exp_necesaria as N  # noqa: E402

C = json.loads((Path(__file__).resolve().parent / "desafios_profundidad_criterios.json").read_text())
SAL = D.RAIZ / "results" / "capas" / "desafios_profundidad"


def lote(guion, brazo, tasa, sem, carpeta="med"):
    f = SAL / carpeta / f"{guion}_{brazo}@{tasa:g}_{sem[0]}_{sem[-1]}.json"
    if not f.exists():
        D.X.CONDICIONES["_prof"] = {**C["brazos"][brazo]["cerebro"], "eta": tasa}
        crit = D.X.criterios()
        R = [{"semilla": s, **D.una(guion, D.X.vivir_nucleo(guion, "_prof", s), crit)} for s in sem]
        f.parent.mkdir(parents=True, exist_ok=True)
        f.with_suffix(".tmp").write_text(json.dumps(R))
        f.with_suffix(".tmp").replace(f)
        print("  ", carpeta, guion, brazo, tasa, sem[0], {k: round(float(np.mean([r[k] for r in R])), 3) for k in R[0] if k != "semilla"}, flush=True)
    return json.loads(f.read_text())


def piloto():
    P, T = C["piloto"], {"default": 0.1}
    sem = list(range(P["semillas"][0], P["semillas"][1] + 1))
    for b in C["brazos"]:
        if b == "default":
            continue
        t = {e: [float(np.mean([r[k] for r in lote(P["guion"], b, e, sem, "piloto")])) for k in ("sabe", "rapidez")] for e in P["tasas"]}
        T[b] = max((e for e in t if t[e][0] >= max(v[0] for v in t.values()) - 0.01), key=lambda e: t[e][1])
        print(b, T[b], t, flush=True)
    (SAL / "tasas.json").write_text(json.dumps(T, indent=1))


def medir(ampliar=False):
    T = json.loads((SAL / "tasas.json").read_text())
    for g in C["guiones"]:
        for s in range(C["semillas"][0], (C["ampliada"] if ampliar else C["semillas"][1]) + 1, 20):
            for b in C["brazos"]:
                lote(g, b, T[b], list(range(s, s + 20)))


def veredicto():
    V = {}
    for g in C["guiones"]:
        R = {b: {r["semilla"]: r for f in (SAL / "med").glob(f"{g}_{b}@*.json") for r in json.loads(f.read_text())} for b in C["brazos"]}
        s = sorted(set.intersection(*(set(v) for v in R.values())))
        if len(s) < C["semillas"][1] - C["semillas"][0] + 1:
            print(g, "incompleto:", len(s))
            continue
        ks = [k for k in C["medidas"] if k in R["default"][s[0]]]
        for b in R:
            print(f"{g:10s} {b:11s} n {len(s)}", {k: round(float(np.mean([R[b][i][k] for i in s])), 3) for k in ks})
        for a, b, _ in C["comparaciones"]:
            for k in ks:
                x, y = (np.array([R[q][i][k] for i in s]) for q in (a, b))
                V[f"{g}: {a} - {b}, {k}"] = j = N.juzgar(x, y, 0.1 * abs(float(y.mean())), C["confianza"])
                print(f"  {a} - {b}, {k}: {j['diferencia']:+.4g} [{j['ic'][0]:+.4g}, {j['ic'][1]:+.4g}] {j['juicio']}{', gana' if j['mejora'] else ''}")
    (SAL / "veredicto.json").write_text(json.dumps(V, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    {"piloto": piloto, "medir": medir, "ampliar": lambda: medir(True), "veredicto": veredicto}[sys.argv[1]]()
