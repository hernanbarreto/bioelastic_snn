"""La 0.4.0 con y sin las piezas que sobraron en la 0.3.0 (README 6.38). Criterios: experiments/necesaria_v04_criterios.json.

    python experiments/necesaria_v04.py medir [mundo ...] | ampliar mundo | informe

Necesita version04.py (agent/capas), de donde salen la 0.4.0, sus semillas, sus lotes y sus vidas: en W4 y los juegos acá se corre solo el brazo
sin las piezas. Vidas en results/necesaria/v04/<mundo>/; retoma.
"""
from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import con_nucleo  # noqa: E402

if __name__ == "__main__":
    con_nucleo.preparar_entorno()

import exp_necesaria as N  # noqa: E402
import numpy as np  # noqa: E402
import version04 as V  # noqa: E402

K = json.loads((N.RAIZ / "experiments" / "necesaria_v04_criterios.json").read_text())
SAL = N.SALIDA / "v04"


def cerebro(brazo: str) -> dict:
    k = dict(V.C["brazos"]["v04"])
    if brazo == "v04_reducida":
        k["sin"] = sorted({*k.get("sin", ()), *N.criterios()["reducida"]["cerebro"]["sin"]})
    return k


def medir(mundo: str, ampliar: bool = False) -> None:
    if mundo in N.DESAFIOS:
        for s in range(*(K["ampliada"] if ampliar else K["mundos"])[mundo]):
            for b in ("v04", "v04_reducida"):
                f = SAL / mundo / b / f"s{s}.json"
                if not f.exists():
                    N.XF._guardar(f, N.vida_desafios(N.DESAFIOS[mundo], cerebro(b), f"nec_{b}", s))
                    print(mundo, b, s, flush=True)
        return
    m = V.C["mundos"][mundo]
    V.C["brazos"]["v04_reducida"] = cerebro("v04_reducida")
    for s in range(m["semillas"][0], (m["ampliada"] if ampliar else m["semillas"][1]) + 1, m["lote"]):
        f = SAL / mundo / f"v04_reducida_{s}_{s + m['lote'] - 1}.json"
        if not f.exists():
            N.XF._guardar(f, [{**V.una(mundo, "v04_reducida", i), "semilla": i} for i in range(s, s + m["lote"])])
            print(mundo, s, flush=True)


def leer(mundo: str) -> tuple[dict, dict]:
    """{semilla: medidas} de v04 sin las piezas y de v04."""
    if mundo in N.DESAFIOS:
        return tuple({int(f.stem[1:]): N.medidas(mundo, json.loads(f.read_text())) for f in (SAL / mundo / b).glob("s*.json")}
                     for b in ("v04_reducida", "v04"))
    return tuple({r["semilla"]: r for f in d.glob(p) for r in json.loads(f.read_text())}
                 for d, p in ((SAL / mundo, "v04_reducida_*.json"), (V.SAL / mundo, "v04_4*.json")))


def informe() -> dict:
    out = {}
    for m, r in K["mundos"].items():
        A, B = leer(m)
        ss = sorted(set(A) & set(B))
        if len(ss) < r[1] - r[0]:
            print(m, "faltan vidas:", len(ss))
            continue
        out[m] = {}
        for x in [k for k in A[ss[0]] if k != "semilla"]:
            a, b = ([float(M[s][x]) for s in ss] for M in (A, B))
            c, y = f"{m}:{x}", float(np.nanmean(b))
            mg = N.margen(N.criterios(), c, y) if m in N.DESAFIOS else V.margen(c, y - V.C["piso"].get(c, 0.0))
            out[m][x] = j = {**N.juzgar(a, b, mg, K["confianza"]), "decide": x in K["deciden"][m]}
            print(f"{m} {x} n {j['n']} {j['default']:.5g} {j['diferencia']:+.4g} [{j['ic'][0]:+.4g}, {j['ic'][1]:+.4g}] margen {mg:.3g} {j['juicio']}"
                  f"{'' if j['decide'] else ' (informada)'}{' PÉRDIDA MENOR' if j['pierde_menos_que_el_margen'] else ''}")
    J = [j for m in out.values() for j in m.values()]
    v = ("incompleta" if len(out) < len(K["mundos"]) else "daña" if any(j["juicio"] == "pierde" for j in J) else
         "confirmar la pérdida menor" if any(j["ic"][1] < 0 for j in J) else
         "salen las cuatro" if all(j["juicio"] == "no pierde" for j in J if j["decide"]) else "duda")
    N.XF._guardar(SAL / "informe.json", {"resultado": v, "mundos": out})
    print("==", v)
    return out


if __name__ == "__main__":
    q, *ms = sys.argv[1:]
    if q == "informe":
        informe()
    else:
        for w in ms or K["mundos"]:
            medir(w, q == "ampliar")
