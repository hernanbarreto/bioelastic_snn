"""La 0.4.0 más soltar el hábito contra la 0.4.0 (README 6.39). Preinscripción en soltar04_criterios.json.

    exp_soltar04.py desafios primera|ampliacion
    exp_soltar04.py traer <carpeta version04>        # las vidas de la 0.4.0 ya corridas, después de repetir dos por mundo
    exp_soltar04.py medir|ampliar [mundo ...] | leer
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["PRUEBA"] = "sus"            # los juegos, con los pasos y las medidas de version04
import exp_transferencia2 as T  # noqa: E402  (deja listo el núcleo)
import numpy as np  # noqa: E402

import exp_factorial as XF  # noqa: E402  isort: skip
import exp_necesaria as N  # noqa: E402  isort: skip
import juegos_capas as J  # noqa: E402  isort: skip

C = json.loads((T.G.X.RAIZ / "experiments" / "soltar04_criterios.json").read_text())
SAL = T.G.X.RAIZ / "results" / "transferencia" / "soltar04"
T.SALIDA = SAL / "desafios"
T.G.SALIDA = T.SALIDA / "x"


def desafios(tanda: str) -> None:
    a, b = C["desafios"]["semillas"][tanda]
    for i in range(a, b, 20):
        for sim in ("igual", "mudo"):
            for c, k in C["brazos"].items():
                T.G.escalera(f"{c}_{sim}", i, i + 20, k, sim)


def una(mundo: str, brazo: str, s: int) -> dict:
    k = dict(C["brazos"][brazo])
    if mundo == "w4":
        return N.medidas("w4", N.vida_w4(k, s))
    if mundo == "breakout":
        XF.CELDAS[f"s04_{brazo}"] = k
        return N.medidas("breakout", XF.vida_juego("breakout", f"s04_{brazo}", s, observar=False))
    r = J.una(mundo, k, s)
    return {**r, "gasto": -r["gasto"]}


def _guardar(f: Path, d) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    f.with_suffix(".tmp").write_text(json.dumps(d))
    f.with_suffix(".tmp").replace(f)


def traer(carpeta: str) -> None:
    for m, q in C["mundos"].items():
        F = [f for f in sorted((Path(carpeta) / m).glob("v04_4*.json")) if not (SAL / m / f.name).exists()]
        if not F:
            continue
        if m != "breakout":
            for r in json.loads(F[0].read_text())[:2]:
                x = {**una(m, "v04", r["semilla"]), "semilla": r["semilla"]}
                if any(x[k] != r[k] and not (x[k] != x[k] and r[k] != r[k]) for k in r):
                    raise SystemExit(f"{m} {r['semilla']}: no sale igual acá\n{x}\n{r}")
        for f in F:
            _guardar(SAL / m / f.name, json.loads(f.read_text()))
        print(m, len(F), "lotes traídos, dos vidas repetidas iguales", flush=True)


def medir(*mundos, ampliar: bool = False) -> None:
    for m in mundos or C["mundos"]:
        q = C["mundos"][m]
        for s in range(q["semillas"][0], (q["ampliada"] if ampliar else q["semillas"][1]) + 1, q["lote"]):
            for b in C["brazos"]:
                f = SAL / m / f"{b}_{s}_{s + q['lote'] - 1}.json"
                if not f.exists():
                    _guardar(f, [{**una(m, b, i), "semilla": i} for i in range(s, s + q["lote"])])


def margen(clave: str, y: float) -> float:
    m = [C["margen"] * abs(y - C["piso"].get(clave, 0.0))]
    if clave in C["proporciones"]:
        m.append(C["margen_error"] * (1 - y))
    return min(m + [C["margen_absoluto"][clave]] if clave in C["margen_absoluto"] else m)


def leer() -> None:
    out = {}
    for m, q in C["mundos"].items():
        D = {b: {r["semilla"]: r for f in (SAL / m).glob(f"{b}_4*.json") for r in json.loads(f.read_text())} for b in C["brazos"]}
        S = sorted(set(D["v04"]) & set(D["v04_soltar"]))
        if len(S) < 2:
            continue
        for k in (*q["deciden"], *q["informadas"]):
            x, y = (np.array([D[b][s][k] for s in S], float) for b in ("v04_soltar", "v04"))
            clave = f"{m}:{k}"
            out[clave] = r = N.juzgar(x, y, margen(clave, float(np.nanmean(y))), C["confianza"])
            print(f"{clave:26s} n {r['n']:4d} {r['default']:10.4g} -> {r['default'] + r['diferencia']:10.4g}  {r['diferencia']:+.4g} "
                  f"[{r['ic'][0]:+.4g}, {r['ic'][1]:+.4g}] margen {r['margen']:.3g}: {r['juicio']}{', gana' if r['mejora'] else ''}")
    for sim in ("igual", "mudo"):
        V = {b: T.vidas(f"{b}_{sim}") for b in C["brazos"]}
        if all(len(v) > 1 for v in V.values()):
            for n in next(iter(V["v04"].values())):
                for k in ("p100", "pasos"):
                    out[f"{sim}: {n}, {k}"] = r = T.contra(V["v04_soltar"], n, V["v04"], n, k)
                    print("  " + T._linea(f"{sim}: {n}, {k}", r))
    _guardar(SAL / "informe.json", out)


if __name__ == "__main__":
    q, *r = sys.argv[1:]
    {"desafios": desafios, "traer": traer, "medir": medir, "ampliar": lambda *m: medir(*m, ampliar=True), "leer": leer}[q](*r)
