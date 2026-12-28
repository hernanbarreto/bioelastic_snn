"""Dos juegos que se ven iguales: que los resultados juzguen si esto sigue siendo lo de la rama (acierta.py; ramas.py, juzga), sobre la red de la 0.6.0.
Criterios: experiments/iguales_criterios.json. Las medidas son las de exp_conjunta.

    python experiments/exp_iguales.py correr primera [mundo,...] | leer primera

Una vida por archivo, en results/iguales/<mundo>/<brazo>/s<semilla>.json; retoma.
"""
from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import con_nucleo  # noqa: E402

if __name__ == "__main__":
    con_nucleo.preparar_entorno()

import exp_conjunta as J  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

N, X = J.N, J.X
C = json.loads((N.RAIZ / "experiments" / "iguales_criterios.json").read_text())
SAL, brazo_de_antes = N.RAIZ / "results" / "iguales", J.brazo


def brazo(b: str) -> dict:
    """v06: la red de la 0.6.0. juzga: la misma, y los resultados juzgan."""
    k = dict(brazo_de_antes("todo"))
    return {**k, "ramas": {**k["ramas"], "juzga": True}} if b == "juzga" else {**k, "ramas": {**k["ramas"], "juzga": True, "juzga_v": 1}} if b == "invierte" else k


J.brazo = brazo


def espejo(b: str, s: int) -> dict:
    K = X.criterios()
    K["desafios"].update(C["espejo"]["desafios"])
    K["guiones"]["espejo"] = C["espejo"]["guion"]
    X.CONDICIONES["iguales_" + b] = brazo(b)
    r = X.vivir_motor("espejo", "iguales_" + b, s, K)
    F = r["fases"]
    return {"domina_espejo": float(X.hasta_dominar(F[1], K)), "al_volver_40": float(np.mean([int(x) for x in F[2]["intentos"][:40]])),
            "volver_a_dominar": float(X.hasta_dominar(F[2], K)), **{"sabe_" + k: v["acierto"] for k, v in r["sabe_final"].items()},
            "caidas": sum(h[1] == "cae" for h in r["ramas"])}


def correr(etapa: str, solo=()) -> None:
    for m, S in C["semillas"].items():
        for s in range(*S[etapa]) if not solo or m in solo else ():
            for b in C["brazos"]:
                f = SAL / m / b / f"s{s}.json"
                if not f.exists():
                    N.XF._guardar(f, espejo(b, s) if m == "espejo" else J.vida(m, b, s))
        print(m, "completo" if not solo or m in solo else "salteado", flush=True)


def leer(etapa: str) -> dict:
    out = {}
    for m, S in C["semillas"].items():
        R = [s for e in list(S)[: list(S).index(etapa) + 1] for s in range(*S[e])]
        V = {b: {s: json.loads(f.read_text()) for s in R if (f := SAL / m / b / f"s{s}.json").exists()} for b in C["brazos"]}
        if min(map(len, V.values())) < len(R):
            print(f"== {m}: incompleto, sin leer")
            continue
        print(f"== {m}, {len(R)} pares")
        for k in C["medidas"][m]:
            a, b = (np.array([V[x][s][k] for s in R], float) for x in ("juzga", "v06"))
            d = a - b
            h = float(stats.t.ppf(0.9875, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
            out[f"{m}/{k}"] = {"n": len(d), "juzga": a.mean(), "v06": b.mean(), "dif": d.mean(), "ic": [d.mean() - h, d.mean() + h], "vidas_distintas": int((d != 0).sum())}
            print(f"  {k:18s} {a.mean():10.5g} contra {b.mean():10.5g}   {d.mean():+.4g} [{d.mean() - h:+.4g}, {d.mean() + h:+.4g}]  distintas {int((d != 0).sum())}")
    (SAL / f"informe_{etapa}.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    correr(sys.argv[2], sys.argv[3].split(",") if len(sys.argv) > 3 else ()) if sys.argv[1] == "correr" else leer(sys.argv[2])
