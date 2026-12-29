"""La deuda en W4 (experiments/deuda_criterios.json).

    BIOELASTIC_NUCLEO=1 python experiments/exp_deuda.py correr [desde hasta] | leer primera|ampliacion        # retoma; solo se lee la tanda completa
"""
from __future__ import annotations

import json
import sys

import exp_mapa as M  # noqa: I001  primero: prepara el entorno del núcleo antes de NumPy
import exp_conjunta as J
import exp_necesidad as XN
import numpy as np
from scipy.stats import binomtest

X, EN, N = M.X, M.EN, J.N
CR = json.loads((X.RAIZ / "experiments" / "deuda_criterios.json").read_text())
SAL = X.RAIZ / "results" / "deuda" / "w4"
GUARDA = ("vida", "murio", "causa", "energia_aprender_por_paso", "balance_por_paso", "spikes", "sinapsis", "pred_real_acierto", "cambios_t", "cambios_tipo", "acierto_por_tipo")


def correr(a: int, b: int) -> None:
    for s in range(a, b):
        for c in CR["brazos"]:
            f = SAL / c / f"s{s}.json"
            if not f.exists():
                r = XN.vida("necesaria_w4", s, N.EX.condicion_w4({"cerebro": X.con_cuerpo(X.CONDICIONES[c], "w4")}, "necesaria_w4"))
                EN._guardar(f, {k: r[k] for k in GUARDA if k in r})


def ultimo(r: dict) -> str:
    v = [q for t, q in zip(r["cambios_t"], r["cambios_tipo"]) if t < r["vida"]]
    return v[-1] if v else "inicial"


def leer(tanda: str) -> None:
    q = CR["w4"]["semillas"]
    S = range(q["primera"][0], q[tanda][1])
    L = {c: {s: json.loads(f.read_text()) for s in S if (f := SAL / c / f"s{s}.json").exists()} for c in CR["brazos"]}
    if any(len(v) < len(S) for v in L.values()):
        raise SystemExit(f"falta completar la tanda {[len(v) for v in L.values()]}")
    A, B = (L[c] for c in CR["brazos"])
    out = {"pares": len(S), "cambian": sum(A[s]["vida"] != B[s]["vida"] for s in S)}
    for n, f in (("mueren", lambda r: r["murio"]), ("antes de 10 000", lambda r: r["murio"] and r["vida"] < 10000), ("tras reglas nuevas", lambda r: r["murio"] and ultimo(r) == "nueva")):
        x, y = (np.array([float(f(Z[s])) for s in S]) for Z in (A, B))
        i, j = int(((y > 0) & (x == 0)).sum()), int(((x > 0) & (y == 0)).sum())
        out[n] = {"hr": int(x.sum()), "hr_deuda": int(y.sum()), "solo con la deuda": i, "solo sin ella": j, "p": float(binomtest(i, i + j).pvalue) if i + j else 1.0, "puntos": [100 * float(v) for v in ((y - x).mean(), *N.XV.ic(y - x, 0.975))]}
    for k, f in (("vida", lambda r: r["vida"]), ("energia_aprender_por_paso", lambda r: r["energia_aprender_por_paso"])):
        x, y = (np.array([float(f(Z[s])) for s in S]) for Z in (A, B))
        out[k] = {"hr": float(x.mean()), "hr_deuda": float(y.mean()), "dif": [float(v) for v in ((y - x).mean(), *N.XV.ic(y - x, 0.975))]}
    print(json.dumps(out, indent=1, ensure_ascii=False))
    EN._guardar(SAL.parent / f"informe_{tanda}.json", out)


if __name__ == "__main__":
    if sys.argv[1] == "correr":
        correr(*(int(x) for x in sys.argv[2:4] or CR["w4"]["semillas"]["primera"]))
    else:
        leer(sys.argv[2])
