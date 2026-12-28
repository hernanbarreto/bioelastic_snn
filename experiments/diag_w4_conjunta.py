"""Diagnóstico: qué pieza hace morir a la red con todo en W4 (conjunta_criterios.json, enmienda 3).   python experiments/diag_w4_conjunta.py brazo,brazo [desde] [vidas]"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import con_nucleo  # noqa: E402

con_nucleo.preparar_entorno()

import exp_conjunta as J  # noqa: E402
import numpy as np  # noqa: E402

T, C = {"logro": {"contra": 2.0, "en_juego": 1000.0}}, {"logro": {"contra": 2.0, "bastante": 3.0}}
VARIANTES = {"tiempo": T, "cons": C, "tiempo_bastante": {"logro": {"contra": 2.0, "en_juego": 1000.0, "bastante": 3.0}},
             **{f"{n}_{q}": {**k, "pulso_por": f"rama_{q}"} for n, k in (("tiempo", T), ("cons", C)) for q in ("evi", "nec", "dos")}}
SAL = J.N.RAIZ / "results" / "conjunta" / "diag_w4"


P = J.C["piezas"]
BASE = J.X.CONDICIONES["v05_sep"]
SOLO = {f"solo_{'_'.join(q)}": {**BASE, **{k: v for n in q for k, v in P[n].items()}} for q in
        (("premio",), ("azar",), ("horizonte",), ("repaso",), ("horizonte", "azar"), ("repaso", "azar"), ("horizonte", "repaso"), ("horizonte", "premio"), ("repaso", "premio"), ("premio", "azar"))}
HR = {**P["horizonte"], **P["repaso"]}
SOLO.update({f"hra_{q}": {**BASE, **HR, "pulso": 0.2, "pulso_por": f"rama_{q}"} for q in ("nec", "duda", "nec_duda", "sor")})
SOLO.update(separa=dict(BASE), hr_sin_separa={**J.X.CONDICIONES["v05"], **HR}, hr={**BASE, **HR})
SOLO.update({f"sin_premio_{q}": {**J.brazo("sin_premio"), "pulso_por": f"rama_{q}"} for q in ("evi", "nec", "dos")}, sin_premio_medio={**J.brazo("sin_premio"), "pulso": 0.5})


_brazo = J.brazo


def argumentos(b: str) -> dict:
    return {**J.brazo("todo"), **VARIANTES[b]} if b in VARIANTES else SOLO.get(b) or _brazo(b)


def vida(b: str, s: int) -> dict:
    f = SAL / b / f"s{s}.json"
    if not f.exists():
        r = J.N.vida_w4(J.X.con_cuerpo(argumentos(b), "w4"), s)
        J.N.XF._guardar(f, r)
    return json.loads(f.read_text())


def juegos(m: str, B: list[str], n: int, a: int = 79500) -> None:
    """Las medidas de la conjunta en los demás mundos, vidas de diseño, contra el primer brazo. Con el peor décimo."""
    J.brazo = argumentos
    V = {}
    for b in B:
        for s in range(a, a + n):
            f = SAL.parent / "diag_juegos" / m / b / f"s{s}.json"
            if not f.exists():
                J.N.XF._guardar(f, J.vida(m, b, s))
            V.setdefault(b, []).append(json.loads(f.read_text()))
    J.brazo = _brazo
    print(f"\n== {m}, {n} vidas")
    for q in V[B[0]][0]:
        print(f"   {q:14s}", "  ".join(f"{b} {np.mean([v[q] for v in V[b]]):.4g}" for b in B))
    if m == "acrobot":
        print("   trabadas, retorno final peor que -130", "  ".join(f"{b} {sum(v['retorno'] < -130 for v in V[b])}" for b in B), "| décimo peor", "  ".join(f"{b} {np.percentile([v['retorno'] for v in V[b]], 10):.0f}" for b in B))
    print("   domina, décimo peor", "  ".join(f"{b} {np.percentile([v['domina'] for v in V[b]], 90):.0f}" for b in B))
    for b in B[1:]:
        d = {q: np.array([x[q] - y[q] for x, y in zip(V[b], V[B[0]])]) for q in V[b][0]}
        e = {q: 2.3 * v.std(ddof=1) / n ** 0.5 for q, v in d.items()}
        print(f"   {b} - {B[0]}: " + " · ".join(f"{q} {v.mean():+.3g} ± {e[q]:.2g}*" for q, v in d.items() if abs(v.mean()) > e[q] > 0), flush=True)


if __name__ == "__main__" and sys.argv[1] == "juegos":
    for m_ in sys.argv[2].split(","):
        juegos(m_, sys.argv[3].split(","), int(sys.argv[4]))
elif __name__ == "__main__":
    a, n = int(sys.argv[2]) if len(sys.argv) > 2 else 78500, int(sys.argv[3]) if len(sys.argv) > 3 else 100
    for b in sys.argv[1].split(","):
        V = [vida(b, s) for s in range(a, a + n)]
        v, c = np.array([x["vida"] for x in V]), {}
        for x in V:
            c[str(x["causa"])] = c.get(str(x["causa"]), 0) + 1
        print(f"{b:16s} vida {v.mean():.0f}  mueren {sum(x['murio'] for x in V)} de {n}, antes de 10 000 {(v < 10_000).sum()}  causas {c}  anticipa {np.mean([x['pred_real_acierto'] for x in V]):.4f}  "
              f"balance {np.mean([x['balance_por_paso'] for x in V]):.2e}", flush=True)
