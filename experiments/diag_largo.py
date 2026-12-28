"""Diagnóstico: por qué el camino final queda más largo con la 0.6.0 en Acrobot y MountainCar. Vidas de diseño (79400 en adelante); no decide.

    python experiments/diag_largo.py acrobot|montana brazo,brazo [vidas]
    python experiments/diag_largo.py dano mundo,mundo base,brazo vidas
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import con_nucleo  # noqa: E402

con_nucleo.preparar_entorno()

import exp_conjunta as J  # noqa: E402
import numpy as np  # noqa: E402

from bioelastic.mundo import nucleo  # noqa: E402

SAL = J.N.RAIZ / "results" / "largo"
RAMAS = {**J.X.CONDICIONES["v05_sep"]["ramas"], "insiste": True}
PRISA = {"logro": {"contra": 2.0, "prisa": 2.0}}
VARIANTES = {"marca": {"rastro_marca": True}, "prisa": PRISA, "insiste": {"ramas": RAMAS}, "prisa_insiste": {**PRISA, "ramas": RAMAS},
             "varia3": {"varia": 3.0}, "varia10": {"varia": 10.0}, "prisa_varia3": {**PRISA, "varia": 3.0}, "prisa_varia10": {**PRISA, "varia": 10.0},
             "todo3": {**PRISA, "varia": 3.0, "ramas": RAMAS}}


_todo = J.brazo
HR = {**J.X.CONDICIONES["v05_sep"], **J.C["piezas"]["horizonte"], **J.C["piezas"]["repaso"]}        # el escalón 1
SOBRE = {"hr": HR, "hr_varia3": {**HR, "varia": 3.0}, "hr_ensaya": {**HR, "ramas": {**HR["ramas"], "ensaya": 3.0}}, "hr_las_dos": {**HR, "varia": 3.0, "logro": {"prisa": 2.0}}}


def brazo(b: str) -> dict:
    if b in SOBRE:
        return dict(SOBRE[b])
    return {**_todo("todo"), **VARIANTES[b]} if b in VARIANTES else _todo(b)


def vida(m: str, b: str, s: int) -> dict:
    f = SAL / m / b / f"s{s}.json"
    if not f.exists():
        r = nucleo.vida(m, s, J.L.JUEGOS[m][0], cerebro=J.X.con_cuerpo(brazo(b), m))
        J.N.XF._guardar(f, {"E": [[e[1], e[2]] for e in r["episodios"]], "repasos": r["cuenta"].get("repasos_camino", 0), "gasto": J.N.P_SPK * r["spikes_por_paso"] + J.N.P_SYN * r["sinapsis_por_paso"]})
    return json.loads(f.read_text())


def dano(m: str, B: list[str], n: int) -> None:
    """Las medidas de la conjunta en otro mundo, contra todo."""
    J.brazo = brazo
    V = {}
    for b in B:
        for s in range(79400, 79400 + n):
            f = SAL / "dano" / m / b / f"s{s}.json"
            if not f.exists():
                J.N.XF._guardar(f, J.vida(m, b, s))
            V.setdefault(b, []).append(json.loads(f.read_text()))
    print(f"\n== {m}, {n} vidas")
    for q in V[B[0]][0]:
        print(f"   {q:14s}", "  ".join(f"{b} {np.mean([v[q] for v in V[b]]):.4g}" for b in B))
    for b in B[1:]:
        d = {q: np.array([x[q] - y[q] for x, y in zip(V[b], V[B[0]])]) for q in V[b][0]}
        print(f"   {b} - {B[0]}: " + " · ".join(f"{q} {v.mean():+.3g} ± {2.3 * v.std(ddof=1) / n ** 0.5:.2g}{'*' if abs(v.mean()) > 2.3 * v.std(ddof=1) / n ** 0.5 else ''}" for q, v in d.items()), flush=True)


if __name__ == "__main__" and sys.argv[1] == "dano":
    for m_ in sys.argv[2].split(","):
        dano(m_, sys.argv[3].split(","), int(sys.argv[4]))
elif __name__ == "__main__":
    m, B, n = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3]) if len(sys.argv) > 3 else 30
    T = J.L.JUEGOS[m][0]
    print(m, "retorno medio en cada décimo de la vida; al final, deciles del último décimo", flush=True)
    for b in B:
        V = [vida(m, b, s) for s in range(79400, 79400 + n)]
        c = [[np.mean([e[1] for e in v["E"] if T * i / 10 < e[0] <= T * (i + 1) / 10] or [np.nan]) for i in range(10)] for v in V]
        print(f"{b:16s}", np.round(np.nanmean(c, 0)).astype(int).tolist(), "|", np.round(np.nanpercentile([x[-1] for x in c], [10, 25, 50, 75, 90])).astype(int).tolist(),
              f"media {np.nanmean([x[-1] for x in c]):.1f}", flush=True)
