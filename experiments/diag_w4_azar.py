"""Cómo mueren en W4 las vidas del escalón 2 que mueren solo con el azar que baja. Repite con traza vidas ya leídas: es exploratorio.

    BIOELASTIC_NUCLEO=1 python experiments/diag_w4_azar.py <results/conjunta/escalon2/w4> <salida.pkl>
Cada paso: energía, fuente, rol, acto, dada por sabida, azar que queda, apuesta (-1 no cuenta), anticipó bien, fallo, mayor probabilidad.
"""
import glob
import json
import os
import pathlib
import pickle
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
os.environ["BIOELASTIC_TRAZA_W4"] = "1"
import con_nucleo  # noqa: E402

con_nucleo.preparar_entorno()

import exp_conjunta as J  # noqa: E402
import numpy as np  # noqa: E402

from bioelastic.mundo import nucleo  # noqa: E402

G, _vidas = [], nucleo.vidas_w4


def _con_traza(*a, **k):
    G[:] = _vidas(*a, **k)
    return G


nucleo.vidas_w4 = _con_traza


def traza(k: dict, s: int) -> dict:
    J.N.vida_w4(J.X.con_cuerpo(k, "w4"), s)
    r = G[0]
    return {"T": np.array(r["traza"], float), "t": r["t"], "cambios": r["cambios"], "ramas": r["ramas"]}


if __name__ == "__main__":
    V = {b: {int(f[-11:-5]): json.loads(open(f).read()) for f in glob.glob(f"{sys.argv[1]}/{b}/*.json")} for b in ("default", "azar")}
    mueren = sorted(s for s in V["azar"] if V["azar"][s]["muere"] > V["default"][s]["muere"])[:80]
    viven = sorted(s for s in V["azar"] if not V["azar"][s]["muere"] and not V["default"][s]["muere"])[:60]
    D = {s: {"azar": traza({"pulso": 0.2, "pulso_por": "rama_nec"}, s), "base": traza({}, s)} for s in mueren + viven}
    assert all(D[s]["azar"]["t"] == V["azar"][s]["vida"] and D[s]["base"]["t"] == V["default"][s]["vida"] for s in D)
    pathlib.Path(sys.argv[2]).write_bytes(pickle.dumps((mueren, viven, D)))
