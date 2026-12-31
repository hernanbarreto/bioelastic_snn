"""Diagnóstico en W4, sin tocar la red: cuántos pasos son de peligro conocido (el valor del estado cae un desvío estándar por debajo de su media de los
últimos 1 000 pasos, y el error al anticipar no pasa del habitual), y si ahí hacer lo que no prefería la salvó.

    BIOELASTIC_NUCLEO=1 python experiments/diag_peligro_w4.py semilla,semilla,... salida.json
"""
import json
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
os.environ["BIOELASTIC_DESVIO"] = "1"
import con_nucleo  # noqa: E402

con_nucleo.preparar_entorno()

import exp_conjunta as J  # noqa: E402

from bioelastic.mundo import nucleo  # noqa: E402

G, _v = [], nucleo.vidas_w4


def _t(*a, **k):
    G[:] = _v(*a, **k)
    return G


nucleo.vidas_w4 = _t
out = {}
for s in map(int, sys.argv[1].split(",")):
    x = J.N.vida_w4(J.X.con_cuerpo({}, "w4"), s)
    ya = json.loads((J.N.RAIZ / "results/conjunta/escalon2/w4/default" / f"s{s}.json").read_text()) if (J.N.RAIZ / "results/conjunta/escalon2").exists() else None
    out[s] = {"vida": x["vida"], "igual": None if ya is None else ya["vida"] == x["vida"], "cambios": G[0]["cambios"], "d": G[0]["desvios"]}
    print(s, x["vida"], out[s]["igual"], flush=True)
pathlib.Path(sys.argv[2]).write_text(json.dumps(out))
