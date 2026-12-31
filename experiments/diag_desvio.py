"""Diagnóstico en CartPole, sin tocar la red: en cada paso del último quinto de la vida, si cae la copia que hace siempre lo que prefiere y la que
antes se desvía una vez; y si la preferencia o el valor del estado lo avisan (registro 6.45).

    BIOELASTIC_NUCLEO=1 python experiments/diag_desvio.py 126200 126226 salida.pkl
"""
import os
import pathlib
import pickle
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
os.environ["BIOELASTIC_DESVIO"] = "1"
import con_nucleo  # noqa: E402

con_nucleo.preparar_entorno()

import exp_conjunta as J  # noqa: E402
import numpy as np  # noqa: E402

from bioelastic.mundo import nucleo  # noqa: E402


def auc(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, bool)
    r, n = x.argsort().argsort() + 1.0, y.sum()
    return (r[y].sum() - n * (n + 1) / 2) / (n * (~y).sum())


O = []
for s in range(int(sys.argv[1]), int(sys.argv[2])):
    r = nucleo.vida("carro", s, 50_000, cerebro=J.X.con_cuerpo({}, "carro"))
    O.append({"s": s, "ep": r["episodios"], "d": r["desvios"]})
pathlib.Path(sys.argv[3]).write_bytes(pickle.dumps(O))
# paso, hizo otra cosa, probabilidades, ventaja del preferido, valor, cae siempre, cae si se desvía, pasos hasta la caída
R = np.array([[o["s"], d[0], d[1] != d[2], d[5], d[6], d[7], d[8], e[1] - d[0] if e[4] else 999]
              for o in O for d in o["d"] for e in o["ep"] if e[0] < d[0] <= e[1] and d[0] - e[0] <= 415], float)
v = R[:, 5] == 0
print("fatal de un solo desvío, donde lo preferido salva:", int((R[v, 6] == 1).sum()), "de", int(v.sum()))
for lo, hi in ((60, 120), (120, 250)):
    for s in np.unique(R[:, 0]):
        q = (R[:, 0] == s) & v & (R[:, 7] > lo)
        y = R[q, 7] <= hi
        if y.sum() > 20:
            print(f"caída a {lo}-{hi} pasos, vida {s:.0f}: valor bajo {auc(-R[q, 4], y):.2f}, ventaja del preferido {auc(R[q, 3], y):.2f}")
