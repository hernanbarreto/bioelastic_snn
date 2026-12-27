"""¿La forma es la misma sin la ráfaga de base? (README 6.37 y 6.38). La ráfaga solo cambia el cálculo si recorta: p = clip(0.5 + amp h u).
Cuenta los recortes en las redes ya aprendidas de los bancos, y compara 100 vidas de W4 con y sin ella (semillas piloto)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_capas as E  # noqa: E402
from bancos_capas import flujo  # noqa: E402
from bioelastic.dendritas import nucleo_capas  # noqa: E402
from pila_capas import Pila  # noqa: E402

T = json.loads((E.SAL / "tasas.json").read_text())
S = [12000, 12001, 12002, 12003]
for b in E.BANCOS:
    for n in ("prof", "prof_vm"):
        c, kw = E.condiciones(b)[n]
        f = flujo(b, S, 60000)
        p = Pila(f.entrada, c, f.clases, S, "h3c", T[f"{b}/{n}"]["eta"], **kw)
        antes = []
        for momento in ("nace", "aprendida"):
            if momento == "aprendida":
                nucleo_capas.vivir(p, f)
            X, y = f.X[:, :2000], f.y[:, :2000]
            En, _, o = p.forward(X)[-1]
            Tg = np.eye(4, dtype=np.float32)[y]
            a = p.deltas(En, o, Tg)[0]
            l = p.deltas(En, o, Tg, "fa")[0]
            antes.append([float((np.abs(x - z) > 1e-5 * (1 + np.abs(z))).mean()) for x, z in zip(a, l)])
        print(b, n, "fracción de señales recortadas por oculta, al nacer y al final:", antes, flush=True)
import w4_capas as W  # noqa: E402

W.SAL = E.SAL / "diag_rafaga"
for x in ("cap", "capr"):
    R = W.lote(x, 0.1, list(range(12000, 12100)), "w4")
    print(x, "vida", W.m(R, "vida"), "anticipa", W.m(R, "pred_real_acierto"), "aprender", W.m(R, "energia_aprender_por_paso"), flush=True)
