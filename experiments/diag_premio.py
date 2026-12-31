"""¿Por dónde atrasa gastar menos? (README 6.38). Descriptivo, 10 semillas piloto de Pong con dificultad fija, 50 000 pasos, sobre la 0.4.0.

El premio del actor es lo que baja el impulso de energía, r = g min(D(E antes) - D(E después), D(E antes)): con la reserva llena acertar no premia.
Se compara la 0.4.0, la reducida y la reducida que paga lo mismo (los precios por 2.741, el de Pong en la enmienda 5).
"""
import json

import con_nucleo

con_nucleo.preparar_entorno()

from dataclasses import replace  # noqa: E402

import exp_fallo as F  # noqa: E402
import numpy as np  # noqa: E402
from bioelastic.mundo import nucleo, pong  # noqa: E402
from bioelastic.mundo.genoma import Genoma  # noqa: E402
from bioelastic.mundo.senales import Homeostasis  # noqa: E402

g = Genoma.defecto().valores()
H = Homeostasis(g)
D = np.vectorize(lambda e: H.D(e, 0.0, 0.0))
out = {}
for n, b, k in (("v04", "v04", 1.0), ("v04_red", "v04_red", 1.0), ("v04_red_paga_igual", "v04_red", 2.741), ("v04_red_fallo", "v04_red_fallo", 1.0)):
    R = []
    for s in range(15000, 15010):
        c = pong.ConfigPong()
        c = replace(c, por_spike=c.por_spike * k, por_sinapsis=c.por_sinapsis * k)
        r = nucleo.vida("pong", s, 50_000, cerebro=F.cerebro(b), cfg=c, registrar=True)
        E = np.r_[c.E0, [x[3] for x in r["registro"]]]
        d = D(E)
        rec = g.g_recompensa * np.minimum(d[:-1] - d[1:], d[:-1])
        ev = np.array([(e[0], e[1]) for e in r["eventos"]])
        aciertos, errores = (ev[ev[:, 1] == v, 0].astype(int) - 1 for v in (1, 0) if (ev[:, 1] == v).any()) if len(set(ev[:, 1])) > 1 else (ev[:, 0].astype(int) - 1, np.array([], int))
        q = max(1, len(aciertos))
        R.append({"premio_por_acierto": rec[aciertos].mean(), "aciertos_sin_premio": float((rec[aciertos] < 0.1 * rec.max()).mean()),
                  "reserva_llena": float((E[1:] > 0.95 * c.E_max).mean()), "energia_media": float(E.mean()),
                  "castigo_por_error": float(rec[errores].mean()) if len(errores) else np.nan, "aciertos": q})
    out[n] = {x: float(np.nanmean([v[x] for v in R])) for x in R[0]}
    print(n, {x: round(v, 4) for x, v in out[n].items()}, flush=True)
F.N.XF._guardar(F.SAL / "diag_premio.json", out)
