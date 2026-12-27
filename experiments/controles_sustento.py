"""Los controles de la exploración corregida que van al núcleo (sustento_medicion.json, «controles»): la red agrandada y la pieza sin
sustento, en los mundos que gana y en sus semillas. El de delta_u repartido al azar va con el reparto del núcleo
(`explorar_azar`).

    PIEZA=sil FORMA=sus python experiments/controles_sustento.py
"""
import json
import os

import con_nucleo

con_nucleo.preparar_entorno()

import medir_silencio as M  # noqa: E402
import numpy as np  # noqa: E402
from verificar_nucleo import diferencias, ida  # noqa: E402

CONTROLES = ("grande", "sil", "sus_azar")


def verificar(mundo: str, cond: str) -> bool:
    M.P.preparar(cond)
    r = []
    for motor in ("0", "1"):
        os.environ["BIOELASTIC_NUCLEO"] = motor
        r.append(ida(M.C.vida_juego(mundo, cond, 90100, 20_000)))
    return r[1].get("motor") == "nucleo" and not diferencias(*r)


out = {}
for m, tandas in (("montana", ("primera",)), ("acrobot", ("primera", "ampliacion"))):
    for c in CONTROLES:
        assert verificar(m, c), (m, c)
    for t in tandas:
        M.correr(m, t, CONTROLES)
    S = [s for t in tandas for s in range(*M.SEM[m][t])]
    V = {c: M.vidas(m, c) for c in ("default", "sus", *CONTROLES)}
    out[m] = {"n": len(S), "medias": {c: {k: float(np.mean([float(V[c][s][k]) for s in S])) for k in ("final", "pasos_hasta", "llega", "spikes")}
                                      for c in V}}
    for c in CONTROLES:
        for k, signo in (("final", 1), ("pasos_hasta", -1)):
            d = signo * np.array([V["sus"][s][k] - V[c][s][k] for s in S])
            out[m][f"sus_menos_{c}:{k}"] = {"dif": float(d.mean()), "ic975": M.ic(d, 0.975)}
M.C._guardar(M.P.SALIDA / "controles_sustento.json", out)
print("==\n" + json.dumps(out, indent=1))
