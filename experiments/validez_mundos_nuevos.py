"""Validez de Acrobot y atrapar con el control programado y el azar (silencio_criterios.json), semillas 300 a 309, sin red."""
import numpy as np

import exp_progreso as P
from bioelastic.mundo.juegos import AgenteAzar, vivir

for mundo, Control in (("acrobot", P.AC.AgenteBombeo), ("atrapar", P.AT.AgenteSeguidor)):
    mod, Cfg, Mundo = P.C.JUEGOS[mundo]
    for nombre, f in (("control", lambda s: Control()), ("azar", lambda s: AgenteAzar(mod.N_ACTOS, s))):
        R = [vivir(f(s), Mundo(Cfg(), s), 20000)["episodios"] for s in range(300, 310)]
        bien = [np.mean([(e[4] if mundo == "acrobot" else e[2] > 0) for e in r]) for r in R]
        print(mundo, nombre, "éxito", np.round(np.mean(bien), 3), "mínimo", np.round(min(bien), 3), "retorno",
              round(float(np.mean([np.mean([e[2] for e in r]) for r in R])), 2), flush=True)
