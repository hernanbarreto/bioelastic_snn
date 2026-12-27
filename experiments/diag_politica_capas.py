"""Diagnóstico: ¿la vuelta que aprende daña Acrobot porque la red queda más segura de lo que hace desde temprano? (README 6.37)

  python experiments/diag_politica_capas.py mirar 12000-12005      política por ventanas, en Python: entropía, cambios de acto, rasgos
  python experiments/diag_politica_capas.py mover 12000-12019      intervención, en Rust: la misma red con otra temperatura

Lectura fijada antes de correr. La causa es la seguridad temprana si (1) la entropía de la vuelta es menor que la del default a la misma
tasa ya en los primeros 20 000 pasos, antes de que una de las dos haya llegado seguido, y (2) subir la temperatura de la vuelta hasta
igualarla recupera al menos la mitad de la distancia de llegadas. Si pasa (1) y no (2), la entropía acompaña y no causa.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_capas import SAL, _rango  # noqa: E402

BR = {"nada": {}, "nada@.1": {"eta": 0.1}, "vuelta@.1": {"retro": 0.0, "eta": 0.1}}


def mirar(sem, pasos=30000, vent=5000):
    from bioelastic.mundo import acrobot as AC
    from bioelastic.mundo.juegos import AgenteCerebro, vivir
    from bioelastic.mundo.pong import VERSIONES
    for s in sem:
        for b, k in BR.items():
            VERSIONES["diag"] = k
            ag = AgenteCerebro(AC.Interfaz, s, version="diag")
            red, L, orig, ant = ag.red, [], ag.red.actuar, [None]

            def actuar(sesgo, T, orig=orig, red=red, L=L, ant=ant):
                a = orig(sesgo, T)
                p = red.pi
                L.append((-(p * np.log(p + 1e-12)).sum(), ant[0] is not None and a != ant[0], T, np.abs(red.W_a.w @ red.phi).max(), red.h.mean(), *red.h))
                ant[0] = a
                return a
            red.actuar = actuar
            r = vivir(ag, AC.MundoAcrobot(AC.ConfigAcrobot(), s), pasos)
            M = np.array(L, float)
            ex = [e[1] for e in r["episodios"] if e[4]]
            print(s, f"{b:10s}", "llegadas por ventana", [sum(i * vent < t <= (i + 1) * vent for t in ex) for i in range(pasos // vent)], flush=True)
            for i in range(0, len(M), vent):
                w = M[i:i + vent]
                print(f"      {i // 1000:3d}k entropía {w[:, 0].mean():.3f} (máx {np.log(3):.2f}) cambia {w[:, 1].mean():.3f} T {w[:, 2].mean():.2f} "
                      f"preferencia {w[:, 3].mean():.2f} tasa ocultas {w[:, 4].mean():.2f} varían {w[:, 5:].std(0).mean():.3f}", flush=True)


def mover(sem):
    from bioelastic.mundo import nucleo
    out = {}
    for b, k, T in (("nada@.1", BR["nada@.1"], 0.5), ("vuelta@.1", BR["vuelta@.1"], 0.5), ("vuelta@.1", BR["vuelta@.1"], 1.0), ("vuelta@.1", BR["vuelta@.1"], 2.0)):
        R = []
        for s in sem:
            E = nucleo.vida("acrobot", s, 200000, cerebro={**k, "genes": {"temperatura": T}})["episodios"]
            R.append((float(np.mean([e[2] for e in E if e[1] > 160000])), int(sum(e[4] for e in E))))
        out[f"{b} T{T}"] = R
        print(f"{b} temperatura {T}: retorno al final {np.mean([x[0] for x in R]):.0f}, aprenden {sum(x[1] > 100 for x in R)} de {len(R)}", flush=True)
    (SAL / "diag_acrobot").mkdir(parents=True, exist_ok=True)
    (SAL / "diag_acrobot" / "temperatura.json").write_text(json.dumps(out))


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior("0.3.0")      # medido contra ese default (README 6.37)
    {"mirar": mirar, "mover": mover}[sys.argv[1]](_rango(sys.argv[2]))
