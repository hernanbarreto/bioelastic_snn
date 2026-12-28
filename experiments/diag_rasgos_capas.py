"""Diagnóstico: ¿la vuelta que aprende daña Acrobot porque las ocultas cambian más y el actor o el crítico, que las leen, pierden lo aprendido
de las primeras llegadas? (README 6.37; antecedente en 6.34)

  python experiments/diag_rasgos_capas.py mover 12000-12019      en Rust: sin que el crítico, o el actor, lea las ocultas
  python experiments/diag_rasgos_capas.py mirar 12000-12003      en Python: cuánto cambian las ocultas y el valor de la primera llegada

Lectura fijada antes de correr. Es la causa si, sin exploración, la vuelta con el crítico o el actor leyendo solo la entrada recupera al menos
la mitad de la distancia en vidas que aprenden (más de 100 llegadas) entre la vuelta y el default a la misma tasa. La medida de cambio acompaña:
debería dar más cambio de las ocultas y menos valor conservado con la vuelta.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_capas import SAL, _rango  # noqa: E402

N, V = {"eta": 0.1}, {"eta": 0.1, "retro": 0.0}


def mover(sem):
    from bioelastic.mundo import nucleo
    d = SAL / "diag_acrobot"
    d.mkdir(parents=True, exist_ok=True)
    for b, k in (("vuelta sin rasgos en el crítico", {**V, "sin": ("rasgos_critico",)}), ("vuelta sin rasgos en el actor", {**V, "sin": ("rasgos_actor",)}),
                 ("vuelta sin rasgos en ninguno", {**V, "sin": ("rasgos_actor", "rasgos_critico")}), ("nada sin rasgos en el crítico", {**N, "sin": ("rasgos_critico",)}),
                 ("nada sin rasgos en el actor", {**N, "sin": ("rasgos_actor",)})):
        R = []
        for s in sem:
            E = nucleo.vida("acrobot", s, 200000, cerebro=dict(k))["episodios"]
            R.append((float(np.mean([e[2] for e in E if e[1] > 160000])), int(sum(e[4] for e in E))))
        (d / f"{b.replace(' ', '_')}.json").write_text(json.dumps(R))
        print(f"{b}: retorno al final {np.mean([x[0] for x in R]):.0f}, aprenden {sum(x[1] > 100 for x in R)} de {len(R)}", flush=True)


def mirar(sem, pasos=40000):
    from bioelastic.mundo import acrobot as AC
    from bioelastic.mundo.juegos import AgenteCerebro, vivir
    from bioelastic.mundo.pong import VERSIONES
    for s in sem:
        for b, k in (("nada@.1", N), ("vuelta@.1", V)):
            VERSIONES["diag"] = k
            ag = AgenteCerebro(AC.Interfaz, s, version="diag")
            red, X, prob, cam, ref, t, orig = ag.red, [], [None], [], [None], [0], ag.red.percibir

            def valor(xs):
                h = np.array([np.concatenate(red.red.forward(np.clip(x[red.sentidos], 0, 1).astype(np.float32))[1:red.red.L]) for x in xs], float)
                e = np.array([3.0 * x / (np.linalg.norm(x) + 1e-9) for x in xs])
                return h, np.concatenate([e, red.escala_rasgos * h], 1)

            def percibir(x, ctx):
                r = orig(x, ctx)
                t[0] += 1
                X.append(np.array(x, float))
                if len(X) > 60:
                    X.pop(0)
                if t[0] == 2000:
                    prob[0] = list(X)
                if prob[0] is not None and t[0] % 1000 == 0:
                    h = valor(prob[0])[0]
                    if ref[0] is not None:
                        cam.append(float(np.linalg.norm(h - ref[0]) / np.linalg.norm(ref[0])))
                    ref[0] = h
                return r
            red.percibir = percibir
            mundo, guarda, serie = AC.MundoAcrobot(AC.ConfigAcrobot(), s), [], []
            previo = ag.paso

            def paso(o):
                a = previo(o)
                if not guarda and o.fin:
                    guarda.extend(X[-31:-1])
                if guarda and t[0] % 1000 == 0:
                    ph = valor(guarda)[1]
                    pr = ph @ red.W_a.w.T
                    serie.append((t[0], float((ph @ red.w_c.w[0]).mean()), float(np.ptp(pr, axis=1).mean())))
                return a
            ag.paso = paso
            r = vivir(ag, mundo, pasos)
            ll = [e[1] for e in r["episodios"] if e[4]]
            print(s, f"{b:10s} llegadas {len(ll)} primera {ll[:1]} cambio de las ocultas cada 1 000 pasos: "
                  f"{[round(float(np.mean(cam[i:i + 8])), 3) for i in range(0, len(cam), 8)]}", flush=True)
            print("    valor medio y preferencia en los 30 pasos previos a la primera llegada:", [(a, round(v, 3), round(q, 3)) for a, v, q in serie[::4]], flush=True)


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior("0.3.0")      # medido contra ese default (README 6.37)
    {"mirar": mirar, "mover": mover}[sys.argv[1]](_rango(sys.argv[2]))
