"""¿Por qué la red no domina Breakout? Diseño, no confirmación: semillas 151000 a 151999, sin decidir nada que entre a la red.

La red elige con una lectura lineal de lo que ve y de sus dos ocultas (W_a phi), y las ocultas solo aprenden a anticipar la dirección de la pelota. Dominar pide saber
en qué columna va a caer, con los rebotes en el medio. Tres respuestas posibles, y qué las separa:

  no le cabe        ni enseñada, la misma red (dos ocultas de 32) imita al programa que ve lo mismo que ella
  no lo representa  enseñada entera sí, pero una lectura enseñada sobre las ocultas que dejó su vida no: lo que falta es que las ocultas aprendan de jugar
  no lo encuentra   la lectura enseñada sobre esas mismas ocultas alcanza: lo que falta es el crédito, no la representación

ensena    el alumno juega y en cada paso aprende el acto que el programa haría ahí (breakout.AgentePlanificadorVector, sin memoria). La regla es la de la corteza del default:
          ráfagas en valor esperado, salida en log-odds, velocidad por modo, vuelta que aprende, tasa 0.1, de a un paso. Cada 100 000 pasos se congela y juega 30 000
          eligiendo lo mejor: ladrillos por pelota perdida, y cuánto coincide con el programa.
pierde    una vida de 400 000 pasos y su copia congelada, eligiendo lo mejor, 60 000 pasos. Cada llegada de la pelota: cuál fue el último rebote, cuántos actos quedaban
          desde ahí, y si alcanzaban. Perdida: no alcanzaban ni con actos perfectos; alcanzaban sin los actos pegajosos; o alcanzaban y no fue.

    python experiments/diag_breakout_por_que.py ensena brazo[,brazo] desde hasta [pasos] | pierde desde hasta | leer
"""
from __future__ import annotations

import collections
import json
import os
import sys
import time
from pathlib import Path

os.environ.update(OPENBLAS_CORETYPE="Haswell", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", BIOELASTIC_NUCLEO="1")
import numpy as np  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RAIZ), str(RAIZ / "experiments")]
import exp_externo as XE  # noqa: E402
from bioelastic.mundo import breakout as BK  # noqa: E402
from bioelastic.mundo import nucleo  # noqa: E402

SAL = RAIZ / "results" / "diag" / "breakout"
OCULTAS = {"sin ocultas": (), "32-32": (32, 32), "128-128": (128, 128), "32-32-32": (32, 32, 32), "128-128-128": (128, 128, 128), "ocultas de su vida": None, "ocultas al nacer": None}
VIDA = 400_000


def mundo(s: int):
    return BK.MundoBreakout(BK.ConfigBreakout(), s)


def rasgos(s: int, nace: bool):
    """Lo que lee el que elige: la entrada normalizada y las dos ocultas, como quedaron tras una vida, o al nacer."""
    e = nucleo.vida("breakout", s, 1 if nace else VIDA, estado=True)["estado"]
    W, b = [np.array(w, np.float32) for w in e["W"][:2]], [np.array(x, np.float32) for x in e["b"][:2]]
    W = [W[0].reshape(32, -1), W[1].reshape(32, 32)]

    def f(x):
        h, H = x, []
        for w, c in zip(W, b):
            h = 1.0 / (1.0 + np.exp(-(4.0 * (w @ h + c) - 2.0)))
            H.append(h)
        return np.concatenate([3.0 * x / (np.linalg.norm(x) + 1e-9), *H]).astype(np.float32)
    return f, BK.N_SENTIDOS + 64


def juega(net, ver, s: int, pasos: int) -> dict:
    m, p, a = mundo(s), BK.AgentePlanificadorVector(), -1
    o, rotos, perdidas, igual, mueve, igual_mueve = m.observar(), 0, 0, 0, 0, 0
    for _ in range(pasos):
        q = p.paso(o)
        a = q if net is None else int(np.argmax(net.forward(ver(BK.codificar(o, a).astype(np.float32))[None])[-1][0]))
        igual, mueve, igual_mueve = igual + (a == q), mueve + (q != 1), igual_mueve + (q != 1 and a == q)
        o = m.paso(a)
        rotos, perdidas = rotos + o.ladrillos, perdidas + o.perdida
    return {"ladrillos": rotos / max(1, perdidas), "perdidas": perdidas, "imita": igual / pasos, "imita_al_moverse": igual_mueve / max(1, mueve)}


def ensena(brazo: str, s: int, pasos: int) -> dict:
    ver, n = (lambda x: x), BK.N_SENTIDOS
    if brazo.startswith("ocultas"):
        ver, n = rasgos(s, brazo.endswith("nacer"))
    net = XE.RedTasas([n, *(OCULTAS[brazo] or ()), 3], "h3c", 0.1, 20_000 + s, salida="logodds", modos_eps=0.3, retro=0.0)
    m, p, a, curva, t0 = mundo(s), BK.AgentePlanificadorVector(), -1, [], time.time()
    o = m.observar()
    for t in range(1, pasos + 1):
        x = ver(BK.codificar(o, a).astype(np.float32))[None]
        a = int(net.train_batch(x, np.array([p.paso(o)]))[0])
        o = m.paso(a)
        if t % 100_000 == 0:
            curva.append({"pasos": t, **juega(net, ver, s + 500, 30_000)})
            print("  ", brazo, s, {k: round(v, 3) for k, v in curva[-1].items()}, f"{time.time() - t0:.0f} s", flush=True)
    return {"brazo": brazo, "semilla": s, "curva": curva}


def llegadas(s: int, actos: list[int], pasos_vida_semilla: int) -> list[dict]:
    """Cada vez que la pelota llega a la paleta: último rebote, actos que quedaban, si alcanzaban, y qué pasó."""
    m, p = mundo(pasos_vida_semilla), BK.AgentePlanificadorVector()
    o, out, tramo, rebote = m.observar(), [], [], "saque"
    for quiso in actos:
        g = m.env.env
        antes = (int(g.ball_x), int(g.ball_y), int(g.ball_dir), int(g.pos))
        prog = p.paso(o)
        o = m.paso(quiso)
        tramo.append((antes, quiso, prog))
        x, y, d, _ = antes
        nx = min(9, max(0, x + (-1 if d in (0, 3) else 1)))
        if y == 8 and d in (2, 3):                                   # llegó: se atrapa debajo de donde estaba o de donde cae
            q0 = tramo[0][0][3]
            falta, n = min(abs(q0 - x), abs(q0 - nx)), len(tramo)
            limpio = q0
            for _, w, _ in tramo:
                limpio = min(9, max(0, limpio + w - 1))
            out.append({"rebote": rebote, "actos": n, "falta": falta, "perdida": bool(o.perdida), "alcanzaba": falta <= n, "limpio": limpio in (x, nx), "como_el_programa": float(np.mean([w == r for _, w, r in tramo]))})
            tramo, rebote = [], "saque" if o.perdida else "paleta"
            continue
        d2 = int(m.env.env.ball_dir)
        if d2 != d:                                                  # rebotó: desde acá se cuenta de nuevo
            pared = not 0 <= x + (-1 if d in (0, 3) else 1) <= 9
            rebote, tramo = "ladrillo" if o.ladrillos else "pared" if pared else "techo", []
    return out


def pierde(s: int) -> dict:
    r = nucleo.vida("breakout", s, VIDA, examen=60_000, registrar=True)
    E = r["episodios"]
    out = {"semilla": s, "vida_final": float(np.mean([e[2] for e in E if e[1] > VIDA - 50_000]))}
    for como in ("mejor", "azar"):
        x = r["examen"][como]
        L = llegadas(s, x["actos"], s + 500_000)
        assert sum(q["perdida"] for q in L) == len(x["episodios"]), "la partida repetida no es la del examen"
        out[como] = {"ladrillos": float(np.mean([e[2] for e in x["episodios"]])), "llegadas": L}
    return out


def leer() -> None:
    V = collections.defaultdict(lambda: collections.defaultdict(list))
    for f in sorted((SAL / "ensena").glob("*.json")):
        r = json.loads(f.read_text())
        for c in r["curva"]:
            V[r["brazo"]][c["pasos"]].append(c)
    print("enseñada: ladrillos por pelota perdida, coincide con el programa, coincide cuando el programa se mueve")
    for b, C in V.items():
        print(f"  {b:20s}", " | ".join(f"{t // 1000}k n{len(q)}: {np.mean([x['ladrillos'] for x in q]):.1f} {np.mean([x['imita'] for x in q]):.3f} {np.mean([x['imita_al_moverse'] for x in q]):.3f}" for t, q in C.items()))
    R = [json.loads(f.read_text()) for f in sorted((SAL / "pierde").glob("*.json"))]
    for como in ("mejor", "azar") if R else ():
        L = [q for r in R for q in r[como]["llegadas"]]
        P = [q for q in L if q["perdida"]]
        print(f"\ncongelada, eligiendo {'lo mejor' if como == 'mejor' else 'con su azar'}: {len(R)} vidas, ladrillos {np.mean([r[como]['ladrillos'] for r in R]):.1f}; {len(P)} perdidas de {len(L)} llegadas")
        for n in ("ladrillo", "pared", "techo", "paleta", "saque"):
            q, w = [x for x in L if x["rebote"] == n], [x for x in P if x["rebote"] == n]
            if q:
                no, peg = sum(not x["alcanzaba"] for x in w), sum(x["alcanzaba"] and x["limpio"] for x in w)
                print(f"  último rebote {n:9s} llegadas {len(q):6d}, pierde {len(w) / len(q):.3f}; de las perdidas {len(w) / len(P):.3f}: ya no alcanzaba {no / len(P):.3f}, por el acto pegajoso {peg / len(P):.3f}, alcanzaba y no fue {(len(w) - no - peg) / len(P):.3f}")


if __name__ == "__main__":
    q = sys.argv[1]
    if q == "leer":
        leer()
    else:
        brazos = sys.argv[2].split(",") if q == "ensena" else [""]
        a, b, *resto = map(int, sys.argv[3 if q == "ensena" else 2:])
        for s in range(a, b):
            for x in brazos:
                f = SAL / q / f"{x.replace(' ', '_') + '_' if x else ''}s{s}.json"
                if f.exists():
                    continue
                r = ensena(x, s, resto[0] if resto else 400_000) if q == "ensena" else pierde(s)
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps(r))
