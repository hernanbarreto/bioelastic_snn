"""Breakout, segunda parte: qué arreglaría lo que falta. Diseño, semillas 151200 a 151399. Sigue a diag_breakout_por_que.py.

anticipa   ¿Qué tendrían que aprender a anticipar las ocultas para que se pueda elegir bien con una lectura lineal? Las ocultas (32 y 32, la regla del default) aprenden solo a
           anticipar, y nunca ven al programa; una lectura aparte, sobre la entrada y las ocultas, aprende de él. Lo que cambia es el blanco de la anticipación:
             direccion     la diagonal de la pelota en el paso siguiente: el símbolo de hoy
             proximo       todo lo que va a ver en el paso siguiente
             lejos         todo lo que va a ver, descontado (0.9 por paso), con su propia predicción como blanco
             consecuencia  lo que ve en el momento en que le pasa algo (rompe un ladrillo o pierde la pelota), enseñado al llegar a todos los pasos que llevaron ahí
premio     ¿Con buenas ocultas, el premio alcanza? La red entera de la 0.6.0, que elige y aprende como siempre, con las ocultas fijas: las que dejó la enseñanza del programa
           (enseñadas), o las de una vida (vida, el control de fijarlas). 200 000 pasos.

    python experiments/diag_breakout_arreglo.py anticipa blanco,... desde hasta [ancho] | premio enseñadas,vida desde hasta | leer
"""
from __future__ import annotations

import collections
import json
import sys
import time

import diag_breakout_por_que as P          # fija el entorno antes de importar NumPy  # noqa: I001
import numpy as np

BK, XE, SAL = P.BK, P.XE, P.SAL
PASOS = 300_000


def corteza(n_sal: int, ancho: int, s: int):
    return XE.RedTasas([BK.N_SENTIDOS, ancho, ancho, n_sal], "h3c", 0.1, 20_000 + s, salida="logodds", modos_eps=0.3, retro=0.0)


def lee(net, x):
    e = net.forward(x[None])
    return np.concatenate([3.0 * x / (np.linalg.norm(x) + 1e-9), e[1][0], e[2][0]]).astype(np.float32)


def anticipa(blanco: str, s: int, ancho: int) -> dict:
    net = corteza(4 if blanco == "direccion" else BK.N_SENTIDOS, ancho, s)
    lectura = XE.RedTasas([BK.N_SENTIDOS + 2 * ancho, 3], "h3c", 0.1, 30_000 + s, salida="logodds", modos_eps=0.3, retro=0.0)
    m, p, a, curva, camino, previo, t0 = P.mundo(s), BK.AgentePlanificadorVector(), -1, [], [], None, time.time()
    o = m.observar()
    for t in range(1, PASOS + 1):
        x = BK.codificar(o, a).astype(np.float32)
        if previo is not None:
            y = None
            if blanco == "direccion":
                if (q := BK.simbolo(o)) >= 0:
                    y = np.eye(4, dtype=np.float32)[q]
            elif blanco == "proximo":
                y = x
            elif blanco == "lejos":
                y = 0.1 * x + 0.9 * net.forward(x[None])[-1][0]
            if y is not None:
                net._plasticidad(net.forward(previo[None]), y[None].astype(np.float32), despierto=True)
        f = lee(net, x)
        a = int(lectura.train_batch(f[None], np.array([p.paso(o)]))[0])
        previo = x
        o = m.paso(a)
        if blanco == "consecuencia":
            camino.append(x)
            if o.ladrillos or o.perdida:
                q = o.antes if o.perdida else o
                y = BK.codificar(q._replace(nuevo=False), a).astype(np.float32)[None]
                for z in camino[-20:]:
                    net._plasticidad(net.forward(z[None]), y, despierto=True)
                camino.clear()
        elif o.perdida:
            previo = None                     # el saque que sigue no se puede anticipar
        if t % 100_000 == 0:
            curva.append({"pasos": t, **P.juega(lectura, lambda v: lee(net, v), s + 500, 30_000)})
            print("  ", blanco, ancho, s, {k: round(v, 3) for k, v in curva[-1].items()}, f"{time.time() - t0:.0f} s", flush=True)
    return {"blanco": blanco, "ancho": ancho, "semilla": s, "curva": curva}


def ocultas(que: str, s: int):
    if que == "vida":
        e = P.nucleo.vida("breakout", s, P.VIDA, estado=True)["estado"]
        return [np.array(w, np.float32).reshape(32, -1) for w in e["W"][:2]], [np.array(b, np.float32) for b in e["b"][:2]]
    net, m, p, a = corteza(3, 32, s), P.mundo(s), BK.AgentePlanificadorVector(), -1
    o = m.observar()
    for _ in range(PASOS):
        a = int(net.train_batch(BK.codificar(o, a).astype(np.float32)[None], np.array([p.paso(o)]))[0])
        o = m.paso(a)
    return net.W[1:3], net.b[1:3]


def premio(que: str, s: int) -> dict:
    from bioelastic.mundo.juegos import AgenteCerebro
    W, b = ocultas(que, s)
    ag, m = AgenteCerebro(BK.Interfaz, s), P.mundo(s + 700)
    red = ag.red.red
    red.eta = 0.0
    for l in (1, 2):
        red.W[l][...], red.b[l][...] = W[l - 1], b[l - 1]
    o, T, t0 = m.observar(), 200_000, time.time()
    for t in range(1, T + 1):
        o = m.paso(ag.paso(o), ag.spikes, ag.sinapsis)
        if t % 50_000 == 0:
            r = float(np.mean([e[2] for e in m.episodios if e[1] > t - 50_000]))
            print("  ", "premio", que, s, t, round(r, 2), f"{time.time() - t0:.0f} s", flush=True)
    fijas = all(np.array_equal(red.W[l], W[l - 1]) for l in (1, 2))
    return {"ocultas": que, "semilla": s, "siguen_fijas": bool(fijas), "curva": [float(np.mean([e[2] for e in m.episodios if t - 50_000 < e[1] <= t])) for t in range(50_000, T + 1, 50_000)]}


def leer() -> None:
    V = collections.defaultdict(list)
    for f in sorted((SAL / "anticipa").glob("*.json")):
        r = json.loads(f.read_text())
        V[r["blanco"], r["ancho"]].append(r["curva"][-1])
    for k, q in V.items():
        print(f"  las ocultas anticipan {k[0]:13s} {k[1]:4d}  n{len(q)}: ladrillos {np.mean([x['ladrillos'] for x in q]):.1f} {[round(x['ladrillos'], 1) for x in q]}, coincide {np.mean([x['imita'] for x in q]):.3f}, al moverse {np.mean([x['imita_al_moverse'] for x in q]):.3f}")
    V = collections.defaultdict(list)
    for f in sorted((SAL / "premio").glob("*.json")):
        r = json.loads(f.read_text())
        V[r["ocultas"]].append(r["curva"])
    for k, q in V.items():
        print(f"  premio con las ocultas de {k:10s} n{len(q)}: por cada 50 000 pasos {np.round(np.mean(q, 0), 1)}; final {[round(c[-1], 1) for c in q]}")


if __name__ == "__main__":
    q = sys.argv[1]
    if q == "leer":
        leer()
    else:
        a, b, *resto = map(int, sys.argv[3:])
        ancho = resto[0] if resto else 32
        for s in range(a, b):
            for x in sys.argv[2].split(","):
                f = SAL / q / (f"{x}_{ancho}_s{s}.json" if q == "anticipa" else f"{x}_s{s}.json")
                if f.exists():
                    continue
                r = anticipa(x, s, ancho) if q == "anticipa" else premio(x, s)
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps(r))
