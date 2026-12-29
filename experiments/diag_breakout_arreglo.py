"""Breakout, segunda parte: qué arreglaría lo que falta. Diseño, semillas 151200 a 151399. Sigue a diag_breakout_por_que.py.

Los blancos salen de lo que la red vive: sus sentidos y su energía («le pasa algo» es que cobró o perdió). Dos mundos: Breakout y buscar en dos dimensiones.

anticipa   ¿Qué tendrían que aprender a anticipar las ocultas para que se pueda elegir bien con una lectura lineal? Las ocultas (32 y 32, la regla del default) aprenden solo a
           anticipar, y nunca ven al programa; una lectura aparte, sobre la entrada y las ocultas, aprende de él. Lo que cambia es el blanco de la anticipación:
             direccion     la diagonal de la pelota en el paso siguiente: el símbolo de hoy
             proximo       todo lo que va a ver en el paso siguiente
             lejos         todo lo que va a ver, descontado (0.9 por paso), con su propia predicción como blanco
             consecuencia  lo que ve en el momento en que le pasa algo (rompe un ladrillo o pierde la pelota), enseñado al llegar a todos los pasos que llevaron ahí
premio     ¿Con buenas ocultas, el premio alcanza? La red entera de la 0.6.0, que elige y aprende como siempre, con las ocultas fijas: las que dejó la enseñanza del programa
           (enseñadas), o las de una vida (vida, el control de fijarlas). 200 000 pasos. ideal: la red de siempre, que además ve dónde va a caer la pelota; si
           ni así, lo que falta es el crédito. Es solo diagnóstico: eso no se le puede dictar.

    python experiments/diag_breakout_arreglo.py anticipa blanco,... desde hasta [ancho]    (o anticipa:buscar) | premio enseñadas,vida desde hasta | leer
"""
from __future__ import annotations

import collections
import json
import sys
import time

import diag_breakout_por_que as P          # fija el entorno antes de importar NumPy  # noqa: I001
import numpy as np
from bioelastic.mundo import buscar as BU

BK, XE, SAL = P.BK, P.XE, P.SAL
PASOS = 300_000


class Breakout:
    n, actos = BK.N_SENTIDOS, 3
    nuevo, codifica, simbolo = staticmethod(P.mundo), staticmethod(BK.codificar), staticmethod(BK.simbolo)

    @staticmethod
    def programa(m):
        return BK.AgentePlanificadorVector().paso

    @staticmethod
    def paso(m, a):
        """(lo que ve, si le pasó algo, lo que vio al pasarle, si terminó)."""
        o = m.paso(a)
        return o, bool(o.ladrillos or o.perdida), (o.antes if o.perdida else o)._replace(nuevo=False), bool(o.perdida)

    @staticmethod
    def juega(net, ver, s):
        return P.juega(net, ver, s, 30_000)


class Buscar:
    n, actos = BU.Interfaz.N_SENTIDOS, 5
    nuevo, codifica = staticmethod(BU.MundoBuscar), staticmethod(BU.Interfaz.codificar)
    simbolo = staticmethod(lambda o: -1)           # este mundo no da ningún símbolo: hoy las ocultas no aprenden nada en él

    @staticmethod
    def programa(m):
        return lambda o: m.control()

    @staticmethod
    def paso(m, a):
        fin, E, otro = m.k + 1 >= m.largo, None, m._nuevo
        if fin:                                    # cobra al terminar: lo que ve ahí, antes de empezar de nuevo
            def _nuevo():
                nonlocal E
                E = m.observar()
                otro()
            m._nuevo = _nuevo
        o = m.paso(a)
        m._nuevo = otro
        return o, fin, E or o, fin

    @staticmethod
    def juega(net, ver, s):
        m, a, igual = BU.MundoBuscar(s), -1, 0
        o = m.observar()
        for _ in range(30_000):
            q = m.control()
            a = int(np.argmax(net.forward(ver(BU.Interfaz.codificar(o, a).astype(np.float32))[None])[-1][0]))
            igual += a == q
            o = m.paso(a)
        return {"acierto": float(np.mean([x for _, x in m.intentos])), "imita": igual / 30_000}


MUNDOS = {"breakout": Breakout, "buscar": Buscar}


def red(tam, s: int):
    return XE.RedTasas(list(tam), "h3c", 0.1, s, salida="logodds", modos_eps=0.3, retro=0.0)


def corteza(n_sal: int, ancho: int, s: int):
    return red((BK.N_SENTIDOS, ancho, ancho, n_sal), 20_000 + s)


def lee(net, x):
    e = net.forward(x[None])
    return np.concatenate([3.0 * x / (np.linalg.norm(x) + 1e-9), e[1][0], e[2][0]]).astype(np.float32)


def anticipa(blanco: str, s: int, ancho: int, mundo: str = "breakout") -> dict:
    """blanco: qué anticipan las ocultas. Dos controles, sin anticipar nada: «sin ocultas», solo la lectura de la entrada, y «enseñada», la red entera."""
    J = MUNDOS[mundo]
    sola = {"sin ocultas": (J.n, J.actos), "enseñada": (J.n, ancho, ancho, J.actos)}.get(blanco)
    net = None if sola else red((J.n, ancho, ancho, 4 if blanco == "direccion" else J.n), 20_000 + s)
    lectura = red(sola or (J.n + 2 * ancho, J.actos), 30_000 + s)
    ver = (lambda v: v) if sola else (lambda v: lee(net, v))
    aprende = lambda z, y: net._plasticidad(net.forward(z[None]), y[None].astype(np.float32), despierto=True)  # noqa: E731
    m, a, curva, camino, previo, t0 = J.nuevo(s), -1, [], [], None, time.time()
    o, p = m.observar(), J.programa(m)
    for t in range(1, PASOS + 1):
        x = J.codifica(o, a).astype(np.float32)
        if net is not None and previo is not None:
            if blanco == "direccion":
                if (q := J.simbolo(o)) >= 0:
                    aprende(previo, np.eye(4)[q])
            elif blanco == "proximo":
                aprende(previo, x)
            elif blanco == "lejos":
                aprende(previo, 0.1 * x + 0.9 * net.forward(x[None])[-1][0])
        a = int(lectura.train_batch(ver(x)[None], np.array([p(o)]))[0])
        previo = x
        o, algo, visto, fin = J.paso(m, a)
        if blanco == "consecuencia":
            camino.append(x)
            if algo:
                y = J.codifica(visto, a)
                for z in camino[-20:]:
                    aprende(z, y)
                camino.clear()
        elif fin:
            previo = None                     # el saque que sigue no se puede anticipar
        if t % 100_000 == 0:
            curva.append({"pasos": t, **J.juega(lectura, ver, s + 500)})
            print("  ", mundo, blanco, ancho, s, {k: round(v, 3) for k, v in curva[-1].items()}, f"{time.time() - t0:.0f} s", flush=True)
    return {"mundo": mundo, "blanco": blanco, "ancho": ancho, "semilla": s, "curva": curva}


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


class Ideal(BK.Interfaz):
    """Solo diagnóstico: además de lo suyo, ve a cuántas columnas de la paleta va a caer la pelota, como lo calcula el programa."""
    N_SENTIDOS = BK.N_SENTIDOS + 19

    @staticmethod
    def codificar(o, previa):
        muro, z = np.zeros((10, 10)), np.zeros(19)
        for k, n in enumerate(o.columnas):
            muro[1:1 + int(n), k] = 1
        z[BK.columna_llegada(o.bx, o.by, BK.direccion_sin_memoria(o), muro) - o.pos + 9] = 1.0
        return np.concatenate([BK.codificar(o, previa), z])


def premio(que: str, s: int) -> dict:
    from bioelastic.mundo.juegos import AgenteCerebro
    if que == "ideal":
        ag, m, T, t0 = AgenteCerebro(Ideal, s), P.mundo(s + 700), 200_000, time.time()
        o = m.observar()
        for t in range(1, T + 1):
            o = m.paso(ag.paso(o), ag.spikes, ag.sinapsis)
            if t % 50_000 == 0:
                print("  ", "premio", que, s, t, round(float(np.mean([e[2] for e in m.episodios if e[1] > t - 50_000])), 2), f"{time.time() - t0:.0f} s", flush=True)
        return {"ocultas": que, "semilla": s, "curva": [float(np.mean([e[2] for e in m.episodios if t - 50_000 < e[1] <= t])) for t in range(50_000, T + 1, 50_000)]}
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
        V[r.get("mundo", "breakout"), r["blanco"], r["ancho"]].append(r["curva"][-1])
    for k, q in sorted(V.items()):
        que = "ladrillos" if k[0] == "breakout" else "acierto"
        print(f"  {k[0]:8s} {k[1]:13s} {k[2]:4d}  n{len(q)}: {que} {np.mean([x[que] for x in q]):.3g} {[round(x[que], 2) for x in q]}, coincide {np.mean([x['imita'] for x in q]):.3f}")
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
        ancho, mundo = resto[0] if resto else 32, sys.argv[1].partition(":")[2] or "breakout"          # anticipa:buscar
        q = q.partition(":")[0]
        for s in range(a, b):
            for x in sys.argv[2].split(","):
                f = SAL / q / (("" if mundo == "breakout" else mundo + "_") + f"{x.replace(' ', '_')}_{ancho}_s{s}.json" if q == "anticipa" else f"{x}_s{s}.json")
                if f.exists():
                    continue
                r = anticipa(x, s, ancho, mundo) if q == "anticipa" else premio(x, s)
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps(r))
