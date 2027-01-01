"""Breakout: ¿hace falta un crítico o alcanza con mirar adelante? Techos sin red, con las reglas verdaderas y los actos pegajosos del juego.

  mira d     mira d pasos: si algún acto pierde la pelota sin remedio y otro no, elige ese otro; si no, «quieto» se queda y «sigue» va a la columna de la pelota
  riesgo d   lo mismo, contando que el juego repite el acto anterior una de cada diez veces
  no pierde  va siempre a donde va a caer; no le importa qué rompe
  apunta     además elige con qué borde pegarle: simula los dos rebotes hasta la próxima caída y toma el que rompe más por paso, si después llega
    python experiments/techos_breakout.py [pasos] [semillas]
"""
import json
import sys

import diag_breakout_por_que as P
import numpy as np

EX, EY, VU = (1, 0, 3, 2), (3, 2, 1, 0), (2, 3, 0, 1)


class J:
    """El estado del juego y un paso (las mismas reglas que nucleo/tasas/src/mundos/breakout.rs)."""
    __slots__ = ("x", "y", "d", "p", "m", "toco")

    def __init__(s, x, y, d, p, m, toco):
        s.x, s.y, s.d, s.p, s.m, s.toco = x, y, d, p, m, toco

    def copia(s):
        return J(s.x, s.y, s.d, s.p, s.m.copy(), s.toco)

    def paso(s, a):
        """(rompió, perdió, le pegó)."""
        s.p = min(9, max(0, s.p + a - 1))
        x, y = s.x + (-1 if s.d in (0, 3) else 1), s.y + (-1 if s.d < 2 else 1)
        r = fin = golpe = toca = False
        if x < 0 or x > 9:
            x, s.d = min(9, max(0, x)), EX[s.d]
        if y < 0:
            y, s.d = 0, EY[s.d]
        elif s.m[y, x]:
            toca = True
            if not s.toco:
                r, s.toco, s.m[y, x], y, s.d = True, True, False, s.y, EY[s.d]
        elif y == 9:
            if not s.m.any():
                s.m[1:4] = True
            if s.x == s.p:
                s.d, y, golpe = EY[s.d], s.y, True
            elif x == s.p:
                s.d, y, golpe = VU[s.d], s.y, True
            else:
                fin = True
        if not toca:
            s.toco = False
        s.x, s.y = x, y
        return r, fin, golpe


def de(m):
    g = m.env.env
    return J(g.ball_x, g.ball_y, g.ball_dir, g.pos, g.brick_map.astype(bool).copy(), bool(g.strike))


def caida(j):
    """El estado justo antes de tocar el piso, los pasos que faltan y cuánto rompe en el camino."""
    q, r = j.copia(), 0
    for k in range(1, 400):
        if q.y == 8 and q.d >= 2 and not q.m[9].any():
            return q, k, r
        r += q.paso(1)[0]
    return q, 400, r


def quedan(j, q, k):
    """Columnas de la paleta con que le pega."""
    x = q.x + (-1 if q.d == 3 else 1)
    return [(q.x, 0)] + ([(x, 1)] if 0 <= x <= 9 else [(q.x, 0)])


def mira(j, d, sigue):
    q, k, _ = caida(j)
    cs = {c for c, _ in quedan(j, q, k)}
    if k <= d:
        falta = [min(abs(min(9, max(0, j.p + a - 1)) - c) for c in cs) - (k - 1) for a in range(3)]
        salva = [a for a in range(3) if falta[a] <= 0]
        if 0 < len(salva) < 3:
            return 1 if 1 in salva else min(salva, key=lambda a: falta[a])
    return 1 + int(np.sign(j.x - j.p)) if sigue else 1


def riesgo(j, d, ultimo, sigue):
    """Lo mismo, contando que una de cada diez veces el juego repite el acto anterior: elige el acto con menos probabilidad de perderla en d pasos."""
    q, k, _ = caida(j)
    nada = 1 + int(np.sign(j.x - j.p)) if sigue else 1
    if k > d:
        return nada
    cs = {c for c, _ in quedan(j, q, k)}
    V = np.array([[0.0 if c in cs else 1.0] * 3 for c in range(10)])                  # columna de la paleta, último acto
    for i in range(k):
        va = [np.minimum(9, np.maximum(0, np.arange(10) + a - 1)) for a in range(3)]
        hace = np.stack([V[va[a], a] for a in range(3)], 1)                            # columna, acto que de verdad se hace
        Q = np.stack([0.9 * hace[:, [a]] + 0.1 * hace for a in range(3)], 2)          # columna, último, acto elegido
        V = Q.min(2)
    v = Q[j.p, ultimo]
    return nada if v[nada] <= v.min() + 1e-12 else int(v.argmin())


def no_pierde(j):
    return 1 + int(np.sign(caida(j)[0].x - j.p))


def apunta(j):
    q, k, r0 = caida(j)
    mejor, va = None, q.x
    for c, _ in quedan(j, q, k):
        if abs(c - j.p) > k:
            continue
        z = q.copia()
        z.p = c
        if z.paso(1)[1]:
            continue
        w, n, r = caida(z)
        sobra = n - abs(w.x - c)
        v = (sobra >= 2, r / n, sobra)
        if mejor is None or v > mejor:
            mejor, va = v, c
    return 1 + int(np.sign(va - j.p))


def juega(f, s, T, con_ultimo=False):
    m = P.mundo(s)
    m.observar()
    for _ in range(T):
        m.paso(f(de(m), {"l": 0, "n": 1, "r": 2}[m.env.env.action_map[m.env.last_action]]) if con_ultimo else f(de(m)))
    E = m.episodios
    todos = sum(e[2] for e in E) + m._ep[2]
    return {"por_pelota": todos / max(1, len(E)), "pelotas_mil": 1000 * len(E) / T, "ladrillos_mil": 1000 * todos / T}


if __name__ == "__main__":
    T, n = (int(x) for x in (sys.argv[1:3] + ["30000", "4"])[:2]) if len(sys.argv) > 2 else (30_000, 4)
    # el simulador contra MinAtar, con actos al azar y sin actos pegajosos en la cuenta: se repite el acto que de verdad hizo
    r, m, malos = np.random.default_rng(0), P.mundo(1), 0
    m.observar()
    for _ in range(5000):
        j = de(m)
        m.paso(int(r.integers(3)))
        a = {"l": 0, "n": 1, "r": 2}[m.env.env.action_map[m.env.last_action]]
        x = j.paso(a)
        g = m.env.env
        malos += bool(x[1]) != (m._obs.fin) or (not x[1] and (j.x, j.y, j.d, j.p) != (g.ball_x, g.ball_y, g.ball_dir, g.pos)) or (not x[1] and not np.array_equal(j.m, g.brick_map.astype(bool)))
    print("pasos distintos de MinAtar:", malos, "de 5000", flush=True)
    out = {}
    for nom, f in [(f"mira {d}, {'sigue' if s else 'quieto'}", lambda j, d=d, s=s: mira(j, d, s)) for s in (False, True) for d in (0, 3, 8)] + [
            (f"riesgo {d}, {'sigue' if s else 'quieto'}", lambda j, u, d=d, s=s: riesgo(j, d, u, s)) for s in (False, True) for d in (1, 2, 3, 5, 8, 12)] + [("no pierde", no_pierde), ("apunta", apunta)]:
        R = [juega(f, 930_000 + i, T, nom.startswith("riesgo")) for i in range(n)]
        out[nom] = {k: float(np.mean([q[k] for q in R])) for k in R[0]}
        print(f"{nom:18s} ladrillos por pelota {out[nom]['por_pelota']:7.1f} (de {min(q['por_pelota'] for q in R):.0f} a {max(q['por_pelota'] for q in R):.0f}) | pelotas perdidas por mil {out[nom]['pelotas_mil']:5.2f} | ladrillos por mil pasos {out[nom]['ladrillos_mil']:5.1f}", flush=True)
    (P.RAIZ / "results" / "diag" / "breakout07" / "techos.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
