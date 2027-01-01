"""Pac-Man chico: ¿y si antes de elegir mirara qué pasa después de cada acto? Lo mejor que podría dar: el paso siguiente lo calculan las reglas del juego, y lo que
vale quedar ahí lo dice el crítico de la propia red, congelado al final de su vida. No es una solución: dice si con lo que ya espera le alcanzaría.

    python experiments/diag_pacman_adelante.py condición pasos semilla [pasos de juego]        # la condición, sin marco: el crítico sale entero de los pesos guardados
"""
from __future__ import annotations

import json
import sys

import diag_pacman as D          # fija el entorno antes de importar NumPy  # noqa: I001
import numpy as np

from bioelastic.mundo.cerebro import _RedH3c  # noqa: E402

P = D.P
ATRAPADA, COME, GAMMA = -0.95, 0.39, 0.97        # lo que siente en cada caso con la reserva casi llena, medido en las vidas del piloto


def jugar(c: str, T: int, s: int, pasos: int, hondo: int, ciego: bool = False, otra: int = 549_500) -> dict:
    """hondo: cuántos pasos mira. ciego: lo mismo, pero lo que vale quedar en cada lugar es 0."""
    z = np.load(D.CRUDO / f"{c.replace(' ', '-')}_{T // 1000}k_{s}.npz")
    d, it = json.loads(str(z["red"])), P.Interfaz(P.J1)
    red = _RedH3c([it.N_SENTIDOS, 32, 32, 4], 0.1, 0, salida="logodds")
    for k in (1, 2, 3):
        red.W[k][...] = np.array(d["W"][k - 1]).reshape(red.W[k].shape)
        red.b[k][...] = d["b"][k - 1]
    w = z["w_c"].astype(float)
    m = P.MundoPacman(P.J1, otra)
    pl, L, rng = P.Planifica(m), m.lab, np.random.default_rng(0)
    memo: dict = {}

    def espera(b, q, v, bol, a) -> float:
        """Lo que espera la red con el cuerpo en b y el otro en q."""
        if ciego:
            return 0.0
        k = (b, q, v, bol, a)
        if k not in memo:
            m2.cuerpo, m2.donde, m2.hacia, m2.bolitas = b, [q], [v], bol
            x = np.append(it.codificar(m2._leer(0.0, False, False, False, None), a), (0.0, 1.0))
            e = red.forward(x[:-2].astype(np.float32))
            memo[k] = float(w[:len(x) + 64] @ np.concatenate([3.0 * x / np.linalg.norm(x), e[1], e[2]]))
        return memo[k]

    def vale(b, q, v, bol, a, n) -> float:
        r, nb = 0.0, L.va[b][a]
        nb = b if nb < 0 else nb
        if nb == q:
            return ATRAPADA
        if nb in bol:
            r, bol = COME, bol - {nb}
            if not bol:
                return r + 1.0
        for p, j in zip(pl.p[nb, q, v], pl.sig[nb, q, v]):
            if p > 0:
                u, h = divmod(int(j), 5)
                r += p * (ATRAPADA if u == nb else GAMMA * (espera(nb, u, h, bol, a) if n == 1 else max(vale(nb, u, h, bol, k, n - 1) for k in range(5))))
        return r

    m2 = P.MundoPacman(P.J1, 0)
    for _ in range(pasos):
        b, q, v, bol = m.cuerpo, m.donde[0], m.viene[0], frozenset(m.bolitas)
        m.paso(int(np.argmax([vale(b, q, v, bol, a, hondo) + 1e-6 * rng.random() for a in range(5)])))
    return P.resumen(m.episodios, m.total)


if __name__ == "__main__":
    c, T, s = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    for hondo in (1, 2, 3):
        for ciego in (False, True):
            r = jugar(c, T, s, int(sys.argv[4]) if sys.argv[4:] else 1500, hondo, ciego)
            print(c, s, f"mira {hondo}", "sin saber qué vale cada lugar" if ciego else "con lo que espera la red", {k: round(v, 3) for k, v in r.items()}, flush=True)
