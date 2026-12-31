"""Redes estándar para la vida continua (registro 6.46), en numpy: la misma entrada que la red, los mismos pasos, una sola vida sin reiniciar nada y
sin separar aprender de usar. Aprenden con retropropagación y Adam o RMSProp, y no pagan energía.

  ac        actor-crítico en línea con trazas de elegibilidad, sin memoria de repaso (AC(lambda), el de MinAtar: Young y Tian 2019), con una o dos ocultas
  dqn_sin   DQN doble que aprende solo de la última transición, sin memoria de repaso
  dqn       DQN doble (Mnih et al. 2015; van Hasselt et al. 2016) con memoria de repaso: la de las últimas transiciones o un muestreo parejo de toda la vida
            (reservorio), que es el control fuerte contra el olvido
  ewc       el mismo DQN con una memoria corta y consolidación elástica en línea (EWC: Kirkpatrick et al. 2017; Schwarz et al. 2018). Como nadie avisa
            que cambió la tarea, consolida cada tantos pasos

Varias vidas avanzan juntas, cada una con su semilla, sus pesos y sus parámetros: solo comparten la forma de la red. Una vida sola y la misma vida
dentro de un lote dan lo mismo salvo el redondeo de los productos.
"""
from __future__ import annotations

import numpy as np

F = np.float32
CLASES = ("ac", "dqn_sin", "dqn", "ewc")
# lo que comparten las vidas de un lote; lo demás es de cada una
FORMA = {"ocultas": (64,), "lote": 32, "cada": 1}
PROPIOS = {"lr": 1e-3, "gamma": 0.97, "eps_fin": 0.02, "eps_pasos": 5000.0, "objetivo": 200.0, "memoria": 20000.0, "reservorio": 0.0,
           "lam": 0.8, "entropia": 0.01, "ewc": 0.0, "consolida": 5000.0, "retiene": 0.9}


class _Capas:
    """N perceptrones de la misma forma, apilados."""

    def __init__(self, tam, rngs, salidas=(1.0,)):
        self.L = len(tam) - 2
        self.P = []
        for l in range(self.L):
            self.P += [np.stack([r.normal(0, np.sqrt(2.0 / tam[l]), (tam[l], tam[l + 1])) for r in rngs]).astype(F), np.zeros((len(rngs), 1, tam[l + 1]), F)]
        for e, n in zip(salidas, tam[-1]):
            self.P += [np.stack([r.normal(0, e / np.sqrt(tam[-2]), (tam[-2], n)) for r in rngs]).astype(F), np.zeros((len(rngs), 1, n), F)]

    def ocultas(self, X):
        H = [X]
        for l in range(self.L):
            H.append(np.maximum(H[-1] @ self.P[2 * l] + self.P[2 * l + 1], 0.0))
        return H

    def salida(self, H, k: int = 0):
        i = 2 * (self.L + k)
        return H[-1] @ self.P[i] + self.P[i + 1]

    def gradiente(self, H, dY: list) -> list:
        """dY: lo que pide cada salida. Devuelve el gradiente de cada parámetro, en el orden de P."""
        t = lambda M: np.swapaxes(M, 1, 2)  # noqa: E731
        fin, dH = [], 0.0
        for k, d in enumerate(dY):
            fin += [t(H[-1]) @ d, d.sum(1, keepdims=True)]
            dH = dH + d @ t(self.P[2 * (self.L + k)])
        g = []
        for l in range(self.L - 1, -1, -1):
            dZ = dH * (H[l + 1] > 0)
            g = [t(H[l]) @ dZ, dZ.sum(1, keepdims=True)] + g
            dH = dZ @ t(self.P[2 * l]) if l else None
        return g + fin


def _col(v):
    return np.asarray(v, F)[:, None, None]


class Rivales:
    """N vidas. actuar(X, r, fin): lo que ve cada una, el premio del paso anterior y si terminó un intento. Devuelve los actos. corta: el intento se
    cortó por tiempo y no terminó: de ese paso no se aprende."""

    def __init__(self, clase: str, n_in: int, n_actos: int, semillas, propios: list[dict], ocultas=(64,), lote: int = 32, cada: int = 1):
        if clase not in CLASES:
            raise ValueError(f"clase {clase!r}: una de {CLASES}")
        for p in propios:
            if set(p) - set(PROPIOS):
                raise ValueError(f"no existe {sorted(set(p) - set(PROPIOS))}")
        self.clase, self.nA, self.n_in = clase, int(n_actos), int(n_in)
        self.lote, self.cada = 1 if clase == "dqn_sin" else int(lote), 1 if clase in ("dqn_sin", "ac") else int(cada)
        self.rng = [np.random.default_rng([int(s), 404]) for s in semillas]
        self.h = {k: np.array([float({**PROPIOS, **p}[k]) for p in propios]) for k in PROPIOS}
        N, tam = len(self.rng), (n_in, *ocultas)
        self.t = 0
        self.x = np.zeros((N, n_in), F)
        self.a = np.full(N, -1)
        if clase == "ac":
            self.q = _Capas((*tam, (n_actos, 1)), self.rng, (0.01, 0.01))
            self.z = [np.zeros_like(p) for p in self.q.P]
            self.v = [np.zeros_like(p) for p in self.q.P]
            self.V = np.zeros(N)
            self.ge = [np.zeros_like(p) for p in self.q.P]
            self._listas = ("z", "v", "ge")
            return
        self.q = _Capas((*tam, (n_actos,)), self.rng)
        self.qt = [p.copy() for p in self.q.P]
        self.m, self.v = [np.zeros_like(p) for p in self.q.P], [np.zeros_like(p) for p in self.q.P]
        self.pasos_adam = 0
        self._listas = ("qt", "m", "v")
        if clase == "ewc":
            self.f_ahora, self.f, self.ancla = ([np.zeros_like(p) for p in self.q.P] for _ in range(3))
            self._listas += ("f_ahora", "f", "ancla")
        self.cap = 1 if clase == "dqn_sin" else int(self.h["memoria"].max())
        self.S, self.S2 = np.zeros((2, N, self.cap, n_in), F)
        self.A, self.R, self.D = np.zeros((N, self.cap), np.int8), np.zeros((N, self.cap), F), np.zeros((N, self.cap), F)
        self.n, self.vistas = np.zeros(N, int), np.zeros(N, int)

    @property
    def parametros(self) -> int:
        return sum(p[0].size for p in self.q.P)

    def quedan(self, i) -> None:
        """Sigue solo con las vidas i."""
        i = np.asarray(i)
        self.rng = [self.rng[j] for j in i]
        self.h = {k: v[i] for k, v in self.h.items()}
        self.q.P = [p[i] for p in self.q.P]
        for k in self._listas:
            setattr(self, k, [p[i] for p in getattr(self, k)])
        for k in ("x", "a", "V", "S", "S2", "A", "R", "D", "n", "vistas"):
            if hasattr(self, k):
                setattr(self, k, getattr(self, k)[i])

    def copia(self, i: int):
        """La red de la vida i, congelada: elige siempre lo mejor."""
        q = _Capas.__new__(_Capas)
        q.L, q.P = self.q.L, [p[i:i + 1].copy() for p in self.q.P]
        return lambda x: int(np.argmax(q.salida(q.ocultas(np.asarray(x, F)[None, None]))[0, 0]))

    def actuar(self, X, r, fin, corta=None):
        X = np.asarray(X, F)
        corta = np.zeros(len(X)) if corta is None else np.asarray(corta, float)
        a = self._ac(X, r, fin, corta) if self.clase == "ac" else self._dqn(X, r, fin, corta)
        self.t += 1
        self.x, self.a = X, a
        return a

    # ------------------------------------------------------------------ DQN
    def _dqn(self, X, r, fin, corta):
        N = len(X)
        if self.t:
            self._guardar(X, np.asarray(r, F), np.asarray(fin, F), corta)
            if self.t % self.cada == 0 and self.n.min() > 0 and (self.clase == "dqn_sin" or self.t >= 200):
                self._entrenar()
            for i in np.flatnonzero(self.t % np.maximum(self.h["objetivo"], 1) == 0):
                for p, q in zip(self.qt, self.q.P):
                    p[i] = q[i]
        Q = self.q.salida(self.q.ocultas(X[:, None]))[:, 0]
        eps = np.maximum(self.h["eps_fin"], 1.0 - (1.0 - self.h["eps_fin"]) * self.t / self.h["eps_pasos"])
        a = Q.argmax(1)
        for i in range(N):
            if self.rng[i].random() < eps[i]:
                a[i] = self.rng[i].integers(self.nA)
        return a

    def _guardar(self, X, r, fin, corta):
        cap = np.minimum(self.h["memoria"], self.cap).astype(int)
        for i in np.flatnonzero(corta == 0):
            k = int(self.vistas[i])
            self.vistas[i] += 1
            j = k % cap[i]
            if self.h["reservorio"][i] and k >= cap[i]:
                j = int(self.rng[i].integers(k + 1))
                if j >= cap[i]:
                    continue
            self.S[i, j], self.S2[i, j], self.A[i, j], self.R[i, j], self.D[i, j] = self.x[i], X[i], self.a[i], r[i], fin[i]
            self.n[i] = min(self.n[i] + 1, cap[i])

    def _entrenar(self):
        N, B = len(self.rng), self.lote
        k = np.arange(N)[:, None]
        j = np.stack([g.integers(0, n, B) for g, n in zip(self.rng, self.n)])
        S, S2, A = self.S[k, j], self.S2[k, j], self.A[k, j].astype(int)
        mejor = self.q.salida(self.q.ocultas(S2)).argmax(2)
        q = self.q
        vivos, q.P = q.P, self.qt
        Q2 = q.salida(q.ocultas(S2))
        q.P = vivos
        b = np.arange(B)[None]
        y = self.R[k, j] + self.h["gamma"][:, None].astype(F) * (1 - self.D[k, j]) * Q2[k, b, mejor]
        H = q.ocultas(S)
        Q = q.salida(H)
        dY = np.zeros_like(Q)
        dY[k, b, A] = np.clip(Q[k, b, A] - y, -1.0, 1.0) / B                # Huber
        g = q.gradiente(H, [dY])
        if self.clase == "ewc":
            self._consolidar(g)
        self._adam(g)

    def _consolidar(self, g):
        l = _col(self.h["ewc"])
        for x, f, a, p, d in zip(self.f_ahora, self.f, self.ancla, self.q.P, g):
            x += 0.001 * (d * d * self.lote - x)                            # la importancia de cada peso, con los gradientes de los últimos 1 000 lotes
            d += l * f * (p - a)
        for i in np.flatnonzero(self.t % np.maximum(self.h["consolida"], 1) < self.cada):
            for x, f, a, p in zip(self.f_ahora, self.f, self.ancla, self.q.P):
                f[i] = self.h["retiene"][i] * f[i] + x[i] / max(float(x[i].max()), 1e-12)      # normalizada: lambda no depende de la escala del premio
                a[i] = p[i]

    def _adam(self, g):
        n = np.sqrt(sum((d * d).reshape(len(d), -1).sum(1) for d in g))
        e = _col(np.minimum(1.0, 10.0 / np.maximum(n, 1e-9)))
        self.pasos_adam += 1
        c1, c2 = 1 - 0.9 ** self.pasos_adam, 1 - 0.999 ** self.pasos_adam
        lr = _col(self.h["lr"] / c1)
        for p, d, m, v in zip(self.q.P, g, self.m, self.v):
            d = d * e
            m += 0.1 * (d - m)
            v += 0.001 * (d * d - v)
            p -= lr * m / (np.sqrt(v / F(c2)) + F(1e-8))

    # ------------------------------------------------------------------ AC(lambda)
    def _ac(self, X, r, fin, corta):
        N, q = len(X), self.q
        H = q.ocultas(X[:, None])
        V = q.salida(H, 1)[:, 0, 0]
        if self.t:
            fin = np.asarray(fin, float)
            delta = np.asarray(r, float) + self.h["gamma"] * V * (1 - fin) - self.V
            c = 1 - 0.999 ** self.t
            lr, d, be, si = _col(self.h["lr"]), _col(delta), _col(self.h["entropia"]), _col(1 - corta)
            for p, z, v, g in zip(q.P, self.z, self.v, self.ge):
                u = z * d + be * g
                v += si * F(0.001) * (u * u - v)
                p += si * lr * u / np.sqrt(v / F(c) + F(1e-4))
            sigue = _col(1 - np.maximum(fin, corta))
            for z in self.z:
                z *= sigue
            H = q.ocultas(X[:, None])
            V = q.salida(H, 1)[:, 0, 0]
        l = q.salida(H)[:, 0]
        l = l - l.max(1, keepdims=True)
        pi = np.exp(l.astype(float))
        pi /= pi.sum(1, keepdims=True)
        a = np.array([int(np.searchsorted(np.cumsum(p), g.random() * (1 - 1e-12))) for p, g in zip(pi, self.rng)])
        oh = np.zeros((N, self.nA))
        oh[np.arange(N), a] = 1.0
        g = q.gradiente(H, [(0.5 * (oh - pi)).astype(F)[:, None], np.ones((N, 1, 1), F)])          # el potencial V + log(pi) / 2, como en MinAtar
        gl = _col(self.h["gamma"] * self.h["lam"])
        for z, d in zip(self.z, g):
            z *= gl
            z += d
        lp = np.log(pi + 1e-4)
        ent = -pi * (lp - (pi * lp).sum(1, keepdims=True))
        self.ge = q.gradiente(H, [ent.astype(F)[:, None], np.zeros((N, 1, 1), F)])
        self.V = V.astype(float)
        return a
