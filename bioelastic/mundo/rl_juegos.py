"""Controles de aprendizaje por refuerzo para la batería de juegos (README 6.20), en numpy.

Los dos algoritmos de las líneas de base de MinAtar (Young y Tian 2019), chicos y con la misma entrada
que el cerebro (la corriente sensorial de la interfaz del juego, sin el hambre):

  * DQN (Mnih et al. 2015) con repetición de experiencia, red objetivo, epsilon-greedy y pérdida de
    Huber; una capa oculta ReLU y Adam (la clase `pong_rl.MLP`).
  * AC(lambda): actor-crítico en línea con trazas de elegibilidad, sin repetición ni lotes, como el
    ejemplo AC_lambda.py de MinAtar: red compartida con una capa oculta dSiLU, política softmax y valor
    lineal; traza del potencial V + 0.5 log pi, lambda 0.8, bono de entropía 0.01 y RMSProp con
    corrección del sesgo inicial (suavizado 0.999); las trazas se borran al terminar cada episodio.

Recompensa: la del juego (MinAtar: +1 por ladrillo; MountainCar: -1 por paso), con el fin de episodio
como estado terminal y el corte por tiempo como no terminal. No pagan energía. Los hiperparámetros se
eligen con semillas piloto.
"""
from __future__ import annotations

import numpy as np

from .pong_rl import MLP, _softmax


class _BaseRL:
    aprende = True

    def __init__(self, interfaz, semilla: int):
        self.it = interfaz
        self.rng = np.random.default_rng([semilla, 404])
        self.accion = -1
        self.spikes = self.sinapsis = 0
        self.s_prev = None

    def _estado(self, o) -> np.ndarray:
        return self.it.codificar(o, self.accion)


class AgenteDQN(_BaseRL):
    def __init__(self, interfaz, semilla: int, lr: float = 1e-3, oculta: int = 128, gamma: float = 0.99,
                 buffer: int = 100000, lote: int = 32, objetivo: int = 1000, inicio: int = 5000,
                 eps_ini: float = 1.0, eps_fin: float = 0.1, eps_pasos: int = 100000, cada: int = 1):
        super().__init__(interfaz, semilla)
        n, r = interfaz.N_SENTIDOS, self.rng
        self.nA = interfaz.N_ACTOS
        self.q = MLP(n, oculta, self.nA, r, lr)
        self.qt = MLP(n, oculta, self.nA, r, lr)
        self.qt.copiar_de(self.q)
        self.gamma, self.lote, self.objetivo, self.inicio, self.cada = gamma, lote, objetivo, inicio, cada
        self.eps_ini, self.eps_fin, self.eps_pasos = eps_ini, eps_fin, eps_pasos
        self.S = np.zeros((buffer, n), np.float32)
        self.A = np.zeros(buffer, int)
        self.R = np.zeros(buffer)
        self.S2 = np.zeros((buffer, n), np.float32)
        self.D = np.zeros(buffer)
        self.n = self.i = self.t = 0

    def paso(self, o) -> int:
        if self.s_prev is not None:
            if o.fin or o.corte:
                s2 = self.it.codificar(o.antes, self.accion) if o.antes is not None else self.s_prev
            else:
                s2 = None
            s = self._estado(o)
            j = self.i
            self.S[j], self.A[j], self.R[j] = self.s_prev, self.accion, o.r_juego
            self.S2[j], self.D[j] = (s if s2 is None else s2), float(o.fin)
            self.i = (self.i + 1) % len(self.R)
            self.n = min(self.n + 1, len(self.R))
            if self.n >= self.inicio and self.t % self.cada == 0:
                self._entrenar()
        else:
            s = self._estado(o)
        if o.nuevo:
            self.accion = -1
            s = self._estado(o)
        self.t += 1
        if self.t % self.objetivo == 0:
            self.qt.copiar_de(self.q)
        eps = max(self.eps_fin, self.eps_ini - (self.eps_ini - self.eps_fin) * self.t / self.eps_pasos)
        if self.rng.random() < eps:
            a = int(self.rng.integers(self.nA))
        else:
            a = int(np.argmax(self.q.forward(s[None])[0][0]))
        self.s_prev = s
        self.accion = a
        return a

    def _entrenar(self) -> None:
        idx = self.rng.integers(0, self.n, self.lote)
        S, A, R, S2, D = self.S[idx], self.A[idx], self.R[idx], self.S2[idx], self.D[idx]
        q2 = self.qt.forward(S2)[0].max(1)
        y = R + self.gamma * (1 - D) * q2
        Q, cache = self.q.forward(S)
        dY = np.zeros_like(Q)
        k = np.arange(self.lote)
        dY[k, A] = np.clip(Q[k, A] - y, -1.0, 1.0) / self.lote        # Huber
        self.q.backward(cache, dY)


def _dsilu(z):
    s = 1.0 / (1.0 + np.exp(-z))
    return s * (1.0 + z * (1.0 - s)), s


class AgenteACLambda(_BaseRL):
    """Actor-crítico en línea con trazas (el AC_lambda.py de MinAtar, con una capa densa en lugar de
    la convolución: la entrada es un vector)."""

    def __init__(self, interfaz, semilla: int, alfa: float = 2 ** -10, oculta: int = 128, lam: float = 0.8,
                 gamma: float = 0.99, beta: float = 0.01, gamma_rms: float = 0.999, eps_rms: float = 1e-4):
        super().__init__(interfaz, semilla)
        n, r = interfaz.N_SENTIDOS, self.rng
        self.nA = interfaz.N_ACTOS
        lim1 = 1.0 / np.sqrt(n)
        lim2 = 1.0 / np.sqrt(oculta)
        # inicialización uniforme de PyTorch (nn.Linear)
        self.P = [r.uniform(-lim1, lim1, (n, oculta)), r.uniform(-lim1, lim1, oculta),
                  r.uniform(-lim2, lim2, (oculta, self.nA)), r.uniform(-lim2, lim2, self.nA),
                  r.uniform(-lim2, lim2, oculta), r.uniform(-lim2, lim2, 1)]
        self.Z = [np.zeros_like(p) for p in self.P]
        self.MSG = [np.zeros_like(p) for p in self.P]
        self.alfa, self.lam, self.gamma, self.beta = alfa, lam, gamma, beta
        self.g_rms, self.e_rms = gamma_rms, eps_rms
        self.t = 0
        self.V_prev = None

    def _adelante(self, s):
        W1, b1, Wp, bp, wv, bv = self.P
        z = s @ W1 + b1
        h, sg = _dsilu(z)
        pi = _softmax(h @ Wp + bp)
        V = float(h @ wv + bv[0])
        return z, h, sg, pi, V

    def _grad_h(self, z, sg):
        # derivada de dSiLU(z) = s (1 + z (1 - s)): s' (1 + z (1 - s)) + s ((1 - s) - z s')
        ds = sg * (1 - sg)
        return ds * (1 + z * (1 - sg)) + sg * ((1 - sg) - z * ds)

    def paso(self, o) -> int:
        s = self._estado(o) if not o.nuevo else None
        if o.nuevo:
            self.accion = -1
            s = self._estado(o)
        z, h, sg, pi, V = self._adelante(s)
        if self.s_prev is not None:
            fin = bool(o.fin)
            if fin or o.corte:
                # la transición termina en el estado previo al reinicio
                sa = self.it.codificar(o.antes, self._a_prev) if o.antes is not None else s
                V_sig = 0.0 if fin else self._adelante(sa)[4]
            else:
                V_sig = V
            delta = o.r_juego + self.gamma * V_sig - self.V_prev
            # entropía de la política en el estado previo (el bono de MinAtar se evalúa en el estado
            # actual; acá, en el estado en que se actuó)
            g_ent = self._grad_entropia(*self._cache_prev)
            self.t += 1
            for p, zt, m, ge in zip(self.P, self.Z, self.MSG, g_ent):
                u = zt * delta + self.beta * ge
                m *= self.g_rms
                m += (1 - self.g_rms) * u * u
                p += self.alfa * u / np.sqrt(m / (1 - self.g_rms ** self.t) + self.e_rms)
            if fin or o.corte:
                for zt in self.Z:
                    zt[...] = 0.0
                z, h, sg, pi, V = self._adelante(s)
        a = int(np.searchsorted(np.cumsum(pi), self.rng.random() * (1 - 1e-12)))
        # traza: gradiente del potencial V + 0.5 log pi(a)
        W1, b1, Wp, bp, wv, bv = self.P
        oh = np.zeros(self.nA)
        oh[a] = 1.0
        dlog = 0.5 * (oh - pi)
        gWp = np.outer(h, dlog)
        gbp = dlog
        gwv = h
        gbv = np.ones(1)
        dh = Wp @ dlog + wv
        dz = dh * self._grad_h(z, sg)
        gW1 = np.outer(s, dz)
        gb1 = dz
        gl = self.lam * self.gamma
        for zt, g in zip(self.Z, (gW1, gb1, gWp, gbp, gwv, gbv)):
            zt *= gl
            zt += g
        self._cache_prev = (s, z, h, sg, pi)
        self.V_prev = V
        self.s_prev = s
        self._a_prev = a
        self.accion = a
        return a

    def _grad_entropia(self, s, z, h, sg, pi):
        W1, b1, Wp, bp, wv, bv = self.P
        lp = np.log(pi + 1e-4)
        H = -(pi * lp).sum()
        # dH/dlogits = -pi (log pi + H) (con el piso 1e-4 de MinAtar despreciado en la derivada)
        dlg = -pi * (lp + H)
        gWp = np.outer(h, dlg)
        dh = Wp @ dlg
        dz = dh * self._grad_h(z, sg)
        return (np.outer(s, dz), dz, gWp, dlg, np.zeros_like(wv), np.zeros(1))
