"""Controles de aprendizaje por refuerzo profundo para Pong (README 6.19), en numpy.

DQN (Mnih et al. 2015), A2C (Mnih et al. 2016) y PPO (Schulman et al. 2017), chicos, con el mismo
presupuesto de pasos que la red y la misma entrada: la corriente sensorial de DishBrain que recibe
el cerebro (`pong.codificar`, sin el hambre). Recompensa: +1 al golpear y -1 al errar, como en
Khajehnejad et al. (2024); el episodio es el peloteo y termina al errar. No pagan energía: aprenden
con retropropagación del error y optimizador Adam. Los hiperparámetros se eligen con semillas piloto.
"""
from __future__ import annotations

import numpy as np

from .pong import N_ACTOS, ConfigPong, ObsPong, codificar, n_sentidos


class MLP:
    """Perceptrón de una capa oculta ReLU con Adam."""

    def __init__(self, n_in: int, n_oc: int, n_out: int, rng: np.random.Generator, lr: float,
                 escala_salida: float = 1.0):
        self.W1 = rng.normal(0, np.sqrt(2.0 / n_in), (n_in, n_oc))
        self.b1 = np.zeros(n_oc)
        self.W2 = rng.normal(0, escala_salida * np.sqrt(1.0 / n_oc), (n_oc, n_out))
        self.b2 = np.zeros(n_out)
        self.lr = lr
        self._m = [np.zeros_like(p) for p in self.params()]
        self._v = [np.zeros_like(p) for p in self.params()]
        self._t = 0

    def params(self):
        return [self.W1, self.b1, self.W2, self.b2]

    def forward(self, X: np.ndarray):
        z = X @ self.W1 + self.b1
        h = np.maximum(z, 0.0)
        return h @ self.W2 + self.b2, (X, z, h)

    def backward(self, cache, dY: np.ndarray, max_norma: float = 10.0) -> None:
        X, z, h = cache
        gW2 = h.T @ dY
        gb2 = dY.sum(0)
        dh = dY @ self.W2.T
        dz = dh * (z > 0)
        gW1 = X.T @ dz
        gb1 = dz.sum(0)
        gs = [gW1, gb1, gW2, gb2]
        n = np.sqrt(sum(float((g * g).sum()) for g in gs))
        if n > max_norma:
            gs = [g * (max_norma / n) for g in gs]
        self._t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for p, g, m, v in zip(self.params(), gs, self._m, self._v):
            m *= b1
            m += (1 - b1) * g
            v *= b2
            v += (1 - b2) * g * g
            mh = m / (1 - b1 ** self._t)
            vh = v / (1 - b2 ** self._t)
            p -= self.lr * mh / (np.sqrt(vh) + eps)

    def copiar_de(self, otro: "MLP") -> None:
        for p, q in zip(self.params(), otro.params()):
            p[...] = q


class _BaseRL:
    aprende = True

    def __init__(self, cfg: ConfigPong, semilla: int):
        self.cfg = cfg
        self.rng = np.random.default_rng([semilla, 404])
        self.previo = np.zeros(cfg.sitios)
        self.accion = -1
        self.spikes = self.sinapsis = 0
        self.n_in = n_sentidos(cfg)

    def _estado(self, o: ObsPong) -> np.ndarray:
        x = codificar(o, self.cfg, self.previo, self.accion, 0.0)
        self.previo = x[:self.cfg.sitios].copy()
        return x[:self.n_in]

    @staticmethod
    def _recompensa(o: ObsPong) -> tuple[float, bool]:
        return (1.0 if o.golpe else -1.0 if o.error else 0.0), bool(o.error)


class AgenteDQN(_BaseRL):
    def __init__(self, cfg: ConfigPong, semilla: int, lr: float = 1e-3, oculta: int = 64, gamma: float = 0.95,
                 buffer: int = 10000, lote: int = 32, objetivo: int = 100, inicio: int = 500,
                 eps_ini: float = 1.0, eps_fin: float = 0.05, eps_pasos: int = 5000, cada: int = 1):
        super().__init__(cfg, semilla)
        r = self.rng
        self.q = MLP(self.n_in, oculta, N_ACTOS, r, lr)
        self.qt = MLP(self.n_in, oculta, N_ACTOS, r, lr)
        self.qt.copiar_de(self.q)
        self.gamma, self.lote, self.objetivo, self.inicio, self.cada = gamma, lote, objetivo, inicio, cada
        self.eps_ini, self.eps_fin, self.eps_pasos = eps_ini, eps_fin, eps_pasos
        self.S = np.zeros((buffer, self.n_in))
        self.A = np.zeros(buffer, int)
        self.R = np.zeros(buffer)
        self.S2 = np.zeros((buffer, self.n_in))
        self.D = np.zeros(buffer)
        self.n = self.i = 0
        self.t = 0
        self.s_prev = None

    def paso(self, o: ObsPong) -> int:
        s = self._estado(o)
        if self.s_prev is not None:
            rw, fin = self._recompensa(o)
            j = self.i
            self.S[j], self.A[j], self.R[j], self.S2[j], self.D[j] = self.s_prev, self.accion, rw, s, float(fin)
            self.i = (self.i + 1) % len(self.R)
            self.n = min(self.n + 1, len(self.R))
            if self.n >= self.inicio and self.t % self.cada == 0:
                self._entrenar()
        self.t += 1
        if self.t % self.objetivo == 0:
            self.qt.copiar_de(self.q)
        eps = max(self.eps_fin, self.eps_ini - (self.eps_ini - self.eps_fin) * self.t / self.eps_pasos)
        if self.rng.random() < eps:
            a = int(self.rng.integers(N_ACTOS))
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
        err = Q[k, A] - y
        dY[k, A] = np.clip(err, -1.0, 1.0) / self.lote        # Huber
        self.q.backward(cache, dY)


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


class AgenteA2C(_BaseRL):
    """Actor-crítico ventajoso con retorno de n pasos (sin hilos paralelos)."""

    def __init__(self, cfg: ConfigPong, semilla: int, lr: float = 1e-3, lr_critico: float | None = None,
                 oculta: int = 64, gamma: float = 0.95, n: int = 5, entropia: float = 0.01):
        super().__init__(cfg, semilla)
        r = self.rng
        self.pi = MLP(self.n_in, oculta, N_ACTOS, r, lr, escala_salida=0.01)
        self.v = MLP(self.n_in, oculta, 1, r, lr if lr_critico is None else lr_critico)
        self.gamma, self.n, self.ent = gamma, n, entropia
        self.tray: list = []
        self.s_prev = None

    def paso(self, o: ObsPong) -> int:
        s = self._estado(o)
        if self.s_prev is not None:
            rw, fin = self._recompensa(o)
            self.tray.append((self.s_prev, self.accion, rw, fin))
            if len(self.tray) >= self.n or fin:
                self._entrenar(s, fin)
        p = _softmax(self.pi.forward(s[None])[0][0])
        a = int(np.searchsorted(np.cumsum(p), self.rng.random() * (1 - 1e-12)))
        self.s_prev = s
        self.accion = a
        return a

    def _entrenar(self, s_fin: np.ndarray, fin: bool) -> None:
        S = np.array([t[0] for t in self.tray])
        A = np.array([t[1] for t in self.tray])
        R = np.array([t[2] for t in self.tray])
        F = np.array([t[3] for t in self.tray])
        g = 0.0 if fin else float(self.v.forward(s_fin[None])[0][0, 0])
        G = np.zeros(len(R))
        for k in range(len(R) - 1, -1, -1):
            g = R[k] + self.gamma * g * (1.0 - F[k])
            G[k] = g
        V, cv = self.v.forward(S)
        adv = G - V[:, 0]
        self.v.backward(cv, (V - G[:, None]) / len(R))
        Z, cp = self.pi.forward(S)
        P = _softmax(Z)
        oh = np.eye(N_ACTOS)[A]
        logP = np.log(P + 1e-12)
        H = -(P * logP).sum(1, keepdims=True)
        dZ = -(oh - P) * adv[:, None] - self.ent * (-P * (logP + H))
        self.pi.backward(cp, dZ / len(R))
        self.tray = []


class AgentePPO(_BaseRL):
    """PPO con recorte, GAE y varias épocas por lote de experiencia."""

    def __init__(self, cfg: ConfigPong, semilla: int, lr: float = 3e-4, oculta: int = 64, gamma: float = 0.95,
                 lam: float = 0.95, horizonte: int = 256, epocas: int = 4, minilote: int = 64,
                 recorte: float = 0.2, entropia: float = 0.01):
        super().__init__(cfg, semilla)
        r = self.rng
        self.pi = MLP(self.n_in, oculta, N_ACTOS, r, lr, escala_salida=0.01)
        self.v = MLP(self.n_in, oculta, 1, r, lr)
        self.gamma, self.lam, self.h, self.ep, self.ml = gamma, lam, horizonte, epocas, minilote
        self.clip, self.ent = recorte, entropia
        self.buf: list = []
        self.s_prev = None
        self.p_prev = None

    def paso(self, o: ObsPong) -> int:
        s = self._estado(o)
        if self.s_prev is not None:
            rw, fin = self._recompensa(o)
            self.buf.append((self.s_prev, self.accion, rw, fin, self.p_prev))
            if len(self.buf) >= self.h:
                self._entrenar(s)
        p = _softmax(self.pi.forward(s[None])[0][0])
        a = int(np.searchsorted(np.cumsum(p), self.rng.random() * (1 - 1e-12)))
        self.s_prev = s
        self.accion = a
        self.p_prev = float(p[a])
        return a

    def _entrenar(self, s_fin: np.ndarray) -> None:
        S = np.array([t[0] for t in self.buf])
        A = np.array([t[1] for t in self.buf])
        R = np.array([t[2] for t in self.buf])
        F = np.array([t[3] for t in self.buf], float)
        P0 = np.array([t[4] for t in self.buf])
        V = self.v.forward(S)[0][:, 0]
        v_fin = float(self.v.forward(s_fin[None])[0][0, 0])
        adv = np.zeros(len(R))
        g = 0.0
        for k in range(len(R) - 1, -1, -1):
            v_sig = v_fin if k == len(R) - 1 else V[k + 1]
            d = R[k] + self.gamma * v_sig * (1 - F[k]) - V[k]
            g = d + self.gamma * self.lam * (1 - F[k]) * g
            adv[k] = g
        G = adv + V
        n = len(R)
        oh = np.eye(N_ACTOS)[A]
        for _ in range(self.ep):
            perm = self.rng.permutation(n)
            for i in range(0, n, self.ml):
                j = perm[i:i + self.ml]
                a_n = adv[j]
                a_n = (a_n - a_n.mean()) / (a_n.std() + 1e-8)
                Z, cp = self.pi.forward(S[j])
                P = _softmax(Z)
                pa = (P * oh[j]).sum(1)
                ratio = pa / (P0[j] + 1e-12)
                activo = ~(((ratio > 1 + self.clip) & (a_n > 0)) | ((ratio < 1 - self.clip) & (a_n < 0)))
                # d(-ratio·A)/dZ = -A ratio (oh - P), solo donde el recorte no actúa
                dZ = -(a_n * ratio * activo)[:, None] * (oh[j] - P)
                logP = np.log(P + 1e-12)
                H = -(P * logP).sum(1, keepdims=True)
                dZ -= self.ent * (-P * (logP + H))
                self.pi.backward(cp, dZ / len(j))
                Vj, cv = self.v.forward(S[j])
                self.v.backward(cv, (Vj - G[j][:, None]) / len(j))
        self.buf = []
