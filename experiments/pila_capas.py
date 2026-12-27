"""Red en tasas de varias capas para los bancos de profundidad, con las semillas apiladas en un eje.

La misma neurona y las mismas reglas del cerebro (bioelastic/mundo/cerebro.py, _RedH3c), con lo que hace falta para medir la
profundidad: capas de campo receptivo local o completas, la regla exacta (bp) como techo, y la forma candidata de
bioelastic/dendritas/profunda.py. Con una semilla, lote 1 y capas completas es la red del cerebro (tests/test_capas.py).

  e_l = sig(gain (W_l e_{l-1} + b_l) - 2)
  lectura "ultima": la salida lee la última oculta; "todas": lee todas las ocultas juntas
  d_L = t - y                                       error de la salida en log-odds
  oculta: u_l = relevo Y_l d_{l+1} + directo F_l d_L;   d_l = gain e_l (1 - e_l) u_l     (h3c: recortado como en _RedH3c)
  bp:     u_l con los pesos de ida transpuestos
  kp:     Y y F cambian con el mismo producto local que el peso de ida, y los dos decaen (Kolen y Pollack)

Una capa es (tipo, ...): ("llena", n) o ("local", parche, paso, C) sobre una grilla (alto, ancho, canales). No hay pesos compartidos.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bioelastic.dendritas.local import grid_layer  # noqa: E402

F = np.float32
SPK = 25.0                      # spikes esperados por unidad con tasa 1 (README 4.1)


class Conexion:
    """Sinapsis de una capa, (S, posiciones, C, entradas), y su camino de ida y de vuelta."""

    def __init__(self, n_in, idx, C, azar, semillas):
        self.n_in, self.idx, self.C = n_in, idx, C
        self.pos, self.fan = (1, n_in) if idx is None else idx.shape
        self.n = self.pos * C
        self.W = np.stack([(a.standard_normal((self.pos, C, self.fan)) / np.sqrt(self.fan)).astype(F) for a in azar])
        self.b = np.zeros((semillas, self.pos, 1, C), F)
        if idx is not None:
            m = idx.size
            self.sel = sparse.csr_matrix((np.ones(m, F), (idx.ravel(), np.arange(m))), shape=(n_in, m))

    def juntar(self, E):
        """Lo que ve cada posición: (S, B, n_in) -> (S, pos, B, entradas)."""
        if self.idx is None:
            return E[:, None]
        S, B, _ = E.shape
        return E[:, :, self.idx.ravel()].reshape(S, B, self.pos, self.fan).transpose(0, 2, 1, 3)

    def ida(self, G):
        A = G @ self.W.transpose(0, 1, 3, 2) + self.b
        return A.transpose(0, 2, 1, 3).reshape(A.shape[0], A.shape[2], -1)

    def partir(self, D):
        """(S, B, n) -> (S, pos, B, C)."""
        S, B, _ = D.shape
        return D.reshape(S, B, self.pos, self.C).transpose(0, 2, 1, 3)

    def vuelta(self, D, M):
        """El error de esta capa llevado a la de abajo por M, con la forma de W: (S, B, n_in)."""
        U = self.partir(D) @ M
        if self.idx is None:
            return U[:, 0]
        S, _, B, _ = U.shape
        U = U.transpose(0, 2, 1, 3).reshape(S * B, -1)
        return (self.sel @ U.T).T.reshape(S, B, self.n_in)


class Pila:
    def __init__(self, entrada, capas, n_out, semillas, regla="h3c", eta=0.1, lectura="ultima", relevo=1.0, directo=0.0,
                 kp=None, modos=None, amp=0.125, gain=4.0, eta_salida=None):
        self.regla, self.eta, self.lectura = regla, float(eta), lectura
        self.relevo, self.directo, self.kp, self.amp, self.gain = float(relevo), float(directo), kp, amp, gain
        self.eta_salida = float(eta if eta_salida is None else eta_salida)
        self.semillas = list(semillas)
        S = self.S = len(self.semillas)
        azar = [np.random.default_rng(int(s)) for s in self.semillas]
        grilla = entrada if isinstance(entrada, tuple) else None
        n_in = int(np.prod(entrada))
        self.con: list[Conexion] = []
        for c in capas:
            if c[0] == "llena":
                con, grilla = Conexion(n_in, None, c[1], azar, S), None
            else:
                idx, hw = grid_layer(grilla[:2], grilla[2], c[1], c[2], 1)
                con, grilla = Conexion(n_in, idx, c[3], azar, S), (*hw, c[3])
            self.con.append(con)
            n_in = con.n
        self.L = len(self.con)                                    # ocultas
        self.n = [c.n for c in self.con]
        n_lee = sum(self.n) if lectura == "todas" else self.n[-1]
        self.sal = Conexion(n_lee, None, n_out, azar, S)
        self.corte = np.cumsum([0, *self.n])
        # la vuelta: Y[l] de la capa l + 1 a la l, con la conectividad de la ida; F_[l] de la salida a la l
        self.Y = [np.stack([(a.standard_normal(c.W.shape[1:]) / np.sqrt(c.C)).astype(F) for a in azar]) for c in self.con[1:]]
        self.F_ = [np.stack([(a.standard_normal((1, n_out, n)) / np.sqrt(n)).astype(F) for a in azar]) for n in self.n]
        self.modos = None
        if modos:
            from bioelastic.dendritas.modos import VelocidadPorModo
            self.modos = [[VelocidadPorModo([c.n_in, c.n], [1], modos, int(s)) if c.idx is None else None
                           for c in (*self.con, self.sal)] for s in self.semillas]

    # ------------------------------------------------------------------
    def sinapsis(self):
        return int(sum(c.W[0].size for c in (*self.con, self.sal)))

    def forward(self, X):
        E, G = [np.asarray(X, F)], []
        for c in self.con:
            g = c.juntar(E[-1])
            G.append(g)
            E.append((1.0 / (1.0 + np.exp(2.0 - self.gain * c.ida(g)))).astype(F))
        lee = np.concatenate(E[1:], 2) if self.lectura == "todas" else E[-1]
        G.append(self.sal.juntar(lee))
        y = (1.0 / (1.0 + np.exp(2.0 - self.gain * self.sal.ida(G[-1])))).astype(F)
        return E, G, y

    def deltas(self, E, y, T, regla=None):
        regla = regla or self.regla
        L = self.L
        dL = T - y
        D = [None] * L
        if regla == "res":
            return D, dL
        for l in range(L - 1, -1, -1):
            u = 0.0
            exacta = regla == "bp"
            if self.lectura == "todas":
                if exacta:
                    u = u + dL @ self.sal.W[:, 0][:, :, self.corte[l]:self.corte[l + 1]]
                elif self.directo:
                    u = u + self.directo * (dL @ self.F_[l][:, 0])
            elif l == L - 1:
                u = dL @ (self.sal.W[:, 0] if exacta else self.F_[l][:, 0])
            elif self.directo and not exacta:
                u = u + self.directo * (dL @ self.F_[l][:, 0])
            if l < L - 1 and (exacta or self.relevo):
                u = u + (1.0 if exacta else self.relevo) * self.con[l + 1].vuelta(D[l + 1],
                                                                                 self.con[l + 1].W if exacta else self.Y[l])
            e = E[l + 1]
            if regla == "h3c":
                p = np.clip(0.5 + self.amp * self.gain * (1.0 - e) * u, 0.0, 1.0)
                D[l] = ((p - 0.5) * e / self.amp).astype(F)
            else:
                D[l] = (self.gain * e * (1.0 - e) * u).astype(F)
        return D, dL

    def _traza(self, j, G):
        """La traza presináptica con los modos fuertes frenados (README 6.14), por semilla, en las capas completas."""
        if self.modos is None or self.modos[0][j] is None:
            return G, None
        X = np.stack([self.modos[s][j].traza(1, VelocidadAumentar(G[s, 0])) for s in range(self.S)])
        return X[:, None, :, :-1].astype(F), X[:, None, :, -1:].astype(F)

    def aprender(self, X, y):
        """Un lote: X (S, B, n), y (S, B). Devuelve los aciertos (S, B) de antes de aprender."""
        E, G, o = self.forward(X)
        S, B = y.shape
        T = np.zeros_like(o)
        np.put_along_axis(T, y[:, :, None], 1.0, 2)
        D, dL = self.deltas(E, o, T)
        for j, (c, d) in enumerate(zip((*self.con, self.sal), (*D, dL))):
            if d is None:
                continue
            Xh, uno = self._traza(j, G[j])
            eta = (self.eta_salida if j == self.L else self.eta) / B
            dp = c.partir(d)
            dW = eta * (dp.transpose(0, 1, 3, 2) @ Xh)
            c.W += dW
            c.b += eta * (dp if uno is None else dp * uno).sum(2, keepdims=True)
            if self.kp is not None:
                self._vuelta_aprende(j, c, dW)
        return o.argmax(2) == y

    def _vuelta_aprende(self, j, c, dW):
        """Kolen y Pollack: la vuelta cambia lo mismo que la ida, y los dos decaen. La vuelta directa aprende del bloque de la
        salida que lee esa capa."""
        f = 1.0 - self.kp
        if j == self.L:
            c.W *= f
            for l in range(self.L):
                if self.lectura == "todas":
                    self.F_[l] = f * self.F_[l] + dW[:, :, :, self.corte[l]:self.corte[l + 1]]
                elif l == self.L - 1:
                    self.F_[l] = f * self.F_[l] + dW
        elif j > 0:
            c.W *= f
            self.Y[j - 1] = f * self.Y[j - 1] + dW

    # ------------------------------------------------------------------ medidas
    def codigos(self, X, trozo=500):
        """Actividad de cada capa y salida sobre X (n, d), igual para todas las semillas, o (S, n, d)."""
        X = np.asarray(X, F)
        if X.ndim == 2:
            X = np.broadcast_to(X, (self.S, *X.shape))
        partes = [self.forward(X[:, i:i + trozo]) for i in range(0, X.shape[1], trozo)]
        return [np.concatenate([p[0][l] for p in partes], 1) for l in range(1, self.L + 1)], np.concatenate([p[2] for p in partes], 1)

    def credito(self, X, y):
        """Coseno, por semilla y capa, entre el cambio que pide la regla y el exacto en el mismo estado, y la norma relativa del
        cambio exacto de cada capa."""
        E, _, o = self.forward(X)
        T = np.zeros_like(o)
        np.put_along_axis(T, y[:, :, None], 1.0, 2)
        D, _ = self.deltas(E, o, T)
        R, dL = self.deltas(E, o, T, "bp")
        if D[0] is None:
            return np.zeros((self.S, self.L))
        G = [E[0], *E[1:-1]]
        out = []
        for l in range(self.L):
            c = self.con[l]
            g = c.juntar(G[l])
            a, b = (np.einsum("spbc,spbf->spcf", c.partir(d), g).reshape(self.S, -1) for d in (D[l], R[l]))
            out.append((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12))
        return np.stack(out, 1)


def VelocidadAumentar(X):
    return np.concatenate([X, np.ones((len(X), 1), X.dtype)], 1)


def dimension(Z):
    """Dimensión efectiva (razón de participación) del código Z (n, d)."""
    Z = Z - Z.mean(0)
    ev = np.clip(np.linalg.eigvalsh(np.cov(Z.T.astype(np.float64))), 0, None)
    return float(ev.sum() ** 2 / ((ev ** 2).sum() + 1e-18))


def sonda(Ztr, ytr, Zte, yte, lam=1e-2):
    """Acierto de una lectura lineal ridge sobre el código congelado."""
    m, s = Ztr.mean(0), Ztr.std(0) + 1e-6
    A, B = ((Ztr - m) / s).astype(np.float64), ((Zte - m) / s).astype(np.float64)
    T = np.eye(int(max(ytr.max(), yte.max())) + 1)[ytr]
    W = np.linalg.solve(A.T @ A + lam * len(A) * np.eye(A.shape[1]), A.T @ (T - T.mean(0)))
    return float(((B @ W + T.mean(0)).argmax(1) == yte).mean())
