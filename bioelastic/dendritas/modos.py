"""Velocidad propia por modo, local y sin aviso de cambio de tarea (README 6.14; versión idealizada en
la exploración de 8.5).

En la base propia de la entrada de una capa, x = [e_{l-1}, 1], el aprendizaje se desacopla en modos, y
cada modo aprende en un tiempo inversamente proporcional a su varianza (Saxe, McClelland y Ganguli
2013). La versión idealizada de 8.5 cambia la traza presináptica x por x P con P = m (S + eps m I)^-1,
S el segundo momento de la entrada y m su autovalor medio. Esta versión estima los modos con la propia
red, de forma local y continua, sin aviso de tarea:

  - un circuito lateral por capa, el de la proyección ortogonal hebbiana (proyeccion.CircuitoLateral,
    que acá nunca consolida): k = ceil(n / 4) neuronas laterales aprenden con la regla hebbiana
    generalizada de Sanger las primeras componentes principales de x;
  - salidas desinfladas, como en la inhibición lateral ordenada de Sanger: con u_i la fila i de H
    normalizada, y_i = u_i . r_{i-1}, r_i = r_{i-1} - y_i u_i, r_0 = x (se calculan en forma cerrada:
    (I + L) y = U x, L la parte estrictamente inferior de U U^T);
  - cada neurona lateral lleva la media móvil de y_i^2, lambda_i, la varianza de su modo; el circuito,
    la de la potencia de la entrada, de la que sale el autovalor medio m = media de |x|^2 / n;
  - ganancia de cada modo, relativa al resto de la entrada: g_i = min(1, (1 + eps) m / (lambda_i + eps
    m)). Un modo fuerte (lambda_i >> m) aprende con ganancia ~ (1 + eps) m / lambda_i, como en la
    versión idealizada; los modos del orden de m o menores no cambian (g_i = 1);
  - traza que usa la plasticidad: x_hat = x - sum_i (1 - g_i) y_i u_i.

La traza nunca se amplifica: solo los modos fuertes se frenan, y la tasa de aprendizaje, calibrada, fija
la escala. Así es estable aunque el circuito aprenda los modos mientras la red cambia. La propagación
hacia adelante no cambia. Como en la proyección, el circuito lateral modifica la traza presináptica de
la plasticidad: x_hat tiene la forma de x - M^T M x con ganancias continuas en lugar de 0 o 1.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_triangular

from .proyeccion import CircuitoLateral


class VelocidadPorModo:
    """Los circuitos laterales de las capas plásticas de una red (sizes) y su traza precondicionada."""

    def __init__(self, sizes, capas, eps: float, semilla: int, alfa: float = 0.5, lote_hebb: int = 64,
                 fraccion: float = 0.25, tau_media: float = 2000.0, dtype=np.float32):
        rng = np.random.default_rng(semilla + 9001)
        self.capas = list(capas)
        self.eps = float(eps)
        self.a = 1.0 / float(tau_media)
        self.circ = {l: CircuitoLateral(sizes[l - 1] + 1, int(np.ceil((sizes[l - 1] + 1) * fraccion)), 1.0, rng,
                                        alfa=alfa, lote_hebb=lote_hebb, dtype=dtype) for l in self.capas}
        self.lam = {l: None for l in self.capas}      # media móvil de y_i^2 (salidas desinfladas)
        self.pot = {l: None for l in self.capas}      # media móvil de |x|^2
        self._cache = {l: None for l in self.capas}

    @staticmethod
    def aumentar(X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        return np.concatenate([X, np.ones((len(X), 1), X.dtype)], 1)

    def _base(self, l: int):
        """(U, A): filas normalizadas del circuito y la matriz triangular de la desinflación; se
        recalculan solo cuando la regla hebbiana cambió el circuito."""
        c = self.circ[l]
        if self._cache[l] is None or self._cache[l][0] != c.syn_hebb:
            H = c.H.astype(np.float64)
            U = H / (np.linalg.norm(H, axis=1, keepdims=True) + 1e-12)
            A = np.tril(U @ U.T, -1) + np.eye(len(U))
            self._cache[l] = (c.syn_hebb, U, A)
        return self._cache[l][1], self._cache[l][2]

    def _salidas(self, l: int, Xa: np.ndarray):
        """(U, Y): filas normalizadas del circuito y salidas desinfladas del lote (B x k)."""
        U, A = self._base(l)
        Y = solve_triangular(A, U @ Xa.astype(np.float64).T, lower=True, unit_diagonal=True,
                             check_finite=False).T
        return U, Y

    def ganancias(self, l: int):
        """g por modo; None antes de tener estadística."""
        if self.lam[l] is None:
            return None
        m = self.pot[l] / self.circ[l].n
        return np.minimum(1.0, (1.0 + self.eps) * m / (self.lam[l] + self.eps * m))

    def traza(self, l: int, Xa: np.ndarray) -> np.ndarray:
        """La traza x_hat del lote Xa (con el 1 agregado), y después actualiza las estadísticas de
        los modos y el circuito con el mismo lote. La identidad antes de tener estadística."""
        U, Y = self._salidas(l, Xa)
        g = self.ganancias(l)
        Xp = Xa if g is None else (Xa - (Y * (1.0 - g)) @ U).astype(Xa.dtype)
        lam = (Y ** 2).mean(0)
        pot = float((Xa.astype(np.float64) ** 2).sum(1).mean())
        if self.lam[l] is None:
            self.lam[l], self.pot[l] = lam, pot
        else:
            w = 1.0 - (1.0 - self.a) ** len(Xa)
            self.lam[l] += w * (lam - self.lam[l])
            self.pot[l] += w * (pot - self.pot[l])
        self.circ[l].observar(Xa, Xa, None, aprende=True)
        return Xp

    def traza_sin_observar(self, l: int, Xa: np.ndarray) -> np.ndarray:
        """La misma traza x_hat sin actualizar las estadísticas ni el circuito: la usan el sueño y el
        repaso despierto, en los que la red no observa el mundo (los spikes laterales de este cálculo
        no se cobran)."""
        U, Y = self._salidas(l, Xa)
        g = self.ganancias(l)
        return Xa if g is None else (Xa - (Y * (1.0 - g)) @ U).astype(Xa.dtype)

    def spikes_laterales_por_muestra(self) -> float:
        m = max(1, max(c.muestras for c in self.circ.values()))
        return float(sum(c.spk_laterales for c in self.circ.values()) / m)

    def sinapsis_laterales(self) -> int:
        return int(sum(c.syn_hebb for c in self.circ.values()))
