"""Capa de expansión rala fija (README 6.20; prueba de concepto en 8.5, concepto 4).

La entrada x (n líneas) se proyecta a N > n unidades con pesos fijos al azar, W ~ N(0, 1/n), y una
inhibición global deja activas solo las k unidades con mayor entrada (k de N, en 1; el resto en 0):

    a = W x,   z_i = 1 si a_i está entre las k mayores de a, 0 si no.

Ninguna sinapsis de la capa cambia. Es la expansión rala de los granos del cerebelo (Marr 1969; Albus
1971), de las células de Kenyon del cuerpo pedunculado de la mosca y de los granos del giro dentado:
muchas más neuronas que entradas, pocas activas, y la actividad rala la mantiene una inhibición de
retroalimentación global (la neurona APL en la mosca, Lin et al. 2014; las células de Golgi en el
cerebelo). Con unidades fijas, la expansión rala vuelve separables por un hiperplano las conjunciones
de la entrada (Cover 1965; Babadi y Sompolinsky 2014; Litwin-Kumar et al. 2017).

Diferencias con la biología, a sabiendas:
  - la conectividad es densa (cada unidad suma todas las líneas, con pesos de los dos signos). En los
    granos y en las células de Kenyon cada neurona recibe pocas entradas (unas 4 y unas 7), y con
    pesos fijos esa conectividad rala da una dimensión casi óptima (Litwin-Kumar et al. 2017). Es la
    versión de la prueba de concepto de 8.5, que es la que se midió;
  - la inhibición es un k-WTA exacto, no una retroalimentación con dinámica.

Energía: cada unidad activa cuenta como una unidad con tasa 1, con el mismo conteo de spikes que las
ocultas, en cada propagación (percibir y aprender). Las sinapsis fijas no se cobran, como ninguna
sinapsis que no cambia en el proyecto.
"""
from __future__ import annotations

import numpy as np


class CapaRala:
    """k de N unidades activas sobre una proyección fija al azar de n_entrada líneas."""

    def __init__(self, n_entrada: int, N: int, k: int, semilla: int, dtype=np.float32):
        if not 0 < k < N:
            raise ValueError(f"k={k} debe cumplir 0 < k < N={N}")
        rng = np.random.default_rng(semilla + 4243)
        self.n_entrada, self.N, self.k = int(n_entrada), int(N), int(k)
        self.W = (rng.standard_normal((N, n_entrada)) / np.sqrt(n_entrada)).astype(dtype)
        self.dtype = dtype

    def __call__(self, X: np.ndarray) -> np.ndarray:
        """Código ralo de una entrada (n,) -> (N,) o de un lote (B, n) -> (B, N)."""
        X = np.asarray(X, self.dtype)
        uno = X.ndim == 1
        A = np.atleast_2d(X) @ self.W.T
        idx = np.argpartition(A, -self.k, axis=1)[:, -self.k:]
        Z = np.zeros_like(A)
        np.put_along_axis(Z, idx, 1.0, axis=1)
        return Z[0] if uno else Z

    def activas(self) -> int:
        """Unidades activas por presentación (todas con tasa 1)."""
        return self.k
