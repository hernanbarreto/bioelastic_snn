"""Consolidación en la sinapsis: variables lentas acopladas a la rápida (candidata de la línea de energía;
Benna y Fusi 2016; en refuerzo, Kaplanis et al. 2018).

Cada peso es la primera variable, u_1, de una cadena de N. La plasticidad cambia solo u_1; las demás no
tienen contacto con la actividad. Vecinas intercambian un flujo proporcional a su diferencia, como vasos
de distinto ancho unidos por tubos:

    C_k du_k/dt = g_{k-1} (u_{k-1} - u_k) - g_k (u_k - u_{k+1}),   C_k = razon^(k-1),   g_k = razon^(1-k) / tau

con g_0 = g_N = 0: el extremo está cerrado y sum_k C_k u_k se conserva. Un cambio aislado de u_1 decae, en unos
tau pasos, a la fracción 1 / sum C_k (1/3 con dos variables y razón 2); un cambio que se repite llena los vasos
lentos y queda. Así el ruido de la variable rápida se atenúa y lo consistente se guarda, sin aviso de
tarea, sondas, repaso ni sueño.

Al nacer, las variables lentas valen lo mismo que el peso inicial y frenarían lo primero que se aprende. Como
en Kaplanis et al. 2018, el flujo de u_{k+1} hacia u_k se habilita recién cuando pasó la escala de tiempo de
u_{k+1}, C_{k+1} / g_k pasos; hasta entonces u_{k+1} solo sigue a u_k.

El flujo se integra cada `cada` pasos (Euler). Cada variable que cambia más que la resolución cuenta como una
sinapsis cambiada, y el mundo la cobra.
"""
from __future__ import annotations

import numpy as np


class Cadena:
    """Las variables lentas de un arreglo de pesos w (la variable rápida, que vive afuera)."""

    def __init__(self, w: np.ndarray, variables: int = 2, tau: float = 3000.0, razon: float = 2.0,
                 cada: int = 32, resolucion: float = 1e-6):
        if variables < 1:
            raise ValueError("la cadena tiene al menos una variable, el peso")
        self.N, self.cada, self.resolucion = int(variables), int(cada), float(resolucion)
        self.C = razon ** np.arange(self.N, dtype=np.float64)
        self.g = razon ** (-np.arange(self.N - 1, dtype=np.float64)) / float(tau)
        if self.N > 1 and 2.0 * self.cada * float(self.g[0]) >= 1.0:
            raise ValueError("tau tiene que ser mayor que dos veces el paso de integración")
        self.habilita = self.C[1:] / self.g if self.N > 1 else np.zeros(0)
        self.u = [w.astype(np.float64).copy() for _ in range(self.N - 1)]
        self.t = 0
        self._dt = 0

    def paso(self, w: np.ndarray, pasos: int = 1) -> int:
        """Pasan `pasos` pasos de tiempo (en un banco, las muestras del lote). Cuando se juntan `cada`,
        integra el flujo y cambia w en el lugar. Devuelve cuántas variables cambiaron."""
        self.t += pasos
        self._dt += pasos
        if self.N < 2 or self._dt < self.cada:
            return 0
        dt, self._dt = self._dt, 0
        v = [w, *self.u]
        J = [dt * self.g[k] * (v[k].astype(np.float64) - v[k + 1]) for k in range(self.N - 1)]
        n = 0
        for k in range(self.N):
            d = np.zeros(w.shape)
            if k > 0:
                d += J[k - 1] / self.C[k]
            if k < self.N - 1 and self.t >= self.habilita[k]:
                d -= J[k] / self.C[k]
            m = np.abs(d) >= self.resolucion
            c = int(m.sum())
            if c:
                v[k] += (d * m).astype(v[k].dtype)
                n += c
        return n
