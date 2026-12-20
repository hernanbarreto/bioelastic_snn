"""Consolidación local por marcado y captura (etapa 5, primera prueba; README 3.8 y 6.7).

Cada sinapsis lleva, además de su peso w, tres variables propias:

  omega   la marca: la huella de su propio cambio reciente. Acumula u dw / eta, el producto del
          cambio que pidió la regla local (u, H3c) por el cambio que se aplicó (dw); es la integral
          de camino de la inteligencia sináptica (Zenke, Poole y Ganguli 2017) con la regla local en
          lugar del gradiente (-g ~ u / eta).
  Omega   la importancia consolidada: cuánto se resiste la sinapsis a alejarse de su valor
          consolidado.
  w_c     el valor consolidado (ancla).

El cambio que se aplica es el de la regla más un retorno al valor consolidado:

  dw = u - min(1, eta c Omega) (w - w_c)

La captura convierte la marca en importancia y fija el ancla:

  Omega <- Omega + max(omega, 0) / ((w - w_c)^2 + xi),   w_c <- w,   omega <- 0

La captura no la decide un aviso externo de cambio de tarea: la dispara la sorpresa, el mismo detector
de la compuerta g3 del cerebro (cerebro.py). El error de anticipación de cada presentación,
err = 1 - p(lo que llegó), alimenta una media rápida (tau_error) y una lenta (tau_lento). En modo
«consolidado», un error inesperado (rápida - lenta > delta) o alto (> theta + delta) devuelve al modo
«aprender»: esa transición es la captura. Es la analogía del marcado y captura sináptico (Frey y
Morris 1997; Redondo y Morris 2011) con el marcado conductual (Moncada y Viola 2007): la novedad
consolida lo que se aprendió antes.
"""
from __future__ import annotations

import numpy as np


class Sorpresa:
    """El detector de la compuerta g3 (cerebro.CerebroTasas): medias del error de anticipación y
    modo aprender/consolidado con histéresis. paso(err) devuelve True en la transición de
    consolidado a aprender (la sorpresa que dispara la captura)."""

    def __init__(self, K: int, theta: float = 0.7, delta: float = 0.05, tau_error: float = 100.0,
                 tau_lento: float = 1000.0):
        self.theta, self.delta = float(theta), float(delta)
        self.a_err, self.a_lento = 1.0 / float(tau_error), 1.0 / float(tau_lento)
        self.error = self.error_lento = 1.0 - 1.0 / K     # azar con K símbolos
        self.aprendiendo = True

    def paso(self, err: float) -> bool:
        self.error += self.a_err * (err - self.error)
        self.error_lento += self.a_lento * (err - self.error_lento)
        dif = self.error - self.error_lento
        antes = self.aprendiendo
        if self.aprendiendo:
            self.aprendiendo = not (self.error < self.theta and abs(dif) < self.delta)
        else:
            self.aprendiendo = self.error > self.theta + self.delta or dif > self.delta
        return (not antes) and self.aprendiendo


def error_de_anticipacion(o: np.ndarray, y, eps: float = 0.05) -> np.ndarray:
    """1 - p(y), con p = (o + eps) / (suma de o + K eps): la predicción del cerebro (cerebro.py)."""
    o = np.atleast_2d(np.asarray(o, np.float64))
    y = np.atleast_1d(y)
    p = (o[np.arange(len(y)), y] + eps) / (o.sum(1) + o.shape[1] * eps)
    return 1.0 - p


class MarcadoCaptura:
    """Marca, importancia y ancla por sinapsis, para los pesos W[l] y los sesgos b[l] de las capas
    dadas (las listas de la red, con None en el índice 0)."""

    def __init__(self, W, b, capas, c: float, xi: float):
        self.c, self.xi = float(c), float(xi)
        self.capas = list(capas)
        self.om = {l: np.zeros_like(W[l]) for l in self.capas}
        self.omb = {l: np.zeros_like(b[l]) for l in self.capas}
        self.Om = {l: np.zeros_like(W[l]) for l in self.capas}
        self.Omb = {l: np.zeros_like(b[l]) for l in self.capas}
        self.ref = {l: W[l].copy() for l in self.capas}
        self.refb = {l: b[l].copy() for l in self.capas}
        self.capturas = 0
        self._hay = False           # alguna importancia > 0 (si no, el retorno es cero)

    def _retorno(self, Om, w, ref, eta):
        k = (eta * self.c) * Om
        np.minimum(k, 1.0, out=k)
        k *= w - ref
        return k

    def cambio(self, l: int, w: np.ndarray, u: np.ndarray, eta: float, sesgo: bool = False) -> np.ndarray:
        """El cambio a aplicar, dado el que pide la regla (u): la regla más el retorno al valor
        consolidado. No modifica u; la marca se actualiza después con marcar(), con el cambio que de
        verdad se aplicó."""
        Om, ref = (self.Omb[l], self.refb[l]) if sesgo else (self.Om[l], self.ref[l])
        return u - self._retorno(Om, w, ref, eta) if self._hay else u

    def marcar(self, l: int, u: np.ndarray, dw: np.ndarray, eta: float, sesgo: bool = False) -> None:
        om = self.omb[l] if sesgo else self.om[l]
        om += u * dw * (1.0 / eta)

    def capturar(self, W, b) -> int:
        """Convierte la marca en importancia y fija el ancla. Devuelve cuántas sinapsis cambiaron
        su importancia (se cobran como cambios sinápticos en el mundo)."""
        n = 0
        for l in self.capas:
            for om, Om, ref, w in ((self.om[l], self.Om[l], self.ref[l], W[l]),
                                   (self.omb[l], self.Omb[l], self.refb[l], b[l])):
                pos = np.maximum(om, 0.0)
                n += int(np.count_nonzero(pos))
                Om += pos / ((w - ref) ** 2 + self.xi)
                ref[...] = w
                om[...] = 0.0
        self.capturas += 1
        self._hay = self._hay or n > 0
        return n
