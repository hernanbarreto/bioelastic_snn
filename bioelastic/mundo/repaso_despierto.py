"""Memoria reciente del mundo para el repaso despierto (README 6.25; candidata, H1).

Es un buffer episódico chico de transiciones recientes que guarda el mundo, del lado de la interfaz y no
en el cerebro: lo que la red vivió en los últimos `largo` pasos (la entrada que recibió, el acto, el
sesgo innato y la temperatura con que eligió, la recompensa que siguió, la ganancia del momento y el
símbolo que llegó). Cuando el cerebro pide repasar (`CerebroTasas.quiere_repasar`, por necesidad: algo lo
sorprendió), el mundo le re-presenta las transiciones, la más reciente primero, y el cerebro se re-expone
con sus propias reglas locales (`CerebroTasas.repasar`). Es la función del repaso de las ondas agudas
en vigilia (Foster y Wilson 2006): secuencias recién vividas, en orden inverso, justo después de un
resultado inesperado.

Uso desde la interfaz de un mundo (pong.AgentePong, juegos.AgenteCerebro, agente.Agente):

    memoria = MemoriaReciente.para(red)          # None si el cerebro no repasa
    ...
    red.aprender(delta, ganancia)
    memoria.tras_aprender(red, x, r, ganancia)    # cierra la transición anterior y repasa si hace falta
    a = red.actuar(sesgo, temperatura)
    memoria.tras_actuar(x, sesgo, temperatura, a) # abre la transición de este paso
"""
from __future__ import annotations

from collections import deque

import numpy as np


class Transicion:
    __slots__ = ("x", "a", "sesgo", "T", "r", "gan", "simbolo", "valido", "x_sig")

    def __init__(self, x: np.ndarray, a: int, sesgo: np.ndarray, T: float):
        self.x, self.a, self.sesgo, self.T = x, int(a), sesgo, float(T)
        self.r = self.gan = 0.0
        self.simbolo, self.valido = 0, False
        self.x_sig = None


class MemoriaReciente:
    def __init__(self, largo: int):
        self.largo = int(largo)
        self.tr: deque = deque(maxlen=self.largo)
        self._abierta: Transicion | None = None

    @classmethod
    def para(cls, red) -> "MemoriaReciente | None":
        rd = getattr(red, "rd", None)
        return cls(rd["largo"]) if rd else None

    def vaciar(self) -> None:
        self.tr.clear()
        self._abierta = None

    def tras_actuar(self, x: np.ndarray, sesgo, temperatura: float, a: int) -> None:
        self._abierta = Transicion(np.array(x, np.float64), a, np.array(sesgo, np.float64), temperatura)

    def tras_aprender(self, red, x: np.ndarray, r: float, ganancia: float) -> int:
        """Cierra la transición del paso anterior con lo que llegó en este (recompensa, ganancia,
        símbolo y entrada nueva) y, si el cerebro lo pide, le re-presenta las últimas. Devuelve cuántas
        se repasaron. Dormido, el cerebro no vive transiciones: la memoria se vacía."""
        if getattr(red, "durmiendo", False):
            self.vaciar()
            return 0
        t = self._abierta
        if t is not None:
            t.r, t.gan = float(r), float(ganancia)
            t.simbolo, t.valido = red.ultimo_resultado
            t.x_sig = np.array(x, np.float64)
            self.tr.append(t)
            self._abierta = None
        if not self.tr:
            return 0
        n = red.quiere_repasar()
        if not n:
            return 0
        lista = list(self.tr)[-n:][::-1]
        red.repasar(lista)
        return len(lista)
