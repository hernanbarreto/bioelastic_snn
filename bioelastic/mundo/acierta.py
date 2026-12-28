"""Cuánto acierta una rama en lo suyo, y si lo que pasa ahora se explica mejor con que ya no sirve (candidata; ramas.py, juzga=True).

Dos situaciones que se ven iguales solo se distinguen por lo que pasa: un juego y su espejo, la calle abierta y la cerrada. Cada resultado es un cobro o un fallo, los
mismos que cuenta la suficiencia. No hay etiqueta ni modelo del mundo.

  suya       la media de los últimos veinte resultados, sin los veinte más nuevos, para que un cambio no se compare consigo mismo. Lleva un cobro y un fallo de más:
             con pocos resultados no puede ser 0 ni 1, y una rama nueva, de la que no se sabe nada, vale 0.5;
  sirve      acierta más que una nueva. Lo que no sirve no se protege ni se prueba;
  vive       en lo suyo: cuánto mejor explica lo que pasa una tasa peor que 0.5 que la propia, desde cualquier momento en que haya podido cambiar (el estadístico de
             Shiryaev y Roberts, promediado sobre veinte tasas peores). Avisa cuando pasa de veinte veces los resultados que lleva: a lo sumo una falsa alarma cada
             veinte veces lo vivido, si los resultados fueran independientes. No lo son: hay rachas, y el aviso llega en el peor momento de una. Por eso lo confirma
             con los que siguen, contados de nuevo y sin dejar de aprender;
  a_prueba   lo mismo desde que se abrió. Veinte a uno en contra la descarta.

Que un juego se ponga más difícil no lo hace otro: por eso lo peor es servir menos que una nueva, y no acertar menos que antes.
"""
from __future__ import annotations

import copy
from collections import deque

VEINTE = 20


class Acierta:
    __slots__ = ("duda", "espera", "l", "n", "p", "r")

    def __init__(self):
        self.p = self.n = 0.0
        self.espera: deque = deque()            # los más nuevos, que todavía no cuentan
        self.r = [0.0] * VEINTE                 # por cada tasa peor: cuánto mejor explica lo que pasa desde que pudo haber cambiado
        self.l = [1.0] * VEINTE                 # y desde que está a prueba
        self.duda = 0                           # resultados que faltan para confirmar un aviso

    def copia(self) -> Acierta:
        q = copy.copy(self)
        q.espera, q.r, q.l = deque(self.espera), list(self.r), list(self.l)
        return q

    def abre(self) -> None:
        self.espera.clear()
        self.r, self.l, self.duda = [0.0] * VEINTE, [1.0] * VEINTE, 0

    @property
    def suya(self) -> float:
        n = min(self.n, float(VEINTE))
        return (n * self.p + 1.0) / (n + 2.0)

    @property
    def sirve(self) -> bool:
        return self.suya > 0.5

    def _razones(self, bien: bool) -> list[float]:
        p = self.suya
        peores = [min(p, 0.5) * (j + 0.5) / VEINTE for j in range(VEINTE)]
        return [q / p for q in peores] if bien else [(1.0 - q) / (1.0 - p) for q in peores]

    def a_prueba(self, bien: bool) -> bool | None:
        """Un resultado más. True: es la de esto. False: no lo es. None: todavía no se sabe."""
        self.l = [v * k for v, k in zip(self.l, self._razones(bien))]
        m = suma(self.l) / VEINTE
        return False if m > VEINTE else True if m < 1.0 / VEINTE else None

    @property
    def parecida(self) -> bool:
        """A prueba: lo que pasa se parece más a lo suyo que a otra cosa."""
        return suma(self.l) < VEINTE

    def vive(self, bien: bool) -> bool:
        """Un resultado más en lo suyo. Devuelve si dejó de serlo."""
        self.r = [(1.0 + v) * k for v, k in zip(self.r, self._razones(bien))]
        m = suma(self.r)
        self.espera.append(bien)
        if len(self.espera) > VEINTE:
            self.n += 1.0
            self.p += max(1.0 / VEINTE, 1.0 / self.n) * (float(self.espera.popleft()) - self.p)
        if self.duda > 0:
            self.duda -= 1
            q = self.a_prueba(bien)
            if q is False:
                return True
            if q:
                self.duda = 0
            if self.duda == 0:
                self.r = [0.0] * VEINTE
        elif self.n >= VEINTE and m / VEINTE > VEINTE * self.n:
            self.duda, self.l = VEINTE, [1.0] * VEINTE
        return False


def suma(v: list[float]) -> float:
    """En orden y sin compensar, como en el núcleo."""
    m = 0.0
    for x in v:
        m += x
    return m
