"""Probar por turnos lo que ya sabe (candidata; ramas = {..., "turnos": True}; README 6.41).

Lo que transfiere a un problema nuevo es cómo el actor lee el marco propio (marco.py), y la rama nueva trae el de la última experiencia. Si ese no
sirve, le va peor que a una red recién nacida. Acá, mientras pierde, prueba también lo que saben las otras ramas:
  * entre un cobro o un golpe y el siguiente actúa una sola experiencia: la rama abierta pone en su lectura del marco los pesos de esa otra. Nada
    más cambia, y nada de lo guardado se toca;
  * el resultado se le anota a la que actuaba, tanto como el marco ubicaba lo que se veía: con líneas nuevas, al principio no dice nada de nadie;
  * empieza a buscar cuando abrió una rama o venía cobrando, y pierde dos veces seguidas o viene perdiendo más de lo que cobra. Tras cada pérdida
    sigue la que más cobró de lo que probó;
  * la que cobra `SEGUIDAS` veces seguidas pasa a ser lo propio; la que pierde otras tantas queda afuera de esta búsqueda. Si no queda ninguna, tampoco
    la que traía, empieza de cero en el marco y no busca más. Quien no vivió otra cosa no tiene entre qué elegir, y nada cambia.
Con turnos="nuevo" cambian dos cosas. Lo propio que ya cobró SEGUIDAS veces seguidas en esta rama queda probado: si después pierde, es que el juego se puso
difícil, y no se busca otra cosa hasta abrir otra rama. Sin eso, en el Pong que evoluciona cada racha mala abría una búsqueda que terminaba borrando lo
que leía del marco, 220 veces en 25 de 30 vidas. Y solo empiezan si lo que se ve no es lo normal de ninguna otra guardada: si lo es, buscar entre ellas es de las ramas (ramas.py).
SEGUIDAS = 5 se eligió en 40 vidas de diseño; con 8 dio casi lo mismo, y con 3 descartaba también a la que sirve, que falla mientras se forman las
coordenadas. Descartar a cada una según lo que acertaba cuando se guardó anduvo peor, por lo mismo.
"""
from __future__ import annotations

import numpy as np

SEGUIDAS = 5


class Turnos:
    def __init__(self, desde: int, escala: float, nuevo: bool = False):
        self.nuevo = bool(nuevo)
        self.desde, self.escala = int(desde), float(escala)         # la primera columna del marco en el actor, y cuánto pesa el marco
        self.activa = None          # la rama que tiene el turno; None, lo propio
        self.busca = False
        self.olvidar()

    def olvidar(self) -> None:
        """Nadie tiene el turno ni nada anotado."""
        self.activa, self.cuenta = None, {}         # por id de rama (None, lo propio): cobró, perdió, y pérdidas seguidas
        self.ve, self.bien, self.mal = 0.0, 0, 0

    def abrir(self) -> None:
        self.olvidar()
        self.busca = True

    def _de(self, r) -> list:
        return self.cuenta.setdefault(None if r is None else r.clave, [0.0, 0.0, 0])

    def actua(self, w: np.ndarray, phi: np.ndarray, logit: np.ndarray) -> None:
        """La que tiene el turno reemplaza a lo propio en el marco. w: los pesos del actor de la rama abierta."""
        l = [float(x) for x in phi[self.desde:]]
        for i in range(0, len(l), 3):               # cuánto a un lado está lo que manda, por cuánto se conoce esa línea
            self.ve = max(self.ve, max(l[i], l[i + 2]) - min(l[i], l[i + 1], l[i + 2]))
        if self.activa is not None:
            q = self.activa.pesos[0]
            for a in range(len(logit)):
                s = 0.0
                for x, b, c in zip(l, q[a, self.desde:], w[a, self.desde:]):
                    s += x * (float(b) - float(c))
                logit[a] += s

    def resultado(self, cobro: bool, pierde: bool, w: np.ndarray, R: list, abierta, conocida: bool = False) -> int:
        """Cobró o perdió. pierde: viene perdiendo más de lo que cobra. conocida: lo que ve es de otra guardada, y no se empieza. Devuelve cuántas sinapsis cambió."""
        v, self.ve = min(self.ve / self.escala, 1.0), 0.0
        c = self._de(self.activa)
        if cobro:
            c[0], c[2] = c[0] + v, 0
        else:
            c[1], c[2] = c[1] + v, c[2] + int(v > 0.5)
        self.bien, self.mal, n = (self.bien + 1, 0, 0) if cobro else (0, self.mal + 1, 0)
        if self.activa is not None and self.bien >= SEGUIDAS:
            w[:, self.desde:] = self.activa.pesos[0][:, self.desde:]
            self.cuenta[None], self.activa = list(c), None
            n = w[:, self.desde:].size
        if self.nuevo:
            self.busca = self.busca and self.bien < SEGUIDAS
        else:
            self.busca = self.busca or self.bien >= SEGUIDAS
        otras = [r for r in R if r is not abierta]
        if cobro or not self.busca or (conocida and self.activa is None) or not (pierde or self.mal >= 2) or not otras:
            return n
        mejor, valor = None, -1.0
        for r in [None, *otras]:
            c = self._de(r)
            x = (1.0 + c[0]) / (2.0 + c[0] + c[1])
            if c[2] < SEGUIDAS and x > valor:
                mejor, valor = r, x
        if valor < 0.0:             # ninguna sirve, tampoco la que traía
            w[:, self.desde:] = 0.0
            self.busca, n = False, w[:, self.desde:].size
        self.activa = mejor
        return n
