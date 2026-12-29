"""Buscar: llevar el cuerpo hasta un blanco en una grilla de una o dos dimensiones, con dos actos opuestos por eje y uno de quedarse
(README 6.39). Existe para ver si el marco propio sirve con más de dos actos opuestos y más de una dimensión.

El cuerpo empieza en el centro y el blanco en un lugar al azar; a los `largo` pasos paga, por eje,
si están en el mismo lugar, y si no, cuesta. El intento es un acierto si están juntos en todos los ejes. Con
`deriva`, el blanco además da un paso solo de vez en cuando, y por eso no alcanza con contar los propios actos.

Lo que se ve, por eje: dónde está el blanco respecto del cuerpo (2 L - 1 líneas) y dónde está el cuerpo (L). La economía es la de atrapar. No hay
ningún símbolo. Actos: 0 quedarse; 1 y 2, atrás y adelante en el primer eje; 3 y 4, en el segundo.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

L = 5
N_ACTOS = 5
N_OJO = 90
LINEAS_EJE = 3 * L - 1
BASAL, POR_SPIKE, POR_SINAPSIS, PAGA, CUESTA, E_MAX = 0.0004, 1.0e-6, 4.0e-8, 0.05, 0.1, 0.7


class Obs(NamedTuple):
    lineas: np.ndarray
    E: float
    intento: int            # 1 acierto, 0 fallo, -1 si en este paso no terminó un intento


@dataclass(frozen=True)
class ConfigBuscar:
    """Lo que el núcleo en Rust deja elegir: los dos ejes en juego y el dibujo desde la primera línea."""
    largo: int = 9
    deriva: float = 0.1
    E0: float = 0.5
    muda: int = 0           # solo en el núcleo: desde ese paso la escena se dibuja en las líneas 44 en adelante, sin aviso


class MundoBuscar:
    """ejes: cuáles están en juego, (0,), (1,) o (0, 1). desde: la primera línea del ojo. espejo: los actos de cada eje, cambiados."""

    def __init__(self, semilla: int, ejes=(0, 1), desde: int = 0, largo: int = 9, deriva: float = 0.1, espejo: bool = False, E0: float = 0.5):
        if desde + LINEAS_EJE * 2 > N_OJO:
            raise ValueError("no entra en el ojo desde esa línea")
        self.ejes, self.desde, self.largo, self.deriva, self.espejo = tuple(ejes), int(desde), int(largo), float(deriva), bool(espejo)
        self.rng = np.random.default_rng([semilla, 4242])
        self.t, self.E, self.intentos = 0, float(E0), []
        self._nuevo()

    def _nuevo(self) -> None:
        self.k = 0
        self.cuerpo, self.blanco = np.full(2, L // 2), np.full(2, L // 2)
        for e in self.ejes:
            self.blanco[e] = self.rng.integers(L)

    def observar(self, intento: int = -1) -> Obs:
        x = np.zeros(N_OJO)
        for e in self.ejes:
            i = self.desde + e * LINEAS_EJE
            x[i + self.blanco[e] - self.cuerpo[e] + L - 1] = 1.0
            x[i + 2 * L - 1 + self.cuerpo[e]] = 1.0
        return Obs(x, self.E, intento)

    def control(self) -> int:
        for e in self.ejes:
            d = int(np.sign(self.blanco[e] - self.cuerpo[e]))
            if d:
                return 1 + 2 * e + int((d > 0) != self.espejo)
        return 0

    def paso(self, a: int, spikes: float = 0.0, sinapsis: float = 0.0) -> Obs:
        self.t += 1
        self.k += 1
        self.E -= BASAL + POR_SPIKE * spikes + POR_SINAPSIS * sinapsis
        if a > 0 and (a - 1) // 2 in self.ejes:
            d = 1 if (a - 1) % 2 else -1
            e = (a - 1) // 2
            self.cuerpo[e] = min(L - 1, max(0, self.cuerpo[e] + (-d if self.espejo else d)))
        r = -1
        if self.k >= self.largo:
            r = int(all(self.cuerpo[e] == self.blanco[e] for e in self.ejes))
            for e in self.ejes:             # cada eje paga o cuesta su parte: si pagara solo el conjunto, no habría de dónde empezar
                self.E += (PAGA if self.cuerpo[e] == self.blanco[e] else -CUESTA) / len(self.ejes)
            self.intentos.append((self.t, r))
            self._nuevo()
        elif self.deriva > 0 and self.rng.random() < self.deriva:
            e = self.ejes[int(self.rng.integers(len(self.ejes)))]
            self.blanco[e] = min(L - 1, max(0, self.blanco[e] + (1 if self.rng.random() < 0.5 else -1)))
        self.E = min(self.E, E_MAX)
        return self.observar(r)


class Interfaz:
    """La de `juegos.AgenteCerebro`, sin símbolo."""

    ACTO_REPOSO, N_ACTOS, N_SENTIDOS = 0, N_ACTOS, N_OJO + N_ACTOS
    OPUESTOS = ((1, 2), (3, 4))          # qué actos se oponen, atrás y adelante: lo sabe el cuerpo (cerebro.con_cuerpo)

    @staticmethod
    def codificar(o: Obs, accion_previa: int) -> np.ndarray:
        x = np.zeros(N_OJO + N_ACTOS)
        x[:N_OJO] = o.lineas
        if accion_previa >= 0:
            x[N_OJO + accion_previa] = 1.0
        return x

    @staticmethod
    def simbolo(o: Obs) -> int:
        return -1
