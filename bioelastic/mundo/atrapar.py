"""Atrapar (Catch, el juego de bsuite: Osband et al. 2020) como mundo de premio denso no usado para diseñar nada (README, El
silencio de la vida). La interfaz, la economía y los umbrales se fijaron antes de correrlo.

Una pelota cae una fila por paso desde una columna al azar en una grilla de 10 x 5; la paleta, en la última fila, se
mueve una columna a la izquierda, se queda o va a la derecha. Cada caída dura 9 pasos y siempre paga o cuesta.

Economía: la de Breakout, +0.05 al atrapar y -0.1 al errar, con el mismo costo por paso. Interfaz: la columna de la
pelota relativa a la paleta (9 sitios) con la cercanía vertical como tasa, como en Pong; la columna de la paleta (5) y la
copia eferente. Símbolo: de qué lado queda la pelota en el paso siguiente (izquierda, encima, derecha).
Control programado: ir hacia la columna de la pelota.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

FILAS, COLS = 10, 5
IZQ, NADA, DER = 0, 1, 2
N_ACTOS = 3


@dataclass(frozen=True)
class ConfigAtrapar:
    E0: float = 0.5
    E_max: float = 0.7
    basal: float = 0.0004
    por_spike: float = 1.0e-6
    por_sinapsis: float = 4.0e-8
    pago_acierto: float = 0.05
    costo_error: float = 0.1
    viento: int = 0             # cada cuántos pasos de la caída el viento corre la paleta una columna a la izquierda (0: nunca). Con 2, seguir a la
    #                             pelota alcanza, y pide ir a la derecha muchas más veces que a la izquierda


class ObsAtrapar(NamedTuple):
    fila: int
    col: int
    paleta: int
    E: float
    nuevo: bool
    r_juego: float
    fin: bool
    corte: bool
    antes: object


class MundoAtrapar:
    salto = 1               # cuántas columnas mueve cada acto
    esquiva = False         # con True se ve lo mismo y gana quien termina a dos columnas o más: hay que apartarse (README 6.41)

    def __init__(self, cfg: ConfigAtrapar, semilla: int):
        self.cfg = cfg
        self.rng = np.random.default_rng([semilla, 9191])
        self.t = 0
        self.E = float(cfg.E0)
        self.gasto = 0.0
        self.episodios: list[list] = []
        self._t0 = 0
        self._obs = self._nueva(0.0, False, None)

    def _nueva(self, r: float, fin: bool, antes) -> ObsAtrapar:
        return ObsAtrapar(0, int(self.rng.integers(COLS)), COLS // 2, self.E, True, r, fin, False, antes)

    def observar(self) -> ObsAtrapar:
        return self._obs

    def paso(self, accion: int, spikes: float = 0.0, sinapsis: float = 0.0) -> ObsAtrapar:
        c, o = self.cfg, self._obs
        self.t += 1
        g = c.basal + c.por_spike * spikes + c.por_sinapsis * sinapsis
        self.gasto += g
        self.E -= g
        sopla = c.viento > 0 and (o.fila + 1) % c.viento == 0
        p = int(np.clip(o.paleta + self.salto * (int(accion) - 1) - int(sopla), 0, COLS - 1))
        fila = o.fila + 1
        fin = fila == FILAS - 1
        r = 0.0
        if fin:
            r = 1.0 if (abs(p - o.col) >= 2 if self.esquiva else p == o.col) else -1.0
            self.E += c.pago_acierto if r > 0 else -c.costo_error
        self.E = float(min(self.E, c.E_max))
        if fin:
            self.episodios.append([self._t0, self.t, r, self.t - self._t0, True])
            self._t0 = self.t
            self._obs = self._nueva(r, True, ObsAtrapar(fila, o.col, p, self.E, False, r, True, False, None))
        else:
            self._obs = ObsAtrapar(fila, o.col, p, self.E, False, r, False, False, None)
        return self._obs


N_SENTIDOS = (2 * COLS - 1) + COLS + N_ACTOS


def codificar(o: ObsAtrapar, accion_previa: int) -> np.ndarray:
    x = np.zeros(N_SENTIDOS)
    x[o.col - o.paleta + COLS - 1] = (1 + o.fila) / FILAS
    x[2 * COLS - 1 + o.paleta] = 1.0
    if accion_previa >= 0:
        x[3 * COLS - 1 + accion_previa] = 1.0
    return x


def simbolo(o: ObsAtrapar) -> int:
    return -1 if o.nuevo else 1 + int(np.sign(o.col - o.paleta))


class Interfaz:
    N_SENTIDOS = N_SENTIDOS
    N_ACTOS = N_ACTOS
    OPUESTOS = ((0, 2),)          # qué actos se oponen, atrás y adelante: lo sabe el cuerpo (cerebro.con_cuerpo)
    ACTO_REPOSO = NADA
    codificar = staticmethod(codificar)
    simbolo = staticmethod(simbolo)


class AgenteSeguidor:
    aprende = False
    spikes = sinapsis = 0

    def paso(self, o: ObsAtrapar) -> int:
        return 1 + int(np.sign(o.col - o.paleta))


class AgenteQueEsquiva:
    """Va al borde más lejos de lo que cae."""
    aprende = False
    spikes = sinapsis = 0

    def paso(self, o: ObsAtrapar) -> int:
        return 1 + int(np.sign((0 if o.col >= COLS // 2 else COLS - 1) - o.paleta))
