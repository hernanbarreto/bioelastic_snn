"""El camino: dos formas de llegar, y una es más corta (registro 2.5, resolver y después resolver mejor).

Un pasillo de casillas. Se sale siempre de A y se llega a B por cualquiera de las dos puntas: a CORTO pasos por un lado y a LARGO por el otro. Llegar paga lo mismo
por las dos. Con el corto cerrado hay una pared en la mitad de ese tramo: empujar contra ella no mueve. Un intento es una salida de A; si en LIMITE pasos no llega,
es un fallo, cuesta y vuelve a A.

Lo que ve: en qué casilla está, y dos líneas más, una encendida con el corto abierto y otra con el corto cerrado. Nadie le dice qué quieren decir ni qué hacer.
Símbolo: del lado corto, en A, en la primera mitad del largo o en la segunda; al salir, ninguno.
Economía: la de atrapar. `por`: por dónde terminó cada intento, c el corto, l el largo, x no llegó.
Controles programados: el que lee la señal y va por el más corto que esté abierto, y el conforme, que una vez que llega por un lado no cambia.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

CORTO, LARGO = 4, 12
LIMITE = 2 * LARGO
CASILLAS = CORTO + LARGO - 1
LINEAS = CASILLAS + 2


@dataclass(frozen=True)
class ConfigCamino:
    E0: float = 0.5
    E_max: float = 0.7
    basal: float = 0.0004
    por_spike: float = 1.0e-6
    por_sinapsis: float = 4.0e-8
    pago_acierto: float = 0.05
    costo_error: float = 0.1


class ObsCamino(NamedTuple):
    lugar: int              # pasos desde A: negativo hacia el corto
    cerrado: bool
    E: float
    nuevo: bool
    r: float                # 1 llegó, -1 no llegó, 0 sigue


class MundoCamino:
    def __init__(self, cfg: ConfigCamino, cerrado: bool = False):
        self.cfg, self.cerrado = cfg, bool(cerrado)
        self.t = self._t0 = 0
        self.E = float(cfg.E0)
        self.gasto = 0.0
        self.por: list[str] = []
        self.gastado: list[float] = []      # y lo gastado hasta ahí
        self._obs = ObsCamino(0, self.cerrado, self.E, True, 0.0)

    def observar(self) -> ObsCamino:
        return self._obs

    def paso(self, accion: int, spikes: float = 0.0, sinapsis: float = 0.0) -> ObsCamino:
        c, x = self.cfg, self._obs.lugar
        self.t += 1
        g = c.basal + c.por_spike * spikes + c.por_sinapsis * sinapsis
        self.gasto += g
        self.E -= g
        y = x + int(accion) - 1
        if self.cerrado and min(x, y) == -CORTO // 2 - 1 and x != y:         # la pared, entre las casillas -CORTO/2 y -CORTO/2 - 1
            y = x
        r = 1.0 if y in (-CORTO, LARGO) else -1.0 if self.t - self._t0 >= LIMITE else 0.0
        if r != 0.0:
            self.E += c.pago_acierto if r > 0 else -c.costo_error
            self.por.append("x" if r < 0 else "c" if y < 0 else "l")
            self.gastado.append(self.gasto)
            self._t0, y = self.t, 0
        self.E = float(min(self.E, c.E_max))
        self._obs = ObsCamino(y, self.cerrado, self.E, r != 0.0, r)
        return self._obs


def codificar(o: ObsCamino) -> np.ndarray:
    x = np.zeros(LINEAS)
    x[o.lugar + CORTO - 1] = 1.0
    x[CASILLAS + int(o.cerrado)] = 1.0
    return x


def simbolo(o: ObsCamino) -> int:
    return -1 if o.nuevo else 0 if o.lugar < 0 else 1 if o.lugar == 0 else 2 if o.lugar <= LARGO // 2 else 3


def control(o: ObsCamino) -> int:
    """El que lee la señal: por el más corto de los que están abiertos."""
    return 2 if o.cerrado else 0
