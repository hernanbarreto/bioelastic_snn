"""Cuerpo: las variables que la red siente pero no puede escribir.

El cuerpo está sellado. Sólo el mundo, dentro de `with cuerpo.escritura(llave)`, puede cambiar sus
campos; la llave es un objeto privado del mundo que el agente nunca recibe. El agente sólo ve
`Interocepcion`, una tupla inmutable de copias.

Variables:
  E          energía en sangre, [0, E_max]; baja con el gasto real (spikes, sinapsis, movimiento,
             metabolismo basal, reparación, desintoxicación) y sube al absorber lo comido.
  H          integridad del tejido, [0, 1]; baja con el daño (dolor inmediato), se repara con energía.
  T          carga tóxica en sangre, [0, T_letal]; sube al absorber toxina (malestar tardío).
  intestino  dos compartimentos (estómago -> intestino -> sangre) de energía y de toxina: la
             absorción llega con demora y forma de campana, no en el momento de comer.
  dolor      daño de este paso (inmediato).
  malestar   toxina absorbida en este paso (tardío respecto de la ingesta).
  absorbido  energía absorbida en este paso (la "confirmación tardía" post-ingestiva).
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import NamedTuple

import numpy as np

N_SABORES = 4


class Interocepcion(NamedTuple):
    """Lo que el cuerpo le cuenta al cerebro. Inmutable: son copias de floats."""
    E: float
    H: float
    T: float
    lleno: float        # contenido intestinal total (energía + toxina)
    dolor: float
    malestar: float
    absorbido: float


class EscrituraProhibida(AttributeError):
    pass


class Cuerpo:
    __slots__ = ("_llave", "_abierto", "E", "H", "T", "est_E", "int_E", "est_T", "int_T",
                 "dolor", "malestar", "absorbido", "edad", "vivo", "causa", "reproducciones",
                 "aliento", "aliento_edad", "E_max", "T_letal")

    def __init__(self, llave: object, E0: float, E_max: float = 1.0, T_letal: float = 1.0):
        object.__setattr__(self, "_llave", llave)
        object.__setattr__(self, "_abierto", False)
        with self.escritura(llave):
            self.E = float(E0)
            self.H = 1.0
            self.T = 0.0
            self.est_E = 0.0
            self.int_E = 0.0
            self.est_T = 0.0
            self.int_T = 0.0
            self.dolor = 0.0
            self.malestar = 0.0
            self.absorbido = 0.0
            self.edad = 0
            self.vivo = True
            self.causa = ""
            self.reproducciones = 0
            self.aliento = -1          # último sabor comido (lo huele un congénere cercano)
            self.aliento_edad = 10 ** 9
            self.E_max = float(E_max)
            self.T_letal = float(T_letal)

    def __setattr__(self, k, v):
        if not object.__getattribute__(self, "_abierto"):
            raise EscrituraProhibida(f"el cuerpo sólo lo escribe el mundo ({k})")
        object.__setattr__(self, k, v)

    @contextmanager
    def escritura(self, llave: object):
        if llave is not object.__getattribute__(self, "_llave"):
            raise EscrituraProhibida("llave incorrecta")
        object.__setattr__(self, "_abierto", True)
        try:
            yield self
        finally:
            object.__setattr__(self, "_abierto", False)

    def contenido_energia(self) -> float:
        """Energía total del cuerpo: sangre + intestino (para el balance)."""
        return self.E + self.est_E + self.int_E

    def interocepcion(self) -> Interocepcion:
        return Interocepcion(float(self.E), float(self.H), float(self.T),
                             float(self.est_E + self.int_E + self.est_T + self.int_T),
                             float(self.dolor), float(self.malestar), float(self.absorbido))


def impulso(E: float, H: float, T: float, E_eq: float, n: float, m: float,
            w_H: float, w_T: float) -> float:
    """D(H) = (sum_i w_i |h*_i - h_i|^n)^(1/m), Keramati y Gutkin 2014, ec. 1.

    Puntos de equilibrio: E_eq (genético), integridad 1, toxina 0."""
    s = abs(E_eq - E) ** n + w_H * abs(1.0 - H) ** n + w_T * abs(T) ** n
    return float(s ** (1.0 / m))
