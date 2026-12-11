"""Variables vitales: los recursos propios de la red, que la red siente pero no puede escribir.

El mundo de la red es digital y no hay cuerpo físico. Lo que se conserva es la función: variables
de las que depende la existencia, que sólo el mundo escribe.

  E          energía de cómputo, [0, E_max]. Baja con cada spike, cada actualización sináptica,
             cada acto (cambiar de fuente, apostar, guardar, reorganizar) y con el mantenimiento de
             la memoria ocupada. Sube cuando se liquidan los pagos del mundo.
  memoria    capacidad de memoria explícita (un banco de entradas clave -> valor que vive en el
             mundo). Se ocupa al guardar y se libera al reorganizar. Ocupada cuesta energía.
  C          corrupción de datos, >= 0. La dejan los datos envenenados con demora; mientras dura
             cuesta energía de reparación y corrompe entradas de la memoria.
  liquidación  dos etapas (pendiente -> en curso -> E): el pago de una apuesta llega con demora y
             forma de campana, no en el momento de apostar (análogo post-ingestivo; Grove 2022).
  corrupción latente  dos etapas más lentas (malestar tardío; Garcia y Koelling 1966).
  dolor      energía perdida de golpe en este paso (ataque a la fuente atendida).
  malestar   corrupción que se vuelve efectiva en este paso.
  absorbido  pago liquidado en este paso.

Morir es quedarse sin energía (o llegar a la edad máxima).

El registro está sellado: sólo el mundo, con su llave privada, puede cambiar sus campos.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import NamedTuple

N_FIRMAS = 4


class Interocepcion(NamedTuple):
    """Lo que los recursos le reportan a la red. Inmutable: son copias de floats."""
    E: float
    ocupacion: float     # memoria ocupada / capacidad
    C: float
    pendiente: float     # pago y corrupción en tránsito
    dolor: float
    malestar: float
    absorbido: float


class EscrituraProhibida(AttributeError):
    pass


class Vitales:
    __slots__ = ("_llave", "_abierto", "E", "C", "liq1", "liq2", "cor1", "cor2", "memoria", "capacidad",
                 "dolor", "malestar", "absorbido", "edad", "vivo", "causa", "reproducciones",
                 "aliento", "aliento_edad", "E_max")

    def __init__(self, llave: object, E0: float, E_max: float = 1.0, capacidad: int = 64):
        object.__setattr__(self, "_llave", llave)
        object.__setattr__(self, "_abierto", False)
        with self.escritura(llave):
            self.E = float(E0)
            self.C = 0.0
            self.liq1 = 0.0
            self.liq2 = 0.0
            self.cor1 = 0.0
            self.cor2 = 0.0
            self.memoria = {}          # (fuente, previo, actual) -> [siguiente, último uso, inválida]
            self.capacidad = int(capacidad)
            self.dolor = 0.0
            self.malestar = 0.0
            self.absorbido = 0.0
            self.edad = 0
            self.vivo = True
            self.causa = ""
            self.reproducciones = 0
            self.aliento = -1          # firma del último acuse (la percibe otro agente en la misma fuente)
            self.aliento_edad = 10 ** 9
            self.E_max = float(E_max)

    def __getstate__(self):
        return {k: object.__getattribute__(self, k) for k in self.__slots__}

    def __setstate__(self, estado):
        for k, v in estado.items():
            object.__setattr__(self, k, v)

    def __setattr__(self, k, v):
        if not object.__getattribute__(self, "_abierto"):
            raise EscrituraProhibida(f"los recursos sólo los escribe el mundo ({k})")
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
        """Energía del agente: disponible + pagos en liquidación (para el balance)."""
        return self.E + self.liq1 + self.liq2

    def ocupacion(self) -> float:
        return len(self.memoria) / max(self.capacidad, 1)

    def interocepcion(self) -> Interocepcion:
        return Interocepcion(float(self.E), float(self.ocupacion()), float(self.C),
                             float(self.liq1 + self.liq2 + self.cor1 + self.cor2),
                             float(self.dolor), float(self.malestar), float(self.absorbido))


def impulso(E: float, ocupacion: float, C: float, E_eq: float, M_eq: float, n: float, m: float,
            w_M: float, w_C: float) -> float:
    """D(H) = (sum_i w_i |h*_i - h_i|^n)^(1/m), Keramati y Gutkin 2014, ec. 1.

    Puntos de equilibrio: E_eq (genético); ocupación de memoria hasta M_eq (genético; por debajo
    no hay déficit: memoria libre no falta); corrupción 0."""
    s = abs(E_eq - E) ** n + w_M * max(0.0, ocupacion - M_eq) ** n + w_C * abs(C) ** n
    return float(s ** (1.0 / m))
