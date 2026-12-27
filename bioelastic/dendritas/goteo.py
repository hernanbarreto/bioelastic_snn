"""Repasar sin dormir (candidata, apagada): sueno = {..., "goteo": True}. El mismo hipocampo y la misma alarma del olvido, sin bloque.

La red no para para repasar. Sigue percibiendo, actuando y aprendiendo, y entre paso y paso repasa unos pocos episodios. Dos preguntas
separadas:

  cuánto    la tasa rho, repasos por evento de aprendizaje. La mueve la sonda del olvido de siempre, una cada n_sonda eventos: si lo ausente se
            está olvidando (N >= theta_on), rho se duplica, desde `inicial` hasta `maximo`; si no (N <= theta_off), baja a la mitad, y debajo de
            1/8 es 0. Entre los dos umbrales queda igual. La corteza solo olvida cuando cambia, así que repasar en proporción a lo que se
            aprende alcanza, y en calma, sin eventos, no se repasa.
  cuándo    lo que toca se anota en una cuota y se paga en cada paso, hasta por_paso (1 - hambre / reserva): con la reserva llena, diez; con un
            hambre de `reserva` o más, nada, y se debe. Repasar gasta, y así gasta solo lo que sobra: la energía se estaciona cerca de
            llena. Con reserva = 1 la red pagaba hasta la mitad de la energía, el hambre abría el aprendizaje, y repasaba el triple que
            el sueño (una vida de diseño). Es el hambre de ahora y no la prevista, que con cualquier gasto sin cobrar vale 1. Del «rato
            seguro» del sueño queda solo eso: no cortar una racha sobra, porque la red no deja de actuar.

En reposo, si quedó olvido sin reparar, cada paso cuenta como un evento hasta que rho llega a 0. Así termina lo que quedó pendiente, que es lo que
el sueño haría en un bloque, y después queda en calma.

Si repasó max_repasos seguidos a la tasa máxima y el olvido no baja, repasar no lo repara: la vigilancia se habitúa, como en el sueño.

Son tres números y dos reglas; no hay azar propio ni estado por sinapsis."""
from __future__ import annotations


class Goteo:
    def __init__(self, inicial: float = 1.0, maximo: float = 8.0, por_paso: int = 10, tope: int = 2000, reserva: float = 0.25):
        if not 0.0 < inicial <= maximo or por_paso < 1 or not 0.0 < reserva <= 1.0:
            raise ValueError("goteo: 0 < inicial <= maximo, por_paso >= 1 y reserva en (0, 1]")
        self.reserva = float(reserva)
        self.inicial, self.maximo, self.por_paso, self.tope = float(inicial), float(maximo), int(por_paso), int(tope)
        self.rho = 0.0              # repasos por evento
        self.cuota = 0.0            # repasos que debe
        self.al_maximo = 0          # repasos seguidos con la tasa máxima y el olvido sin bajar

    def sonda(self, N: float, theta_on: float, theta_off: float) -> bool:
        """El olvido N recién medido mueve la tasa. Devuelve si hay que habituarse."""
        if N >= theta_on:
            self.rho = min(self.maximo, max(self.inicial, 2.0 * self.rho))
            if self.al_maximo >= self.tope:
                self.al_maximo = 0
                self.rho *= 0.5
                return True
        else:
            self.al_maximo = 0
            if N <= theta_off:
                self.rho = 0.5 * self.rho if self.rho >= 0.25 else 0.0
        return False

    def evento(self, n: int = 1) -> None:
        """La red aprendió n muestras."""
        self.cuota = min(self.cuota + self.rho * n, float(self.tope))

    def toca(self, hambre: float = 0.0) -> int:
        """Repasos de este paso; salen de la cuota."""
        m = min(int(self.cuota), int(self.por_paso * max(0.0, 1.0 - hambre / self.reserva)))
        self.cuota -= m
        if self.rho >= self.maximo:
            self.al_maximo += m
        return m
