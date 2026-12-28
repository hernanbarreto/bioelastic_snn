"""Suficiencia: ¿lo que sé alcanza para lo que la vida me pide ahora? (README 2.5, regla 10)

El riesgo que motiva aprender es que lo que la red sabe deje de alcanzar, porque el desafío es nuevo o porque cambió el
entorno. La red no recibe un aviso de tarea ni el criterio del desafío. Lee tres cosas propias: su energía, lo que gastó en
el paso (sus spikes, sus sinapsis y el basal) y el tiempo.

    ingreso = cambio de energía + gasto propio

Es lo que el mundo le dio o le quitó, sin lo que ella misma gastó. Con ingreso > 0 cobró: un acierto. Un fallo es una de
dos cosas:
  golpe    el mundo le quitó energía (ingreso < 0);
  sequía   gastó sin cobrar el doble de lo que está en juego, el premio de un acierto o el costo de un fallo, el mayor: un
           hambre que lo que sabe no sacia. El doble, porque con la reserva casi llena lo cobrado se ve recortado. Cubre el
           mundo donde fallar no cuesta nada y solo falta el premio (MountainCar). Con el premio solo, quien viene de cobrar
           migajas en cada paso (CartPole) leía un fallo cada tres pasos al llegar a un mundo que paga de a ratos.
Ninguna de las dos mira cuánta energía hay: una red en deuda que no falla es suficiente, y una con la reserva llena que
falla no lo es. El hambre se sacia actuando con lo que se sabe.

Unidad de tiempo. Una oportunidad es el tiempo en que vivir cuesta lo mismo que fallar: u = (lo que cuesta un fallo) /
(gasto por paso). Con eso la tasa de fallos no tiene unidades: 0.05 fallos por oportunidad quiere decir que fallar pesa el
5 % de lo que cuesta vivir, en cualquier mundo y con cualquier escala de premios.

Decisión: la prueba secuencial de Wald entre dos tasas de fallo por oportunidad, `tasa` (no alcanza) y tasa / `razon`
(alcanza), con error `alfa` de los dos lados, puesta a vigilar en forma continua (el CUSUM de Page para un proceso de
Poisson). Cada fallo suma ln(razon) y cada oportunidad resta tasa - tasa / razon:
  abierta (aprende)       M = min(0, M + x); cierra con M <= -h
  cerrada (ya sabe)       A = max(0, A + x); abre con A >= h        h = ln((1 - alfa) / alfa)
Con 0.05, 10 y 0.05: cierra tras 65 oportunidades sin fallar (51 más por cada fallo en el medio) y abre con 2 fallos en
menos de 37 oportunidades. Las dos barreras separadas dan la histéresis.

Alerta (alerta=True). La sorpresa de la anticipación llega antes que el fallo: el mundo dejó de parecerse a lo esperado.
Sola no abre nada, porque un cambio que no hace fallar no obliga a aprender. Deja la vigilancia a mitad de camino, A >= h / 2
(el arranque adelantado de los CUSUM), y ahí un solo fallo alcanza.

Reposo atento (despierta="siempre" o "sin_pago"). Los fallos se leen en la energía. Donde no hay energía que contar no hay fallos, y una red en
reposo no aprendía nada de lo nuevo: tras saber Pong, 4 000 imágenes no le dejaban nada. Acá también la despierta fallar al anticipar, si se
sostiene. Suma, paso a paso, lo que el error de anticipación pasa de lo suyo, su media y su desvío medio, sin bajar de cero, y guarda hasta dónde
llegó esa suma: su marca. Si pasa el doble de la marca, y más de lo que puede dar un solo error, despierta. La marca se mide en
reposo: mientras aprende o practica cambia lo que anticipa, y de eso solo queda el último tramo, unos 1 000 pasos. Si se equivocó, sube hasta
ahí, y donde nada cambia los avisos se terminan. "sin_pago": solo donde no hay energía que contar; donde la hay deciden los fallos, y la vida es bit a
bit la misma que sin la pieza.
"""
from __future__ import annotations

import copy
import math
from collections import deque

import numpy as np


class Sorpresa:
    """El error de anticipación contra su propia variación. Una por rama."""

    def __init__(self, n_lineas: int, cada: int = 100, espera: int = 10, tau: float = 1000.0):
        self.a, self.cada, self.espera = 1.0 / float(tau), int(cada), int(espera)
        self.media = self.desvio = 0.0
        self.t = self.n = 0
        self.s = self.tramo = self.marca = 0.0
        self.cola: deque = deque()              # los tramos que todavía no cuentan, para que el cambio no se compare consigo mismo
        self.quieta = False                     # en el paso anterior no aprendía
        self.visto, self.van = np.zeros(n_lineas), 0      # lo que ve desde que empezó a sorprenderse

    def copia(self) -> Sorpresa:
        q = copy.copy(self)
        q.cola, q.visto = deque(self.cola), self.visto.copy()
        return q

    def paso(self, err: float, x: np.ndarray | None, quieta: bool) -> int:
        """x: lo que ve, o None si ahora no puede despertar y no hace falta. quieta: en reposo, sin aprender ni practicar. Devuelve las sinapsis que cuesta."""
        self.t += 1
        if quieta and not self.quieta:          # lo suyo es lo de los últimos tramos, y no lo de mientras aprendía
            self.marca = max(self.tramo, *self.cola, 0.0)
            self.s = self.tramo = 0.0
            self.cola.clear()
        self.quieta = quieta
        madura = self.n >= self.espera
        s = max(self.s + (err - self.media - self.desvio), 0.0) if self.t > self.cada else 0.0
        if s > 0.0 and x is not None:
            self.van += 1
            x = x / max(float(np.linalg.norm(x)), 1e-9)
            self.visto += (x - self.visto) / self.van
        else:
            self.van = 0
        self.s, self.tramo = s, max(self.tramo, s)
        if not quieta or not madura or s <= self.marca:       # lo que se sale de lo suyo no cambia lo que es suyo
            a = max(self.a, 1.0 / self.t)
            self.desvio += a * (abs(err - self.media) - self.desvio)
            self.media += a * (err - self.media)
        if self.t % self.cada == 0:
            self.cola.append(self.tramo)
            self.tramo = s
            if len(self.cola) > self.espera:
                v, self.n = self.cola.popleft(), self.n + 1
                if quieta:
                    self.marca = max(self.marca, v)
        return int(np.count_nonzero(x)) if s > 0.0 and x is not None else 0

    @property
    def avisa(self) -> bool:
        return self.quieta and self.n >= self.espera and self.s > max(2.0 * self.marca, 1.0)

    def avisada(self) -> np.ndarray:
        """Ya despertó: la marca sube hasta ahí. Devuelve lo que se veía."""
        v = self.visto.copy()
        self.marca = max(self.marca, self.s)
        self.s = self.tramo = 0.0
        self.van = 0
        self.cola.clear()
        return v


class Suficiencia:
    def __init__(self, tasa: float = 0.05, razon: float = 10.0, alfa: float = 0.05, sequia: float = 2.0,
                 tau_gasto: float = 1000.0, alerta: bool = False, despierta: str | None = None):
        if despierta not in (None, "siempre", "sin_pago"):
            raise ValueError(f"despierta {despierta!r}: siempre o sin_pago")
        self.despierta = despierta
        self.golpe = math.log(razon)
        self.pend = tasa - tasa / razon
        self.h = math.log((1.0 - alfa) / alfa)
        self.sequia = float(sequia)
        self.a_g = 1.0 / float(tau_gasto)
        self.alerta = bool(alerta)
        self.memoria = 1.0 - self.pend / self.golpe      # el premio se olvida en una ventana de apertura
        self.gasto = 0.0            # gasto propio por paso, media lenta
        self.premio = 0.0           # lo que paga un acierto: el mayor reciente
        self.costo = 0.0            # lo que cuesta un fallo, media de los últimos
        self.sin_cobrar = 0.0       # gastado desde el último acierto o fallo
        self.M = self.A = 0.0
        self.cerrada = False
        self.fallo = False
        self.ingreso = 0.0          # lo que el mundo dio o quitó en este paso, sin lo que la red gastó
        self.t = 0
        self.fallos = 0
        self.cambios: list[tuple[int, bool]] = []        # (paso, queda cerrada)

    @property
    def oportunidad(self) -> float:
        """Pasos en que vivir cuesta lo mismo que fallar."""
        s = self.costo if self.costo > 0 else self.premio
        return max(1.0, s / self.gasto) if self.gasto > 0 else 1.0

    def abrir(self) -> None:
        """Lo que ve la sorprende: deja el reposo sin haber fallado."""
        self.cerrada, self.fallo, self.A, self.M = False, False, 0.0, 0.0
        self.cambios.append((self.t, False))

    def paso(self, dE: float, gasto: float, sorpresa: bool = False) -> bool:
        """Un paso de vida. Devuelve si lo que sabe alcanza."""
        self.t += 1
        self.gasto += max(self.a_g, 1.0 / self.t) * (gasto - self.gasto)
        ingreso = self.ingreso = dE + gasto
        tol = 0.01 * gasto          # redondeo, no un umbral: los premios y los golpes son mucho mayores
        self.sin_cobrar += gasto
        pierde = 0.0
        if ingreso > tol:
            self.premio = max(ingreso, self.premio * self.memoria)
            self.sin_cobrar = 0.0
        elif ingreso < -tol:
            pierde = -ingreso
            self.sin_cobrar = 0.0
        elif self.premio > 0 and self.sin_cobrar > self.sequia * max(self.premio, self.costo):
            pierde = max(self.premio, self.costo)
            self.sin_cobrar = 0.0
        self.fallo = pierde > 0
        if self.fallo:
            self.fallos += 1
            self.costo = pierde if self.costo == 0 else self.costo + 0.1 * (pierde - self.costo)
        if self.premio <= 0:        # nunca cobró: no sabe nada
            return False
        x = (self.golpe if self.fallo else 0.0) - self.pend / self.oportunidad
        if self.cerrada:
            if self.alerta and sorpresa:
                self.A = max(self.A, 0.5 * self.h)
            self.A = max(0.0, self.A + x)
            if self.A >= self.h:
                self.cerrada, self.M = False, 0.0
                self.cambios.append((self.t, False))
        else:
            self.M = min(0.0, self.M + x)
            if self.M <= -self.h:
                self.cerrada, self.A = True, 0.0
                self.cambios.append((self.t, True))
        return self.cerrada
