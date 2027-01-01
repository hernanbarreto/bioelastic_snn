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
Con el examen (abajo, llena=True) el nivel de energía dice cuándo probarse, porque probarse es un riesgo, y sigue sin decir si alcanza: eso lo dicen los fallos.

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

Sin evidencia no se declara conforme (evidencia=True). Que lo que sabe alcanza lo dice contando cobros y fallos. Donde no hay energía que contar,
como un banco de imágenes, no puede saberlo, y una red en reposo no aprendía nada de lo nuevo. Si pasa sin energía el doble de lo que
suele pasar entre dos consecuencias, deja de creer que alcanza y vuelve a aprender, en una rama aparte (ramas.py, sin_energia). Donde hay energía
no cambia nada: la vida es bit a bit la misma. El doble es el mismo de la sequía.

Su propio nivel (candidatas; propio, cae, perdona; registro 6.44). La vara de arriba es casi no fallar: cierra solo por debajo de 0.02 fallos por
oportunidad. Atrapar acierta 0.98 y falla unas diez veces más, así que nunca se daba por sabido ni se guardaba. La vida mientras aprende se parte en
bloques de 10 fallos (la razón), y el nivel de un bloque son sus fallos por oportunidad:
  propio   dejó de mejorar si un bloque no baja el mejor nivel anterior y no vive a pérdida. No deja de aprender: en W4 eso mata, 51 % de 300 vidas contra 3 %.
           Lo que cambia es qué guarda al pasar a otra rama: su mejor momento, y como completo;
  cae      mientras aprende guarda aparte cómo era al terminar su mejor bloque. Si después falla razon veces más, el desafío cambió: esa copia queda
           guardada y aprende en otra rama (ramas.py);
  examina  cuando dejó de mejorar, o a cada bloque desde entonces, se examina: hace siempre lo que prefiere, sin azar. Si así falla mucho menos que en
           su último bloque (la misma evidencia 20 a 1 de practica.py), los fallos eran del azar y no de lo que sabe: se da por sabida, y en reposo sigue
           eligiendo lo que prefiere. Si no lo demuestra en las oportunidades de ese bloque, o apenas ya no puede, no pasó: sigue aprendiendo y espera el doble de bloques para volver
           a probar. Donde elegir lo preferido sale peor que con azar, no pasa;
  cobra    para pasar, además, no puede ganar menos energía por oportunidad que en ese bloque: no fallar por no intentar no es saber;
  llena    se examina solo con la reserva llena: probarse es un riesgo, y se toma cuando no falta nada;
  descansa la que aprobó no practica mientras no falle. Practicar es con azar, en una copia, y ahí volvía a caerse: en CartPole, 19 de 91 caídas;
  mejorando  se examina aunque todavía mejore. La que falla cada vez menos nunca deja de mejorar, y seguía con azar toda la vida: en CartPole, 48 de las 54 que se
           caían al final no se examinaron ni una vez, y jugando sin azar ninguna se caía;
  ya       se examina sin esperar los 10 fallos del bloque, cuando en el de ahora ya falla mucho menos que en el anterior;
  cierra   si durante el examen junta lo que pide la vara de siempre, 65 oportunidades sin fallar, también aprobó. Sin esto quedaba con azar y practicando la
           que mejor venía: en CartPole, la mitad de las vidas que se seguían cayendo;
  pobre    se examina también sin la reserva llena, y viviendo a pérdida, si en este bloque falló menos que en todos los de antes: si lo que cuesta es el azar, estar en
           deuda es un motivo para probar sin él. Si así no falla mucho menos, se corta como siempre, y espera el doble;
  vara     si todavía mejora, fallar mucho menos que en su último bloque no alcanza para aprobar: recién empieza, y ese bloque era malo. Se daba por sabida sin
           haber dominado el juego y dejaba de aprender. Ahí aprueba solo si junta, sin azar, lo que pide la vara de siempre (con cierra);
  azarosa  pasa el examen y guarda, pero en reposo sigue actuando con el azar de siempre;
  perdona  un fallo en un intento con algún acto distinto del que prefería no cuenta: no dice que no sepa.
La deuda (reserva=True; candidata). La sequía volvía a cero con cualquier cobro, por chico que fuera: una red que llega siempre por un camino que paga menos de lo
que cuesta no contaba ningún fallo y se vaciaba dándose por satisfecha. Con esto lleva la cuenta entera, lo gastado menos lo cobrado, que nunca baja de cero; el fallo
sigue siendo deber el doble de lo que está en juego. Con la reserva llena lo cobrado se recorta justo a lo gastado y no debe nada.
"""
from __future__ import annotations

import math

from .practica import evidencia


class Suficiencia:
    def __init__(self, tasa: float = 0.05, razon: float = 10.0, alfa: float = 0.05, sequia: float = 2.0,
                 tau_gasto: float = 1000.0, alerta: bool = False, evidencia: bool = False,
                 propio: bool = False, cae: bool = False, perdona: bool = False, examina: bool = False, cobra: bool = False, azarosa: bool = False, llena: bool = False, descansa: bool = False, mejorando: bool = False, ya: bool = False, cierra: bool = False, pobre: bool = False, vara: bool = False, reserva: bool = False):
        self.reserva = bool(reserva)
        self.vara, self.temprano = bool(vara), False
        self.pobre = bool(pobre)
        self.cierra = bool(cierra)
        self.descansa = bool(descansa)
        self.mejorando, self.ya = bool(mejorando), bool(ya)
        self.llena = bool(llena)
        self.cobra, self.azarosa = bool(cobra), bool(azarosa)   # variantes del examen: ver arriba
        self.examina, self.serena = bool(examina), False     # serena: pasó el examen, y en reposo hace lo que prefiere
        self.propio, self.cae, self.perdona, self.razon = bool(propio), bool(cae), bool(perdona), float(razon)
        self.piso_nivel = tasa / razon
        self.nivel = self.piso_nivel            # los fallos por oportunidad que se espera de la rama abierta cuando sabe
        self.lleva = 0                          # fallos desde que cerró, o desde el mejor bloque: las ocasiones que hubo de una falsa alarma
        self.empezar()
        self.evidencia = bool(evidencia)
        self.hace = 0               # pasos desde la última consecuencia: un cobro o un golpe
        self.intervalo = 0.0        # lo que suele pasar entre dos: la media de las últimas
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
        self.tope = 0.0             # la reserva llena
        self.t = 0
        self.fallos = 0
        self.cambios: list[tuple[int, bool]] = []        # (paso, queda cerrada)

    @property
    def oportunidad(self) -> float:
        """Pasos en que vivir cuesta lo mismo que fallar."""
        s = self.costo if self.costo > 0 else self.premio
        return max(1.0, s / self.gasto) if self.gasto > 0 else 1.0

    def a_oscuras(self) -> bool:
        """Un paso sin energía que contar. ¿Pasó bastante más de lo que suele pasar entre dos consecuencias?"""
        self.hace += 1
        return self.hace > self.sequia * self.intervalo

    def empezar(self) -> None:
        """Otra rama o una que vuelve a aprender: su nivel, desde cero."""
        self.b_k, self.b_n, self.b_E = 0, 0.0, None          # el bloque de ahora: fallos, oportunidades y la energía antes del fallo con que empezó
        self.mejor: float | None = None                      # el mejor nivel
        self.C, self.lleva = 0.0, 0                          # la vigilancia mientras aprende
        self.quieto = False                                  # dejó de mejorar
        self.examen = self.serena = False                    # está haciendo siempre lo que prefiere, a prueba
        self.x_k, self.x_n, self.ref_n, self.ref_g, self.x_E = 0, 0.0, 0.0, 0.0, 0.0          # sus fallos y oportunidades, y las del bloque contra el que se compara
        self.mas_bajo = math.inf                             # el nivel más bajo de sus bloques, también viviendo a pérdida
        self.ult_n = 0.0                                     # las oportunidades del último bloque entero
        self.falta, self.espera = 0, 1                       # bloques hasta el próximo examen, y cuántos esperará si no lo pasa
        self.es_mejor = self.cayo = False                    # en este paso: terminó el mejor bloque; cayó muy por debajo

    def _bloque(self, u: float, dE: float, E: float) -> None:
        """Mientras aprende: el nivel de cada bloque de fallos."""
        if self.examen:                 # lo que pasa sin azar no es de ningún bloque
            self.x_n, self.x_k = self.x_n + u, self.x_k + int(self.fallo)
            return
        self.b_n += u
        if self.cae and self.mejor is not None:
            self.C = max(0.0, self.C + (self.golpe if self.fallo else 0.0) - self.mejor * (self.razon - 1.0) * u)
            self.lleva += int(self.fallo)
            self.cayo = self.C >= self.h + math.log1p(self.lleva)
        if not self.fallo:
            if self.ya and self.falta <= 0 and self.ult_n > 0 and (self.pobre or E >= 0.99 * self.tope) and evidencia(int(self.razon), self.ult_n, self.b_k, self.b_n) >= math.log(20.0):
                self.examen, self.x_k, self.x_n, self.ref_n, self.ref_g, self.x_E = True, 0, 0.0, self.ult_n, 0.0, E
                self.temprano = self.vara and not self.quieto
            return
        antes = E - dE
        if self.b_E is None:
            self.b_E, self.b_n = antes, 0.0
            return
        self.b_k += 1
        if self.b_k < self.razon:
            return
        nivel, n = max(self.piso_nivel, self.b_k / max(self.b_n, 1e-9)), self.b_n
        vive = antes >= self.b_E or antes >= 0.99 * self.tope
        mejora = self.mejor is None or nivel < self.mejor
        gana = (antes - self.b_E) / max(n, 1e-9)
        self.b_k, self.b_n, self.b_E = 0, 0.0, antes
        if vive and mejora:
            self.mejor, self.es_mejor, self.cayo, self.C, self.lleva = nivel, True, False, 0.0, 0
        self.quieto = self.quieto or (vive and not mejora)
        self.ult_n = n
        menos, self.mas_bajo = nivel < self.mas_bajo < math.inf, min(self.mas_bajo, nivel)
        if self.examina and (self.quieto or self.mejorando) and ((antes >= 0.99 * self.tope if self.llena else vive) or (self.pobre and menos)):
            self.falta -= 1
            if self.falta < 0:
                self.examen, self.x_k, self.x_n, self.ref_n, self.ref_g, self.x_E = True, 0, 0.0, n, gana, antes
                self.temprano = self.vara and not self.quieto

    def _aprobo(self, E: float) -> bool:
        """Durante el examen: ¿ya demostró que sin azar falla mucho menos?"""
        if not self.temprano and evidencia(int(self.razon), self.ref_n, self.x_k, self.x_n) >= math.log(20.0) and (
                not self.cobra or E >= 0.99 * self.tope or (E - self.x_E) / self.x_n >= self.ref_g):
            return True
        if (not self.temprano and self.x_n >= self.ref_n) or evidencia(int(self.razon), self.ref_n, self.x_k, self.ref_n) < math.log(20.0):       # ya no puede pasar
            self.examen, self.falta, self.espera = False, self.espera, 2 * self.espera
            self.b_k, self.b_n, self.b_E, self.ult_n = 0, 0.0, None, 0.0
        return False

    def poner(self, cerrada: bool) -> None:
        self.cerrada, self.fallo, self.A, self.M = bool(cerrada), False, 0.0, 0.0
        self.cambios.append((self.t, self.cerrada))

    def paso(self, dE: float, gasto: float, sorpresa: bool = False, E: float = 0.0, desobedecio: bool = False) -> bool:
        """Un paso de vida. Devuelve si lo que sabe alcanza."""
        self.t += 1
        self.es_mejor = self.cayo = False
        self.gasto += max(self.a_g, 1.0 / self.t) * (gasto - self.gasto)
        ingreso = self.ingreso = dE + gasto
        tol = 0.01 * gasto          # redondeo, no un umbral: los premios y los golpes son mucho mayores
        self.sin_cobrar += gasto
        pierde = 0.0
        if ingreso > tol:
            self.premio = max(ingreso, self.premio * self.memoria)
            self.sin_cobrar = max(0.0, self.sin_cobrar - ingreso) if self.reserva else 0.0
        elif ingreso < -tol:
            pierde = -ingreso
            self.sin_cobrar = 0.0
        if pierde == 0.0 and (self.reserva or ingreso <= tol) and self.premio > 0 and self.sin_cobrar > self.sequia * max(self.premio, self.costo):
            pierde = max(self.premio, self.costo)
            self.sin_cobrar = 0.0
        self.hace += 1
        if abs(ingreso) > tol:
            self.intervalo += (0.1 if self.intervalo else 1.0) * (self.hace - self.intervalo)
            self.hace = 0
        self.fallo = pierde > 0
        if self.fallo:
            self.fallos += 1
            self.costo = pierde if self.costo == 0 else self.costo + 0.1 * (pierde - self.costo)
        self.tope = max(self.tope, E)
        if self.premio <= 0:        # nunca cobró: no sabe nada
            return False
        cuenta = self.fallo and not (self.perdona and desobedecio)
        u = 1.0 / self.oportunidad
        x = (self.golpe if cuenta else 0.0) - self.pend / self.oportunidad
        h = self.h
        if self.cerrada and self.nivel > self.piso_nivel:
            self.lleva += int(cuenta)
            x, h = (self.golpe if cuenta else 0.0) - self.nivel * (self.razon - 1.0) * u, self.h + math.log1p(self.lleva)
        aprobo = False
        if not self.cerrada and (self.propio or self.cae or self.examina):
            self._bloque(u, dE, E)
            aprobo = self.examen and self._aprobo(E)
        if self.cerrada:
            if self.alerta and sorpresa:
                self.A = max(self.A, 0.5 * self.h)
            self.A = max(0.0, self.A + x)
            if self.A >= h:
                self.cerrada, self.M = False, 0.0
                self.cambios.append((self.t, False))
        else:
            self.M = min(0.0, self.M + x)
            if self.M <= -self.h or aprobo:
                aprobo = aprobo or (self.cierra and self.examen)
                self.nivel = max(self.piso_nivel, self.x_k / self.x_n) if aprobo else self.piso_nivel
                self.serena, self.examen = aprobo and not self.azarosa, False
                self.cerrada, self.A, self.lleva = True, 0.0, 0
                self.cambios.append((self.t, True))
        return self.cerrada
