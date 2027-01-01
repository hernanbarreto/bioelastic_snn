"""Mejorar sin arruinar: practicar en una copia y adoptarla solo si demuestra ser mejor (candidata; README 2.5, regla 10).

Suficiente es el máximo alcanzable, no lo justo para vivir. En reposo la red actúa con lo mejor que sabe. Si todavía falla, practica: una
copia de la rama abierta sigue aprendiendo como siempre, y lo guardado no se toca. Después la copia, quieta, se compara con la original.
Es la práctica del pájaro cantor, que ensaya con variaciones cuando canta solo y ante la hembra usa la versión estable.

Una vuelta, con m las vueltas sin mejorar que lleva la rama y T las 65 oportunidades que pide darse por satisfecha:
  practica   T 2^m oportunidades. Actúa y aprende la copia. Dos fallos cercanos la descartan, como a cualquier rama a prueba: vuelve la
             original, que es también la que dice si cambió el desafío;
  compara    a lo sumo T 4^m. Nadie aprende. Actúan por turnos la copia y la original, siempre la que menos lleva probada, en tramos de
             T: la original empieza con lo que ya vivió en reposo. Mejor: se adopta y m vuelve a 0. Peor: se descarta. Sin decidir: la
             copia queda, y la vuelta que viene sigue practicando desde ella.
Sin fallos no hay práctica. Practicar crece como 2^m y comparar como 4^m: el tiempo de práctica crece como la raíz del tiempo de vida, y la
parte de la vida que se practica tiende a 0. Así descansa de verdad donde practicar no mejora, también si los fallos son inevitables, y
nunca renuncia del todo.

La comparación mira de quién fueron los fallos. Si las dos fallaran igual, cada fallo sería de la copia con probabilidad igual a la parte
del tiempo que actuó ella. Contra eso se apuesta que la copia falla entre 0.1 y 0.7 veces lo que la original, con el promedio de cinco
razones, y se decide cuando el cociente de verosimilitudes llega a 20. Un cociente así se puede mirar siempre: por la desigualdad de
Ville, bajo la igualdad pasa de 20 a lo sumo 1 de cada 20 veces. Acá se condiciona al total de fallos, que va cambiando, y la cota no es
exacta: en 2 000 simulaciones con fallos iguales adoptó del 2 al 4 %. Una copia adoptada de más es tan buena como la original.

Sin turnos (directa=True). Comparar pide muchos fallos, y con pocos la copia casi nunca se adopta. Acá la copia que practicó una vuelta entera
sin dos fallos cercanos pasa a ser lo guardado, sin compararla. Si en esa vuelta falló alguna vez sigue practicando; si no, descansa hasta el
próximo fallo. No promete que cada paso mejore: promete que lo guardado alcanzó durante la última vuelta.

Mientras mejore (mejora=True). Alcanzar no es el máximo: en Acrobot llegar siempre cuenta como acierto, tarde o temprano, y la red descansaba a los
19 000 pasos de 200 000. Acá practica también sin fallos: apenas guarda, da una vuelta, y otra mientras cada una cobre por paso más que la mejor
anterior. La primera que no la supera se descarta y ahí descansa. No hay margen puesto a mano: por azar un récord es cada vez más raro.

Sorpresa a favor (ahorra=True; candidata). Lo guardado llega siempre, y a veces, sin querer, llega gastando menos. Hasta acá eso no decía nada: solo un fallo despertaba. Ahora la red
lleva cuánto suele gastar actuando para cobrar una vez, con la rama abierta. Si cobra gastando menos que en las `VEINTE - 1` anteriores, que por azar pasa 1 de cada 20, abre una vuelta en
la copia, o sigue la que tenía, y ensaya lo que acaba de hacer: lo repasa hasta que la copia lo elegiría, o hasta gastar lo que ese ahorro le devolvería en la vuelta. Después la prueba quieta, sin aprender, que gasta lo mismo que descansar. Lo guardado no se toca. La copia queda si en su vuelta no falló dos veces seguidas y
cobrar le costó menos que a la original con la misma evidencia de siempre, 20 a 1: cuántas veces gastó menos que la mediana de las últimas de la original, contra que sea la mitad. Donde gastar
menos es suerte, no la alcanza. Adoptarla no vuelve a empezar las vueltas de mejorar; si no la alcanza, vuelve la original y hace falta esperar cada vez más para otra. No se premia llegar antes: se compara lo que gastó, y solo entre las veces que cobró.
Lo que gasta depende también de cómo empezó: en Pong una pelota que viene cerca sale barata sin que ella haga nada mejor. Por eso cada rama recuerda, por situación de salida, las últimas `VEINTE - 1`, y solo
compara con las que salieron de ahí. Estimarlo con una cuenta lineal sobre lo que ve no sirve: cuando la señal cambia esperaba gastar la cuarta parte, y lo barato no parecía barato.
Contra qué se compara (limpio). Lo que cuesta cuando en todo el intento hizo lo que prefería, desde esa salida. Con el promedio de todos los intentos, los que salían baratos eran los que
no se equivocaron: 80 de 81 avisos eran vueltas limpias por el camino de siempre. Así que la referencia la aprenden solo los limpios, y solo puede avisar uno en que hizo otra cosa: si haciendo
otra cosa gastó menos que haciendo lo que prefiere, hay algo mejor. La copia se prueba igual, con sus intentos limpios.
Lo que cobra no sirve para comparar: con la reserva llena se recorta en el tope, y recupera justo lo que gastó.

Lo que cuesta. Practicar sin pagar los errores no se puede en un solo mundo: los de la copia los paga la red, mientras practica y en sus
turnos. La cota es la vigilancia de siempre: dos fallos cercanos y la copia se va.
"""
from __future__ import annotations

from math import exp, log

import numpy as np

VEINTE = 20
RAZONES = (0.1, 0.2, 0.35, 0.5, 0.7)


def evidencia(k_o: int, n_o: float, k_c: int, n_c: float) -> float:
    """Logaritmo de la evidencia de que c falla menos que o: k fallos en n oportunidades cada una."""
    if n_o <= 0 or n_c <= 0:
        return 0.0
    v = [k_c * log(r) - (k_o + k_c) * log((n_o + r * n_c) / (n_o + n_c)) for r in RAZONES]
    m = max(v)
    return m + log(sum(exp(x - m) for x in v) / len(v))


def mas_barata(k: int, n: int) -> float:
    """Logaritmo de la evidencia de que gasta menos: k de n veces por debajo de la mediana de la otra. Bajo la igualdad es una moneda."""
    v = [k * log(2 * p) + (n - k) * log(2 * (1 - p)) for p in (0.6, 0.7, 0.8, 0.9, 0.95)]
    m = max(v)
    return m + log(sum(exp(x - m) for x in v) / len(v))


class Practica:
    def __init__(self, umbral: float = 20.0, directa: bool = False, mejora: bool = False, ahorra: bool | int = False):
        self.ventana = VEINTE - 1 if ahorra is True else int(ahorra)         # contra cuántas de las últimas veces se mira si salió más barato
        self.ahorra = bool(ahorra)              # y practica cuando algo le salió más barato
        self.salida: tuple | None = None        # en qué situación empezó este tramo (busca.py, situacion)
        self.cobro: float | None = None         # en este paso cobró, y esto llevaba gastado actuando
        self.limpio = True                      # y en todo el intento hizo lo que prefería
        self.ensaya: float | None = None        # que repase lo que acaba de hacer, y con cuánta energía a lo sumo
        self.por_ahorro = False                 # la vuelta empezó, o siguió, por eso
        self.gastos = [0.0, 0, 0]               # lo que gastó para cobrar en esta vuelta, cuántas veces, y cuántas menos que la mediana de la original
        self.mejora = bool(mejora)              # practica mientras mejore, aunque no falle
        self.ingreso, self.pasos = 0.0, 0       # lo cobrado en esta vuelta
        self.directa = bool(directa)            # sin turnos: ver arriba
        self.umbral = log(umbral)
        self.fase: str | None = None            # None (reposo), "practica" o "compara"
        self.de = None                          # la rama original
        self.copia: list | None = None          # sus pesos, después de practicar
        self.n, self.k = 0.0, 0                 # registro de la copia quieta
        self.turno_copia = False
        self.quedan = 0.0                       # oportunidades que le quedan a la fase
        self.espera = 0.0                       # descanso antes de volver a practicar
        self.practicado = 0.0                   # oportunidades practicadas en la vida
        self.pagados = [0, 0]                   # fallos de la copia: mientras practicaba y en sus turnos

    @property
    def practicando(self) -> bool:
        return self.fase == "practica" and not self.por_ahorro

    def _poner(self, ram, pesos: list) -> int:
        for w, a in zip(ram.vivos, pesos):
            w[...] = a
        return ram.n

    def _volver(self, ram, suf, que: str) -> int:
        """Termina la vuelta con la original puesta."""
        if not suf.cerrada:
            suf.cerrada = True
            suf.cambios.append((suf.t, True))
        suf.A = suf.M = 0.0
        self.fase = None
        ram.anota(que)
        return self._poner(ram, self.de.pesos)

    def cancelar(self, ram) -> None:
        self.por_ahorro, self.ensaya = False, None
        if self.fase is not None:
            self._poner(ram, self.de.pesos)
        self.fase = self.copia = None

    def sabe_cuanto(self, o) -> bool:
        """¿Sabe cuánto le cuesta cobrar saliendo de donde salió?"""
        return o is not None and len(o.cuestan.get(self.salida, ())) >= self.ventana

    def _barato(self, o, T: float, u: float, juego: float) -> bool:
        """¿Cobró gastando menos de lo que suele con la guardada?"""
        o.descanso -= u
        c, self.cobro = self.cobro, None
        if c is None or self.salida is None:
            return False
        gasto, ref = c, o.cuestan.setdefault(self.salida, [])                               # las últimas veces que salió de ahí y en todo hizo lo que prefiere
        conoce = len(ref) >= self.ventana
        if self.fase == "practica" and self.limpio and conoce:
            self.gastos = [self.gastos[0] + gasto, self.gastos[1] + 1, self.gastos[2] + (gasto < sorted(ref)[len(ref) // 2])]
        if not self.limpio and conoce and gasto < 0.99 * min(ref) and (self.por_ahorro or o.descanso <= 0):
            if not self.por_ahorro:                         # desde acá se la prueba quieta, lo que pide darse por satisfecha
                self.quedan, self.gastos = T, [0.0, 0, 0]
            self.ensaya, self.por_ahorro = (1.0 - gasto / (sum(ref) / len(ref))) * self.quedan * juego, True            # una oportunidad es lo que cuesta un fallo
            return self.fase is None
        if self.limpio and not self.por_ahorro:             # lo que cuesta hacerlo como prefiere; practicando también, no mientras prueba lo barato
            o.cuestan[self.salida] = [*ref, gasto][-self.ventana:]
        return False

    def paso(self, ram, suf, antes: bool, sabe: bool) -> tuple[int, bool] | None:
        """Un paso en reposo o practicando. None: sigue lo de siempre. Si no, sinapsis cambiadas y si cambió de pesos."""
        o = ram.actual
        if not antes or ram.prueba or o is None or not o.alcanza:
            return None
        T, u, fallo = suf.h / suf.pend, 1.0 / suf.oportunidad, int(suf.fallo)
        barato = self._barato(o, T, u, suf.costo if suf.costo > 0 else suf.premio) if self.ahorra else False
        if self.fase is None:
            if self.de is not o:
                self.de, self.copia, self.espera = o, None, 0.0
            if not sabe:                                    # la original dejó de alcanzar: recuerda, como siempre
                o.k = max(0, o.k - 1)                       # el primero de los dos fallos fue de lo nuevo y no de ella
                self.copia = None
                return None
            o.n, o.k = o.n + u, o.k + fallo
            self.espera -= u
            if not barato and ((o.k == 0 and not (self.mejora and o.mejoraba and not (suf.descansa and suf.serena))) or self.espera > 0) or fallo:        # sin fallos no practica, y no empieza en medio de uno
                return None
            if self.copia is None:
                self.copia = [w.copy() for w in o.pesos]
            self.fase, self.quedan, self.n, self.k = "practica", T if barato else T * 2 ** o.vueltas, 0.0, 0
            self.ingreso, self.pasos, self.gastos, self.por_ahorro = 0.0, 0, [0.0, 0, 0], barato
            ram.anota("ahorra" if barato else "practica")
            return self._poner(ram, self.copia), True
        self.quedan -= u
        if self.fase == "practica":
            self.practicado += u
            self.pagados[0] += fallo
            if not sabe:
                if self.por_ahorro:
                    o.descanso, o.fiascos, self.por_ahorro = T * 4 ** o.fiascos, o.fiascos + 1, False
                self.copia, self.espera = None, T * 4 ** o.vueltas
                o.vueltas += 1
                return self._volver(ram, suf, "descarta la copia"), True
            if self.directa:
                self.n, self.k = self.n + u, self.k + fallo
                self.ingreso, self.pasos = self.ingreso + suf.ingreso, self.pasos + 1
            if self.quedan > 0:
                return 0, False
            if self.directa:                                # siempre alcanzó: lo guardado se pone al día. Si falló alguna vez, sigue
                tasa = self.ingreso / self.pasos
                peor = self.mejora and o.tasa is not None and tasa <= o.tasa
                if self.por_ahorro:                         # empezó por algo más barato: se queda si de verdad cuesta menos
                    self.por_ahorro, seguia = False, o.mejoraba
                    peor = mas_barata(self.gastos[2], self.gastos[1]) < self.umbral
                    if peor:
                        o.descanso, o.fiascos = T * 4 ** o.fiascos, o.fiascos + 1
                    else:
                        o.cuestan, o.fiascos = {}, 0
                        tasa = max(tasa, o.tasa or 0.0)
                        for a, w in zip(o.pesos, ram.vivos):
                            a[...] = w
                        o.tasa, o.mejoraba, self.copia, self.espera = tasa, seguia, None, max(self.espera, 0.0)
                        return self._volver(ram, suf, "adopta lo barato"), False
                if peor:
                    o.mejoraba, o.k = False, 0              # dejó de mejorar: vuelve lo guardado, y descansa hasta el próximo fallo
                    self.espera = T * 4 ** o.vueltas
                    o.vueltas += 1
                    self.copia = None
                    return self._volver(ram, suf, "no mejora"), True
                o.tasa, o.mejoraba = tasa, True
                o.nivel = suf.nivel = max(suf.piso_nivel, min(suf.nivel, self.k / self.n))
                for a, w in zip(o.pesos, ram.vivos):
                    a[...] = w
                o.n, o.k, o.vueltas, self.copia, self.espera = self.n, self.k, 0, None, 0.0
                return self._volver(ram, suf, "adopta"), False
            for a, w in zip(self.copia, ram.vivos):
                a[...] = w
            self.n, self.k, self.fase, self.turno_copia, self.quedan = 0.0, 0, "compara", True, T * 4 ** o.vueltas
            ram.anota("compara")
            return ram.n, False
        if self.turno_copia:
            self.n, self.k = self.n + u, self.k + fallo
            self.pagados[1] += fallo
        elif sabe:
            o.n, o.k = o.n + u, o.k + fallo
        if not sabe and not self.turno_copia:               # falló dos veces la original: puede haber cambiado el desafío
            o.k = max(0, o.k - 1)
            self.fase = self.copia = None
            return None
        peor = not sabe or evidencia(self.k, self.n, o.k, o.n) >= self.umbral
        if not peor and evidencia(o.k, o.n, self.k, self.n) >= self.umbral:
            for a, w in zip(o.pesos, self.copia):
                a[...] = w
            o.n, o.k, o.vueltas, self.copia, self.espera = self.n, self.k, 0, None, 0.0
            return self._volver(ram, suf, "adopta"), True
        if peor or self.quedan <= 0:
            self.espera = max(0.0, self.quedan)
            o.vueltas += 1
            if peor:
                self.copia = None
            return self._volver(ram, suf, "descarta la copia" if peor else "sin decidir"), True
        if self.turno_copia and self.n >= o.n + T:
            self.turno_copia = False
            return self._poner(ram, o.pesos), True
        if not self.turno_copia and o.n >= self.n + T:
            self.turno_copia = True
            return self._poner(ram, self.copia), True
        return 0, False
