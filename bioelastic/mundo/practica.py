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

Ensaya (ensaya = k > 1; candidata). Una vuelta que no mejora puede querer decir que ya no hay nada mejor, o que lo mejor nunca apareció: en Acrobot las que se
quedan en un camino mediocre no llegan nunca por el corto. Antes de descansar, y solo entonces, vuelve a lo guardado y da una vuelta con k veces el azar de siempre,
que no se juzga, y otra con el de siempre, que sí. Si supera a lo guardado se adopta, y la que sigue vuelve a ser común. Si no, variar tampoco mejora: descansa.

Lo que cuesta. Practicar sin pagar los errores no se puede en un solo mundo: los de la copia los paga la red, mientras practica y en sus
turnos. La cota es la vigilancia de siempre: dos fallos cercanos y la copia se va.
"""
from __future__ import annotations

from math import exp, log

RAZONES = (0.1, 0.2, 0.35, 0.5, 0.7)


def evidencia(k_o: int, n_o: float, k_c: int, n_c: float) -> float:
    """Logaritmo de la evidencia de que c falla menos que o: k fallos en n oportunidades cada una."""
    if n_o <= 0 or n_c <= 0:
        return 0.0
    v = [k_c * log(r) - (k_o + k_c) * log((n_o + r * n_c) / (n_o + n_c)) for r in RAZONES]
    m = max(v)
    return m + log(sum(exp(x - m) for x in v) / len(v))


class Practica:
    def __init__(self, umbral: float = 20.0, directa: bool = False, mejora: bool = False, insiste: bool = False, ensaya: float = 0.0):
        self.ensaya, self.ensayo = float(ensaya), 0     # cuánto más azar al ensayar; 0: vuelta común, 1: ensaya, 2: lo ensayado, a prueba
        self.insiste = bool(insiste)            # una vuelta que no mejora no es la última: descansa cada vez más y vuelve a probar (candidata a la 0.7.0)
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
        return self.fase == "practica"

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
        self.fase, self.ensayo = None, 0
        ram.anota(que)
        return self._poner(ram, self.de.pesos)

    def cancelar(self, ram) -> None:
        if self.fase is not None:
            self._poner(ram, self.de.pesos)
        self.fase = self.copia = None
        self.ensayo = 0

    def otra_vuelta(self, T: float, o) -> None:
        self.quedan, self.n, self.k, self.ingreso, self.pasos = T * 2 ** o.vueltas, 0.0, 0, 0.0, 0

    def paso(self, ram, suf, antes: bool, sabe: bool) -> tuple[int, bool] | None:
        """Un paso en reposo o practicando. None: sigue lo de siempre. Si no, sinapsis cambiadas y si cambió de pesos."""
        o = ram.actual
        if not antes or ram.prueba or o is None or not o.alcanza:
            return None
        T, u, fallo = suf.h / suf.pend, 1.0 / suf.oportunidad, int(suf.fallo)
        if self.fase is None:
            if self.de is not o:
                self.de, self.copia, self.espera = o, None, 0.0
            if not sabe:                                    # la original dejó de alcanzar: recuerda, como siempre
                o.k = max(0, o.k - 1)                       # el primero de los dos fallos fue de lo nuevo y no de ella
                self.copia = None
                return None
            o.n, o.k = o.n + u, o.k + fallo
            self.espera -= u
            if (o.k == 0 and not (self.mejora and o.mejoraba)) or self.espera > 0 or fallo:        # sin fallos no practica, y no empieza en medio de uno
                return None
            if self.copia is None:
                self.copia = [w.copy() for w in o.pesos]
            self.fase, self.quedan, self.n, self.k = "practica", T * 2 ** o.vueltas, 0.0, 0
            self.ingreso, self.pasos = 0.0, 0
            ram.anota("practica")
            return self._poner(ram, self.copia), True
        self.quedan -= u
        if self.fase == "practica":
            self.practicado += u
            self.pagados[0] += fallo
            if not sabe:
                self.copia, self.espera = None, T * 4 ** o.vueltas
                o.vueltas += 1
                return self._volver(ram, suf, "descarta la copia"), True
            if self.directa:
                self.n, self.k = self.n + u, self.k + fallo
                self.ingreso, self.pasos = self.ingreso + suf.ingreso, self.pasos + 1
            if self.quedan > 0:
                return 0, False
            if self.directa:                                # siempre alcanzó: lo guardado se pone al día. Si falló alguna vez, sigue
                if self.ensayo == 1:
                    self.ensayo = 2
                    self.otra_vuelta(T, o)
                    return 0, False
                tasa = self.ingreso / self.pasos
                if self.mejora and self.ensaya and self.ensayo == 0 and o.tasa is not None and tasa <= o.tasa:
                    self.ensayo = 1
                    self.otra_vuelta(T, o)
                    ram.anota("ensaya")
                    return self._poner(ram, o.pesos), True
                if self.mejora and o.tasa is not None and tasa <= o.tasa:
                    o.mejoraba, o.k = self.insiste, 0              # dejó de mejorar: vuelve lo guardado, y descansa hasta el próximo fallo
                    self.espera = T * 4 ** o.vueltas
                    o.vueltas += 1
                    self.copia = None
                    return self._volver(ram, suf, "no mejora"), True
                o.tasa, o.mejoraba = tasa, True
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
