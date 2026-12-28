"""¿Mis actos hacen lo que espero? Qué efecto tiene cada acto en cada lugar, y qué acto hace ahora lo que quiero (ramas.py, actos=True).

Dos juegos se pueden ver iguales y pedir lo contrario porque los actos hacen otra cosa. Esperar los fallos para notarlo cuesta miles de pasos, y
no hace falta: en cada paso la red sabe qué quiso hacer y ve qué pasó. Compara las dos cosas, como la copia eferente de Crapse y Sommer (2008).

Lo que espera. El marco (marco.py) sabe qué líneas mueve la red. Para cada intención y cada línea lleva con qué frecuencia el efecto fue ninguno,
atrás o adelante en cada eje. El lugar importa: contra el borde, no moverse es lo normal de un acto y no de otro.
Lo que podría haber pasado. Cada asignación posible de actos a intenciones es una explicación: el acto de una hace ahora lo de otra. Dar vuelta un
eje es una entre ellas, y ninguna está escrita aparte. Sobre los veinte últimos efectos, que todavía no aprendió, mide cuánto mejor los explica cada
una que la de siempre. Más atrás estaría comparando con lo que aprendió del cambio.
Cuándo cambia. Si una asignación pasa lo que podría dar el azar en toda la vida, pasa cinco veces lo que llegó a parecerlo estando en lo suyo, y
explica lo que ve tan bien como la de siempre explicaba lo suyo, cada cosa se hace con el acto que ahora la hace. Esa vara se olvida despacio: un pico de
cuando aprendía tapaba para siempre lo que ya sabe. Antes de que saber el acto le
sirva para anticipar lo que ve, no espera nada de ellos y no compara.
Es una prueba. Si con el acto nuevo ve lo que ese acto hacía siempre, nada había cambiado: todo vuelve a como estaba, y esa asignación tendrá que
superar lo que la engañó. Mientras no se confirma, lo que se guarda en una rama es lo de antes.

Límites. En Pong ve la pelota respecto de la paleta, y con los mandos invertidos la paleta queda contra un extremo: casi nada se mueve, y jugando no
hay cómo distinguir la inversión de otra cosa. Sosteniendo cada acto diez pasos sí (diag_actos.py, sostener), y la red todavía no prueba a propósito.
Si lo que cambia es lo que se premia y no lo
que hacen los actos, no es asunto de esta pieza.
"""
from __future__ import annotations

from collections import deque
from itertools import permutations
from math import exp, log

import numpy as np

VEINTE = 20
MARGEN = 5.0        # cuántas veces lo más que llegó a parecerlo, y sobre cuántas memorias del marco se olvida eso


class Actos:
    def __init__(self, n: int, ejes: int, lineas: int, lento: float):
        self.n, self.efectos, self.lento = int(n), 1 + 2 * int(ejes), float(lento)
        self.mapa = list(range(n))                          # qué acto se hace para cada intención
        self.hizo = 0                                       # el último que hizo
        cambia = lambda p: sum(i != j for i, j in enumerate(p))  # noqa: E731
        self.otras = sorted((p for p in permutations(range(n)) if cambia(p)), key=cambia)       # el acto de i hace ahora lo de p[i]
        self.f = np.zeros(((1 + lineas) * n, self.efectos))
        self.vistos = np.zeros((1 + lineas) * n)
        self.ultimos: deque = deque()                       # (línea, acto, efecto, peso, por intención cuánto lo explica y cuánto suele explicar lo suyo)
        self.total = self.sirve = 0.0
        self.sabe = False
        q = len(self.otras)
        self.marca, self.tramo, self.tramos, self.k, self.contados = [0.0] * q, [0.0] * q, deque(), 0, 0
        self.prueba: list | None = None                     # cómo estaba, cuánto mejor se explica lo de después si nada cambió, cuál, y con cuánto
        self.W_antes: np.ndarray | None = None

    def p(self, v: int, i: int, c: int) -> float:
        """Con qué probabilidad la intención i tiene el efecto c en la línea v: lo visto ahí, y mientras es poco, lo visto en todas."""
        p = 1.0 / self.efectos
        for q, previo in ((i, float(self.efectos)), ((1 + v) * self.n + i, 1.0)):
            m = min(float(self.vistos[q]), 1.0 / self.lento)
            p = (m * float(self.f[q, c]) + previo * p) / (m + previo)
        return p

    def _de_nuevo(self) -> None:
        self.tramo = [0.0] * len(self.otras)
        self.tramos.clear()
        self.k = 0

    def firme(self):
        """Los actos y las coordenadas de antes, si el último cambio está a prueba."""
        return None if self.prueba is None else (self.prueba[0], self.W_antes)

    def vive(self, v: int, acto: int, c: int, peso: float) -> bool:
        """El acto, en la línea v, tuvo el efecto c; peso: cuánto se conoce la línea. Devuelve si cambió qué acto se hace para alguna."""
        i, cada = self.mapa.index(acto), []
        for j in range(self.n):
            suele = 0.0
            for x in range(self.efectos):
                p = self.p(v, j, x)
                suele += p * log(p)
            cada.append((log(self.p(v, j, c)), suele))
        if not self.sabe:
            media = 0.0
            for x in cada:
                media += exp(x[0])
            self.sirve = max(self.sirve + peso * (cada[i][0] - log(media / self.n)), 0.0)
            self.sabe = self.sirve > log(VEINTE * max(self.total, 1.0))
        self.ultimos.append((v, acto, c, peso, cada))
        if len(self.ultimos) > VEINTE:
            self._aprende()
        if self.prueba is not None:
            return self._confirma(i)
        S = [self._explica(q) for q in range(len(self.otras))]
        self.tramo = [max(t, s[0]) for t, s in zip(self.tramo, S)]
        self.k += self.sabe
        if self.k >= VEINTE:
            self.k = 0
            self.tramos.append(self.tramo)
            self.tramo = [s[0] for s in S]
            if len(self.tramos) > 11:
                olvido = exp(-VEINTE * self.lento / MARGEN)
                self.marca = [max(m * olvido, t) for m, t in zip(self.marca, self.tramos.popleft())]
                self.contados += 1
        return self.contados >= 10 and self._reasigna(S)

    def _explica(self, q: int) -> tuple:
        """El final de los veinte que más dice que pasó la asignación q: cuánto mejor lo explica, cuánto peor que lo que explica lo suyo, y cuántos son."""
        a = b = 0.0
        mejor = (0.0, 0.0, 0)
        for k, (_, acto, _, peso, cada) in enumerate(reversed(self.ultimos)):
            i = self.mapa.index(acto)
            j = self.otras[q][i]
            a, b = a + peso * (cada[j][0] - cada[i][0]), b + peso * (cada[j][1] - cada[j][0])
            if a > mejor[0]:
                mejor = (a, b, k + 1)
        return mejor

    def _sobra(self, mapa, n: int) -> float:
        """Cuánto mejor se explican los n últimos si cada acto puede hacer cualquier cosa, también lo mismo que otro, que con esa asignación."""
        suma = [[0.0] * self.n for _ in range(self.n)]
        for _, acto, _, peso, cada in list(self.ultimos)[len(self.ultimos) - n:]:
            for j in range(self.n):
                suma[acto][j] += peso * cada[j][0]
        s = 0.0
        for i, acto in enumerate(mapa):
            s += max(suma[acto]) - suma[acto][i]
        return s

    def _aprende(self) -> None:
        v, acto, c, _, _ = self.ultimos.popleft()
        i = self.mapa.index(acto)
        self.total += 1.0
        for q in (i, (1 + v) * self.n + i):
            self.vistos[q] += 1.0
            r = max(self.lento, 1.0 / float(self.vistos[q]))
            for k in range(self.efectos):
                self.f[q, k] += r * (float(k == c) - float(self.f[q, k]))

    def _reasigna(self, S) -> bool:
        q = 0
        for k in range(1, len(S)):
            if S[k][0] > S[q][0] + 1e-9:
                q = k
        x, raro, n = S[q]
        if x <= max(log(VEINTE * self.total), MARGEN * self.marca[q]) or raro >= log(VEINTE):
            return False
        mapa = list(self.mapa)
        for b, j in enumerate(self.otras[q]):
            mapa[j] = self.mapa[b]
        if self._sobra(mapa, n) > log(VEINTE):
            return False
        while len(self.ultimos) > n:                        # lo de antes del cambio ya no hace falta para comparar
            self._aprende()
        self.prueba, self.mapa = [self.mapa, 0.0, q, x], mapa
        self._de_nuevo()
        return True

    def _confirma(self, i: int) -> bool:
        """El cambio es una prueba. Lo que vio de cada acto desde que cambió sigue contando."""
        antes, x, q, s = self.prueba
        _, acto, _, peso, cada = self.ultimos[-1]
        x = self.prueba[1] = x + peso * (cada[antes.index(acto)][0] - cada[i][0])
        alarma = log(VEINTE * self.total)
        if x > log(VEINTE) or self._sobra(self.mapa, len(self.ultimos)) > alarma:
            if x > log(VEINTE):                             # lo de antes explica lo que ve: la engañó
                self.marca[q] = max(self.marca[q], s)
            self.mapa, self.prueba = antes, None
            self._de_nuevo()
            return True
        if x < -alarma:
            self.prueba = None
        return False

    def abrir(self, mapa) -> None:
        """Se abre una rama que usaba otra asignación: lo que venía midiendo era con la otra."""
        if self.mapa != list(mapa):
            self.mapa, self.prueba = list(mapa), None
            self.ultimos.clear()
            self._de_nuevo()
