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

Lo repetido (repetido=True). Los avisos sin motivo salían de ver muchas veces lo mismo: la misma línea, el mismo acto y el mismo efecto, veinte veces, no son
veinte pruebas. Lo mismo otra vez vale la mitad; la tercera, un tercio. Y para volver atrás no alcanza con una sola vista, por rara que sea.

El cuerpo (ramas.cuerpo=True; registro 6.46). Qué acto hace cada cosa es del cuerpo en este momento, no del recuerdo. El mapa viajaba con cada rama: la que
sabía Atrapar se guardaba después de notar la inversión, con el mapa invertido, y al abrirla con el cuerpo derecho jugaba al revés, fallaba y se la descartaba.
Con esto hay un solo mapa, y abrir una rama no lo toca. Y al notar un cambio, los fallos de antes no cuentan contra la rama abierta: eran de los actos.

El origen (ramas.origen=True; registro 6.46). Un mapa común muda el problema: Pong se aprendió con los actos invertidos, y al enderezarse el cuerpo quedaba al revés. Lo
que una rama sabe vale con el mapa con que lo aprendió, y ese es el que guarda: si nota un cambio con la rama abierta, no lo reescribe. Al abrirla empieza
con ese, y el que el cuerpo traía queda de sospecha: deciden los efectos, en pocos pasos.

Con qué mapas anduvo (ramas.mapas=True). Con el origen solo, el cuerpo que de verdad estaba invertido se notaba tarde: al volver el espejo acertaba 0.61 contra 0.97. La misma
rama anduvo con los dos. Así que cada rama recuerda con cuáles, y al abrirla el del cuerpo sigue si es uno de ellos.

Tantear (tantea=True). A veces cambiaron y jugando no hay cómo saberlo: en Pong ve la pelota respecto de la paleta, y con los mandos invertidos la
paleta queda contra un extremo y casi nada se mueve. Entonces prueba sus actos a propósito. Hacen falta las dos cosas: que lo que hace haya dejado de
mover algo, y que lo que sabía haya dejado de alcanzar (suficiencia.py). Perder solo no es motivo, porque un juego más difícil también se pierde, y no
moverse tampoco, porque se puede estar esperando. Pide cada acto veinte pasos seguidos, con un empujón a las preferencias, hasta que una asignación les
gana a todas, la de siempre incluida, o hasta `HASTA` pasos. En líneas
que no conocía no tantea: no hay efecto que esperar. Y no pregunta si
la respuesta no puede llegar: donde los efectos no dicen qué acto los hizo, como en CartPole. La duda vence:
pasados otros tantos pasos sin alcanzar, ya está aprendiendo otra cosa. No vuelve a hacerlo hasta que alcance y deje de alcanzar otra vez.
Mientras tantea no está haciendo lo que sabe: sus fallos no juzgan a la rama ni a la suficiencia, y el actor y el crítico no aprenden (cerebro.py).

Solo lo que se movió (mueve=True). Donde casi nada se mueve, veinte efectos seguidos traen dos que dicen algo, y nunca alcanzan. Al lado de la cuenta de
siempre va otra con los veinte últimos que movieron algo, que compara hacia dónde, dado que se movió. Solo propone donde la de siempre no llega, y la de
siempre, que mira todo, confirma o deshace. Lo quieto no elige en la otra, pero sí puede
negar: la asignación tiene que explicar todo lo que ve tan bien como siempre, también lo quieto. Si no, es otro juego en las mismas líneas.

Límites. Sin tantear, en Pong ve la pelota respecto de la paleta, y con los mandos invertidos la paleta queda contra un extremo: casi nada se mueve, y jugando no
hay cómo distinguir la inversión de otra cosa (diag_actos.py, sostener).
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
EMPUJON, HASTA = 12.0, 50 * VEINTE


class Actos:
    def __init__(self, n: int, ejes: int, lineas: int, lento: float, tantea: bool = False, repetido: bool = False, mueve: bool = False, solo: bool = False):
        self.n, self.efectos, self.lento = int(n), 1 + 2 * int(ejes), float(lento)
        self.mapa = list(range(n))                          # qué acto se hace para cada intención
        self.cambio = False                                 # lo último fue un cambio, y no volver a como estaba
        self.hizo = 0                                       # el último que hizo
        cambia = lambda p: sum(i != j for i, j in enumerate(p))  # noqa: E731
        self.otras = sorted((p for p in permutations(range(n)) if cambia(p)), key=cambia)       # el acto de i hace ahora lo de p[i]
        self.f = np.zeros(((1 + lineas) * n, self.efectos))
        self.vistos = np.zeros((1 + lineas) * n)
        self.quieta = [[0.0] * n for _ in range(n)]         # mueve: desde lo último que se movió, por acto y por intención, cuánto peor que siempre explica lo quieto
        self.quietas: deque = deque()                       # y lo quieto anterior a cada uno de los últimos
        self.ultimos: deque = deque()                       # (línea, acto, efecto, peso, por intención cuánto lo explica y cuánto suele explicar lo suyo)
        self.total = self.sirve = 0.0
        self.sabe = False
        q = len(self.otras)
        self.marca, self.tramo, self.tramos, self.k, self.contados = [0.0] * q, [0.0] * q, deque(), 0, 0
        self.prueba: list | None = None                     # cómo estaba, cuánto mejor se explica lo de después si nada cambió, cuál, y con cuánto
        self.W_antes: np.ndarray | None = None
        self.limpia = False                                 # ver ramas.limpia
        self.callado = False                                # estrena una rama: no cree en cambios hasta que lo que sabe alcance
        self.otros: list = []                               # las sospechas al abrir una rama: [mapa, cuánto mejor explica lo visto desde que abrió]
        self.otro: list | None = None                       # la sospecha: el mapa con que venía cuando abrió una rama que aprendió con uno distinto
        self.repetido = bool(repetido)
        self.tantea, self.solo = bool(tantea), bool(solo)
        self.otra = Actos(n, ejes, lineas, lento, solo=True) if mueve else None         # la que cuenta solo lo que se movió: propone, y esta confirma
        self.propuso = False
        if tantea:
            self.marca, self.tramo = [0.0] * (q + 1), [0.0] * (q + 1)       # la última es la de que lo que hace no mueve nada
        self.alcanza = self.sabia = self.buscando = False   # lo que sabe alcanza; alcanzaba y no se tanteó desde entonces; prueba una rama
        self.rato, self.conocia, self.vio = 0, np.zeros(lineas, bool), np.zeros(lineas, bool)
        self.engano = 0.0                                   # lo más que la llevó a tantear por nada: es lo que tiene que superar la próxima
        self.hace = 0                                       # hace cuántos pasos que no alcanza
        self.quieto = 0.0                                   # cuánto mejor se explica lo que ve si nada de lo que hace mueve algo, acumulado desde cero
        self.tanteo: list | None = None                     # cuánto explica cada asignación, la de siempre primero; cuántos pasos lleva; con cuánto empezó

    def p(self, v: int, i: int, c: int) -> float:
        """Con qué probabilidad la intención i tiene el efecto c en la línea v: lo visto ahí, y mientras es poco, lo visto en todas."""
        p = 1.0 / self.efectos
        for q, previo in ((i, float(self.efectos)), ((1 + v) * self.n + i, 1.0)):
            m = min(float(self.vistos[q]), 1.0 / self.lento)
            p = (m * float(self.f[q, c]) + previo * p) / (m + previo)
        return p

    def _de_nuevo(self) -> None:
        self.tramo = [0.0] * len(self.marca)
        self.tramos.clear()
        self.k = 0

    def firme(self):
        """Los actos y las coordenadas de antes, si el último cambio está a prueba."""
        return None if self.prueba is None else (self.prueba[0], self.W_antes)

    def vive(self, v: int, acto: int, c: int, peso: float) -> bool:
        """El acto, en la línea v, tuvo el efecto c; peso: cuánto se conoce la línea. Devuelve si cambió qué acto se hace para alguna."""
        o = self.otra
        if o is None:
            return self._vive(v, acto, c, peso)
        if o.mapa != self.mapa:                             # se abrió otra rama
            o.abrir(self.mapa)
        era, i = self.prueba, self.mapa.index(acto)
        if self._vive(v, acto, c, peso):
            if not self.cambio and self.propuso:            # la engañó: que no lo proponga otra vez con tan poco
                o.marca = [max(x, era[3]) for x in o.marca]
            self.propuso = False
            return True
        if era is not None:                                 # mientras se prueba un cambio, la otra aprende y no opina
            o._cuenta(v, i, c)
            return False
        if not o.vive(v, acto, c, peso):
            return False
        self.prueba, self.mapa, self.cambio, self.otro, self.otros = o.prueba, list(o.mapa), True, None, []
        o.prueba, self.propuso = None, True
        self._de_nuevo()
        return True

    def _vive(self, v: int, acto: int, c: int, peso: float) -> bool:
        i, cada = self.mapa.index(acto), []
        if self.tanteo is not None:
            return self._tantear(v, i, c, peso)
        for j in range(self.n):
            suele = 0.0
            for x in range(self.efectos):
                p = self.p(v, j, x)
                suele += p * log(p)
            cada.append((log(self.p(v, j, c)), suele))
        if self.solo:
            if c == 0:                                      # no movió nada: se aprende, no dice qué acto fue, y sí si esto es lo de siempre
                for j, x in enumerate(cada):
                    self.quieta[acto][j] += peso * (x[1] - x[0])
                self._cuenta(v, i, c)
                return False
            for j, (x, suele) in enumerate(cada):           # hacia dónde, dado que se movió; lo segundo menos lo primero sigue siendo lo de todo
                dado = log(self.p(v, j, c) / (1.0 - self.p(v, j, 0)))
                cada[j] = (dado, dado + (suele - x))
            self.quietas.append(self.quieta)
            self.quieta = [[0.0] * self.n for _ in range(self.n)]
        if not self.sabe:
            media = 0.0
            for x in cada:
                media += exp(x[0])
            self.sirve = max(self.sirve + peso * (cada[i][0] - log(media / self.n)), 0.0)
            self.sabe = self.sirve > log(VEINTE * max(self.total, 1.0))
        if self.tantea:
            self._quieto(i, c, peso)
        self.ultimos.append((v, acto, c, peso, cada))
        if len(self.ultimos) > VEINTE:
            self._aprende()
        self._valen()
        if self.prueba is not None:
            return self._confirma(i)
        if self.otros and not self.callado and self._sospecha(acto, i, peso, cada):
            return True
        S = [self._explica(q) for q in range(len(self.otras))]
        if self.tantea:
            S.append((self.quieto, 0.0, 0))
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
        if self.contados < 10 or self.callado:
            return False
        if self._reasigna(S[:len(self.otras)]):
            return True
        if self.tantea and self.sabia and not self.alcanza and not self.buscando and self.quieto > max(log(VEINTE * self.total), self.marca[-1], self.engano) \
                and 2 * sum(bool(self.conocia[u[0]]) for u in self.ultimos) > len(self.ultimos) \
                and HASTA * self._distingue() > log(VEINTE * self.total):
            self.tanteo, self.sabia = [[0.0] * (1 + len(self.otras)), 0, self.quieto], False
        return False

    def ahora(self, alcanza: bool, buscando: bool) -> None:
        """Si lo que sabe alcanza, y si todavía está recordando: primero prueba lo que ya sabe, y recién si nada alcanza duda de sus actos."""
        if alcanza:                                         # las líneas que ya había visto hace rato, no las de la situación que recién aparece
            self.rato += 1
            if self.rato >= HASTA:
                self.rato, self.conocia, self.vio = 0, self.vio, self.vistos[self.n:].reshape(-1, self.n).sum(1) > 0.0
        self.alcanza, self.buscando = bool(alcanza), bool(buscando)
        self.callado = self.callado and not self.alcanza
        self.hace = 0 if self.alcanza else self.hace + 1
        self.sabia = (self.sabia or self.alcanza) and self.hace <= HASTA        # más tarde ya está aprendiendo otra cosa

    def _quieto(self, i: int, c: int, peso: float) -> None:
        """Compara lo que hace con el acto que menos mueve."""
        nada = [(min(float(self.vistos[j]), 1.0 / self.lento) * float(self.f[j, 0]) + 1.0) / (min(float(self.vistos[j]), 1.0 / self.lento) + self.efectos)
                for j in range(self.n)]
        q = nada.index(max(nada))
        if i != q and self.vistos[q] > VEINTE and nada[q] > nada[i]:
            self.quieto = max(0.0, self.quieto + peso * log(nada[q] / nada[i] if c == 0 else (1.0 - nada[q]) / (1.0 - nada[i])))

    def _distingue(self) -> float:
        """Cuánto dice en promedio cada efecto, donde está, sobre qué acto lo hizo."""
        g = 0.0
        for v, *_ in self.ultimos:
            for c in range(self.efectos):
                p = [self.p(v, j, c) for j in range(self.n)]
                media = 0.0
                for x in p:
                    media += x
                media /= self.n
                s = 0.0
                for x in p:
                    s += x * log(x / media)
                g += s / self.n
        return g / len(self.ultimos)

    def pide(self) -> int | None:
        """El acto que quiere ver ahora, si está tanteando."""
        if self.tanteo is None:
            return None
        self.tanteo[1] += 1
        return (self.tanteo[1] - 1) // VEINTE % self.n

    def _tantear(self, v: int, i: int, c: int, peso: float) -> bool:
        suma, pasos, desde = self.tanteo
        L = [peso * log(self.p(v, j, c)) for j in range(self.n)]
        suma[0] += L[i]
        for q, otra in enumerate(self.otras):
            suma[q + 1] += L[otra[i]]
        q = suma.index(max(suma))
        gana = suma[q] - max(x for k, x in enumerate(suma) if k != q) > log(VEINTE * self.total)
        if not gana and pasos < HASTA:
            return False
        self.tanteo, self.quieto = None, 0.0
        self.ultimos.clear()
        self.quietas.clear()
        self.quieta = [[0.0] * self.n for _ in range(self.n)]
        self._de_nuevo()
        if not gana or q == 0:                              # nada había cambiado, o no hay cómo saberlo
            self.engano = max(self.engano, desde)
            return False
        antes = self.mapa
        self.mapa = list(antes)
        for b, j in enumerate(self.otras[q - 1]):
            self.mapa[j] = antes[b]
        self.prueba, self.cambio = [antes, 0.0, q - 1, desde], True          # y queda a prueba, como cualquier cambio
        return True

    def _valen(self) -> None:
        """Cuánto vale cada uno de los últimos, del más nuevo al más viejo: 1, o uno sobre las veces que ya se vio lo mismo."""
        self.vale, veces = [], {}
        for v, acto, c, _, _ in reversed(self.ultimos):
            veces[v, acto, c] = veces.get((v, acto, c), 0) + 1
            self.vale.append(1.0 / veces[v, acto, c] if self.repetido else 1.0)

    def _explica(self, q: int) -> tuple:
        """El final de los veinte que más dice que pasó la asignación q: cuánto mejor lo explica, cuánto peor que lo que explica lo suyo, y cuántos son."""
        a = b = 0.0
        mejor = (0.0, 0.0, 0)
        for k, (_, acto, _, peso, cada) in enumerate(reversed(self.ultimos)):
            i = self.mapa.index(acto)
            j = self.otras[q][i]
            peso = peso * self.vale[k]
            a, b = a + peso * (cada[j][0] - cada[i][0]), b + peso * (cada[j][1] - cada[j][0])
            if self.solo:
                for h, x in enumerate(self.quietas[-1 - k]):
                    b += x[self.otras[q][self.mapa.index(h)]]
            if a > mejor[0] and (not self.limpia or b < log(VEINTE)):
                mejor = (a, b, k + 1)
        return mejor

    def _sobra(self, mapa, n: int) -> float:
        """Cuánto mejor se explican los n últimos si cada acto puede hacer cualquier cosa, también lo mismo que otro, que con esa asignación."""
        suma = [[0.0] * self.n for _ in range(self.n)]
        for k, (_, acto, _, peso, cada) in zip(range(n - 1, -1, -1), list(self.ultimos)[len(self.ultimos) - n:]):
            peso = peso * self.vale[k]
            for j in range(self.n):
                suma[acto][j] += peso * cada[j][0]
        s = 0.0
        for i, acto in enumerate(mapa):
            s += max(suma[acto]) - suma[acto][i]
        return s

    def _aprende(self) -> None:
        v, acto, c, _, _ = self.ultimos.popleft()
        if self.solo:
            self.quietas.popleft()
        self.total += 1.0
        self._cuenta(v, self.mapa.index(acto), c)

    def _cuenta(self, v: int, i: int, c: int) -> None:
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
        mapa = list(self.mapa)
        for b, j in enumerate(self.otras[q]):
            mapa[j] = self.mapa[b]
        vara = log(VEINTE) if mapa == self.otro else max(log(VEINTE * self.total), MARGEN * self.marca[q])
        if x <= vara or raro >= log(VEINTE):
            return False
        if self._sobra(mapa, n) > log(VEINTE):
            return False
        while len(self.ultimos) > n:                        # lo de antes del cambio ya no hace falta para comparar
            self._aprende()
        self.prueba, self.mapa, self.cambio, self.otro = [self.mapa, 0.0, q, x], mapa, True, None
        self.otros = []
        self._de_nuevo()
        return True

    def _confirma(self, i: int) -> bool:
        """El cambio es una prueba. Lo que vio de cada acto desde que cambió sigue contando."""
        antes, x, q, s = self.prueba
        _, acto, _, peso, cada = self.ultimos[-1]
        d = peso * (cada[antes.index(acto)][0] - cada[i][0]) * self.vale[0]
        x = self.prueba[1] = x + (min(d, log(VEINTE)) if self.repetido else d)          # una sola vista no alcanza
        alarma = log(VEINTE * self.total)
        if x > log(VEINTE) or self._sobra(self.mapa, len(self.ultimos)) > alarma:
            if x > log(VEINTE):                             # lo de antes explica lo que ve: la engañó
                self.marca[q] = max(self.marca[q], s)
            self.mapa, self.prueba, self.cambio = antes, None, False
            self._de_nuevo()
            return True
        if x < -alarma:
            self.prueba = None
        return False

    def estrena(self, mide: bool, calla: bool) -> None:
        """Lo que sigue es nuevo para ella."""
        if mide:
            self.marca, self.contados, self.otros = [0.0] * len(self.marca), 0, []
            self._de_nuevo()
        self.callado = bool(calla)
        if self.otra is not None:                           # la que propone, igual
            self.otra.estrena(mide, False)

    def elige(self, suyos: list) -> None:
        """Se abre una rama que anduvo con estos mapas. Si el que trae el cuerpo es uno, sigue; si no, el último suyo. Los otros quedan de sospecha."""
        trae = list(self.mapa if self.prueba is None or self.prueba[1] < 0.0 else self.prueba[0])
        self.mapa, self.callado = trae if trae in suyos else list(suyos[-1]), False
        self.otros = [[list(m), 0.0] for m in [*suyos, trae] if m != self.mapa]
        self.prueba = self.tanteo = None
        self.ultimos.clear()
        self.quietas.clear()
        self.quieta = [[0.0] * self.n for _ in range(self.n)]
        self._de_nuevo()

    def _sospecha(self, acto: int, i: int, peso: float, cada) -> bool:
        """Recién abierta la rama hay pocas explicaciones, los mapas con que anduvo y el que el cuerpo traía, y lo que ya sabe dice qué tendría que pasar con cada
        una. Se cambia a la primera que es veinte veces más probable, y se descarta la que es veinte veces menos."""
        for o in self.otros:
            o[1] += peso * (cada[o[0].index(acto)][0] - cada[i][0])
        self.otros = [o for o in self.otros if o[1] >= -log(VEINTE)]
        o = max(self.otros, key=lambda o: o[1], default=None)
        if o is None or o[1] <= log(VEINTE):
            return False
        q = next(k for k, p in enumerate(self.otras) if all(o[0][j] == self.mapa[b] for b, j in enumerate(p)))
        self.prueba, self.mapa, self.cambio, self.otros = [self.mapa, 0.0, q, o[1]], o[0], True, []
        self._de_nuevo()
        return True

    def duda(self, mapa) -> None:
        """Se abre una rama que aprendió con este mapa. Si el cuerpo venía con otro, cuál vale lo dice lo que ve que hacen sus actos: el que traía es la
        sospecha, y para volver a él le alcanza con ser veinte veces más probable. No tiene que superar lo que podría dar el azar en toda la vida."""
        firme = self.mapa if self.prueba is None or self.prueba[1] < 0.0 else self.prueba[0]
        self.otro = list(firme) if list(firme) != list(mapa) else None
        self.mapa, self.prueba, self.tanteo = list(mapa), None, None
        self.ultimos.clear()
        self.quietas.clear()
        self.quieta = [[0.0] * self.n for _ in range(self.n)]
        self._de_nuevo()

    def sigue(self) -> None:
        """Se abre otra rama y el cuerpo es el mismo: el mapa queda. Un cambio a prueba se resuelve con lo visto hasta acá, porque las coordenadas de antes
        eran de la otra rama. Lo que venía midiendo, de nuevo: era con las coordenadas de aquella."""
        if self.prueba is not None and self.prueba[1] >= 0.0:
            self.mapa = self.prueba[0]
        self.prueba = self.tanteo = None
        self.ultimos.clear()
        self.quietas.clear()
        self.quieta = [[0.0] * self.n for _ in range(self.n)]
        self._de_nuevo()

    def abrir(self, mapa) -> None:
        """Se abre una rama que usaba otra asignación: lo que venía midiendo era con la otra."""
        if self.mapa != list(mapa):
            self.mapa, self.prueba, self.tanteo = list(mapa), None, None
            self.ultimos.clear()
            self.quietas.clear()
            self.quieta = [[0.0] * self.n for _ in range(self.n)]
            self._de_nuevo()
