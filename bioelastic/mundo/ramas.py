"""Recordar antes de aprender: ramas dendríticas para situaciones distintas (candidata; README 2.5, regla 10).

Un solo juego de pesos no puede guardar dos respuestas opuestas a lo mismo que se ve: la calle abierta y la calle cerrada. Acá
cada neurona, de la corteza, del actor y del crítico, tiene varias ramas, cada una con sus sinapsis, y una sola está abierta, la
misma en todas. Solo la rama abierta decide y solo ella puede cambiar. Qué rama se abre lo dice una señal común, como la de un
neuromodulador; lo demás es de cada neurona.

Todo cuelga de la suficiencia (suficiencia.py), que ya cuenta los fallos. No hay etiqueta ni modelo del mundo:
  1. Cuando lo que sabe alcanza, la rama abierta se guarda, con la media de lo que se veía.
  2. Cuando deja de alcanzar, la red no aprende todavía: recuerda. Abre las ramas guardadas de a una, primero la que se guardó
     viendo lo más parecido a lo de ahora, y sigue contando fallos con la misma cuenta. La que venía usando también compite: tiene
     una segunda oportunidad, y así dos fallos por azar no abren el aprendizaje.
  3. Dos fallos cercanos descartan una rama. Probar no es aprender: mientras prueba está en reposo y nada cambia.
  4. Si una se sostiene, sigue con esa. Si ninguna alcanza, aprende en una rama nueva, copia de la que más aguantó. Lo guardado
     queda intacto. Si la que más aguantó estaba a medio aprender y es la que se guardó viendo lo más parecido, sigue con ella.

Lo que se ve ordena las candidatas; los fallos deciden. En la calle cerrada se ve lo mismo, y solo los fallos la distinguen.

El desafío también puede cambiar mientras la red todavía aprende, sin haber llegado a saber. Ahí no hay reposo que se rompa. La
señal son dos fallos seguidos en que lo que ve está más lejos de lo que venía viendo que en cualquier momento anterior de esa rama. Lo
anterior son muestras cada 100 pasos, 19 como mínimo, y cuentan recién 1 000 pasos después, para que el cambio no se compare
consigo mismo. Con 19 muestras, un récord por azar ocurre 1 vez en 20, y con el tiempo cada vez menos. Entonces guarda a medias lo
que aprendía y recuerda; esa rama ya no se sigue cambiando: si nada alcanza, aprende en una nueva. No se compara con los fallos
anteriores porque quien casi aprendió casi no falla.

Por qué también la corteza tiene ramas. El actor lee las ocultas, y las ocultas siguen cambiando con lo que se aprende después: una
rama de acción guardada leería otra cosa. Las otras dos salidas, y por qué no:
  * protegerla con el sueño de episodios: el sueño repasa qué símbolo viene, y muchas capas ocultas distintas predicen lo mismo.
    Conserva la salida de la corteza y no la actividad que lee el actor. Queda escrita como alternativa: ramas solo en la acción y
    sueño en la corteza, con 13 % de la memoria (600 sinapsis por rama en lugar de 4 508);
  * que las ramas lean solo la entrada, que es fija: el actor que lee solo la entrada aprende más tarde y peor (README 6.19).
El precio es memoria: una copia de las sinapsis plásticas por rama.

Límite. A lo sumo `maximo` ramas, 8. Recordar no puede costar más que saber: descartar una rama lleva unas 5 oportunidades si falla
0.4 veces por oportunidad, así que revisar 8 lleva 40, menos que las 65 que pide darse por satisfecha. Llena, se borra primero la
que quedó a medio aprender y hace más que no se usa; si no hay, la completa que hace más que no se usa. Lo borrado se pierde.

Energía. Se cobra como sinapsis cambiadas: guardar o abrir una rama, todas las suyas; las dos medias de lo que se ve, cada línea activa; y
el sostén, cada sinapsis guardada una vez cada `sosten` pasos, que hace que cada rama de más cueste mientras exista.
"""
from __future__ import annotations

from collections import deque

import numpy as np


class Rama:
    __slots__ = ("alcanza", "pesos", "usada", "visto")

    def __init__(self, pesos: list[np.ndarray], visto: np.ndarray, alcanza: bool, usada: int):
        self.pesos, self.visto, self.alcanza, self.usada = pesos, visto, bool(alcanza), int(usada)


def parecido(a: np.ndarray, b: np.ndarray) -> float:
    n = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b) / n if n > 0 else 0.0


class Ramas:
    def __init__(self, vivos: list[np.ndarray], n_lineas: int, maximo: int = 8, sosten: float = 1000.0,
                 tau_corto: float = 100.0, tau_largo: float = 1000.0, minimo: int = 19, azar: int | None = None):
        if maximo < 2:
            raise ValueError("ramas: al menos 2")
        # control: con azar = semilla, no prueba ni compara; sigue aprendiendo desde una rama guardada elegida al azar
        self.azar = None if azar is None else np.random.default_rng([int(azar), 8111])
        self.vivos = vivos                      # las sinapsis de la rama abierta: los arreglos que usa la red
        self.n = int(sum(w.size for w in vivos))
        self.maximo, self.sosten, self.minimo = int(maximo), float(sosten), int(minimo)
        self.a_c, self.a_l = 1.0 / float(tau_corto), 1.0 / float(tau_largo)
        self.cerca = np.zeros(n_lineas)         # lo que ve ahora
        self.propio = np.zeros(n_lineas)        # lo que venía viendo con la rama abierta
        self.R: list[Rama] = []
        self.actual: Rama | None = None         # la rama abierta; None si es nueva y todavía no se guardó
        self.prueba = False                     # la abierta está a prueba
        self.cola: list[Rama] = []
        self.aguante: list[tuple[float, Rama]] = []
        self.van = 0.0                          # oportunidades que lleva aguantando la que está a prueba
        self.muestras: deque = deque()          # parecido con lo propio, cada tau_corto pasos, todavía sin contar
        self.piso, self.contadas = np.inf, 0    # el menor parecido de las muestras que ya cuentan, y cuántas son
        self.lejos = 0                          # fallos seguidos más lejos que ese piso
        self._cada = int(tau_corto)
        self._espera = int(np.ceil(tau_largo / tau_corto))
        self._k = 0
        self.dejada: Rama | None = None         # la que dejó a medias porque cambió lo que ve
        self.t = 0
        self._deuda = 0.0
        self.historia: list[tuple[int, str, int]] = []       # (paso, qué, cuántas ramas o cuál)

    # ------------------------------------------------------------------ lo que ve
    def ver(self, x: np.ndarray) -> int:
        self.cerca += self.a_c * (x - self.cerca)
        self.propio += self.a_l * (x - self.propio)
        self._k += 1
        if self._k % self._cada == 0:
            self.muestras.append(parecido(self.cerca, self.propio))
            if len(self.muestras) > self._espera:
                self.piso, self.contadas = min(self.piso, self.muestras.popleft()), self.contadas + 1
        return 2 * int(np.count_nonzero(x))

    # ------------------------------------------------------------------ guardar y abrir
    def guardar(self, alcanza: bool) -> int:
        """Lo que sabe la rama abierta, a la memoria."""
        r = self.actual
        if r is None:
            if len(self.R) >= self.maximo:
                viejo = min(self.R, key=lambda q: (q.alcanza, q.usada))
                self.R = [q for q in self.R if q is not viejo]
                self.historia.append((self.t, "borra", len(self.R)))
            r = self.actual = Rama([w.copy() for w in self.vivos], self.propio.copy(), alcanza, self.t)
            self.R.append(r)
        else:
            for a, w in zip(r.pesos, self.vivos):
                a[...] = w
            r.visto, r.alcanza, r.usada = self.propio.copy(), bool(alcanza), self.t
        self.historia.append((self.t, "guarda" if alcanza else "guarda a medias", len(self.R)))
        return self.n

    def _abrir(self, r: Rama) -> int:
        for w, a in zip(self.vivos, r.pesos):
            w[...] = a
        self._desde(r.visto)
        return self.n

    def _desde(self, visto: np.ndarray) -> None:
        self.propio = visto.copy()
        self.muestras.clear()
        self.piso, self.contadas, self.lejos = np.inf, 0, 0

    # ------------------------------------------------------------------ recordar
    def _recordar(self, suf) -> int:
        self.cola = sorted(self.R, key=lambda r: -parecido(self.cerca, r.visto))
        self.aguante = []
        self.historia.append((self.t, "recuerda", len(self.cola)))
        if self.azar is not None:
            r, self.cola = self.R[int(self.azar.integers(len(self.R)))], []
            self.aguante = [(0.0, r)]
        return self._siguiente(suf)

    def _siguiente(self, suf) -> int:
        """Abre la candidata que sigue, a prueba y en reposo; sin candidatas, a aprender."""
        self.van = 0.0
        if self.cola:
            r = self.actual = self.cola.pop(0)
            self.prueba = True
            suf.cerrada, suf.A, suf.M = True, 0.0, 0.0
            suf.cambios.append((suf.t, True))
            self.historia.append((self.t, "prueba", next(i for i, q in enumerate(self.R) if q is r)))
            return self._abrir(r)
        mejor = max(self.aguante, key=lambda q: q[0])[1]
        n = self._abrir(mejor)
        sigue = not mejor.alcanza and mejor is not self.dejada and mejor is self.aguante[0][1]
        self.actual, self.dejada = mejor if sigue else None, None
        self.prueba = False
        self._desde(self.cerca)
        self.historia.append((self.t, "aprende", next(i for i, q in enumerate(self.R) if q is mejor)))
        return n

    def paso(self, suf, antes: bool, sabe: bool) -> tuple[int, bool]:
        """Un paso, después de contar fallos. antes y sabe: si lo que sabe alcanzaba en el paso anterior y ahora. Devuelve las
        sinapsis cambiadas y si se abrió otra rama."""
        self.t += 1
        self._deuda += self.n * len(self.R) / self.sosten
        n = int(self._deuda)
        self._deuda -= n
        if self.prueba:
            self.van += 1.0 / suf.oportunidad
        if sabe:
            if not antes and not self.prueba:
                n += self.guardar(True)
            elif self.prueba and self.van >= suf.h / suf.pend:       # se sostuvo lo mismo que pide darse por satisfecha
                self.prueba, self.cola, self.dejada, self.actual.usada = False, [], None, self.t
                self.historia.append((self.t, "alcanza", next(i for i, q in enumerate(self.R) if q is self.actual)))
            return n, False
        if antes:                                                     # la abierta dejó de alcanzar
            if self.prueba:
                self.aguante.append((self.van, self.actual))
                return n + self._siguiente(suf), True
            if self.actual is None:
                n += self.guardar(True)
            self.actual.usada = self.t
            return n + self._recordar(suf), True
        if suf.fallo and suf.premio > 0:                              # aprende, y falló: ¿sigue en lo mismo?
            lejos = self.contadas >= self.minimo and parecido(self.cerca, self.propio) < self.piso
            self.lejos = self.lejos + 1 if lejos else 0
            if self.lejos >= 2:
                n += self.guardar(False)
                self.dejada = self.actual
                return n + self._recordar(suf), True
        return n, False
