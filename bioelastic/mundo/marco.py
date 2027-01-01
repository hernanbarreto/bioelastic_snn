"""El marco propio con cualquier cantidad de ejes (README 6.39): dónde está lo que importa, según el efecto de los propios actos.

Un eje es un par de actos opuestos (atrás, adelante): el cuerpo sabe qué músculos se oponen, y nada más. Por cada eje, cada línea del ojo tiene una
coordenada W, que nace en 0. Todo es local a la línea que se enciende y a las que se acaban de apagar:

  la misma cosa  dos líneas que nunca se encendieron a la vez pueden ser dos lugares de una misma cosa. Lo recuerda una sinapsis por par.
  coordenada     cuando una cosa pasa de la línea v a la q con un acto del eje, W_q - W_v se acerca a m(a), -1 o 1, tanto como ese paso
                 estaba anunciado: lo que el mundo mueve por su cuenta no dice nada de los propios actos.
  anuncio        S aprende, por acto, qué línea se enciende después de cada una; compiten los lugares de una misma cosa.
  ajeno          cuánto sorprende que se encienda, 1 - S con el mejor anuncio, en sus cambios.
  obedece        cuánto se mueve hacia donde empuja el acto, m(a) (W_q - W_v), en los mismos cambios.
  se contagia    cuando una cosa pasa de v a q, las dos líneas emparejan lo que saben de la cosa, tanto como ese paso estaba anunciado. Así lo
                 aprendido en un lugar vale en los demás, y no pasa a las líneas de otra escena.

La onda (onda = hasta cuántas líneas; candidata, README 6.41). Emparejar de a dos líneas vecinas se difunde despacio por una fila: nueve líneas
tardaban unos cincuenta intentos, y más en la red que ya sabía, que recorre menos la escena. Con la onda, después de cada paso la actividad sigue sola
desde lo que ve, para los dos lados de cada eje, a la línea que ese acto más anuncia, y cada tramo acomoda el par igual que un paso real. Solo pasa por
donde el acto contrario se vuelve (el menor de los dos anuncios, si llega a PASO): un paso de verdad se deshace, y el salto con que empieza otro intento
no. No usa el resultado ni agrega ninguna sinapsis. En una rama en reposo no corre, como la coordenada.

Averiguar (averigua = cuánto; candidata, README 6.41). Una línea sin ubicar vale 0, y 0 también es «está en el centro». La red que sabe atrapar se quedaba
quieta ante lo que no sabía dónde estaba, y quieta no lo ubicaba nunca. Acá no saber es una señal: frente a una línea, cada acto con dirección del que
todavía no sabe a dónde lleva, ida y vuelta, recibe un empujón averigua / (1 + veces que ya lo hizo ahí). Termina al saberlo, y si no hay nada que
saber, como contra una pared, se gasta. Lo que ya conoce no cambia. Las veces son de todas las ramas, como S.

Qué líneas son de la misma cosa, por grupo (apagado; en estudio). `juntas` lo mira de a pares, y hay pares de cosas distintas que nunca pueden coincidir:
en Atrapar, 20 entre la pelota y la paleta. Con el tiempo la onda pasaba de una a la otra y corría el mapa ya aprendido. El lazo entre dos líneas es
cuánto se anuncian, ida y vuelta, con el acto que más.
  marco_grupo   la onda no pasa de v a q si una de las dos ya se vio encendida junto con otra línea que se mueve con la otra, y ese lazo es más fuerte
                que el de ellas dos.
  efecto_grupo  de lo que se apagó, lo que se movió es lo que tiene lazo con la línea que se encendió, si algo lo tiene. Así se lee bien lo que
                hicieron los actos aunque `juntas` recién empiece, como al abrir una rama.
  marco_duda    lo que pasa con `juntas` al abrir otra rama. Un par en duda vale mientras explique lo que se ve; cuando se enciende una línea y todo lo
                que se apagó es de otra cosa según esos pares, nada se movió hasta ahí, y esos pares se sueltan.
                  todo  no se borra: queda en duda para todo.
                  lee   se borra, como siempre, para aprender; lo de antes queda en duda solo para leer lo que hizo un acto.

Cada cosa es del eje al que más obedece, y en cada eje manda la más ajena de las suyas. El cuerpo obedece y no es ajeno; el eco de otra línea tampoco es
ajeno; lo que se mueve en otro eje no es de este. Elegir por el producto de las dos no sirve: en Pong la pelota se mueve más sola que por el acto, y
ganaba el cuerpo. El actor y el crítico leen, por eje, de qué lado está, con tres rasgos pesados por cuánto
conoce la línea.
"""
from __future__ import annotations

import numpy as np


PASO = 0.25         # lo menos que se tiene que anunciar un paso, ida y vuelta, para que la onda pase


class MarcoPropio:
    def __init__(self, n: int, n_actos: int, ejes, eta: float = 0.3, lento: float = 0.001, resolucion: float = 1e-6, sorteadas=None, onda: int = 0, averigua: float = 0.0, grupo: bool = False, efecto: bool = False, duda: str = ""):
        self.n, self.eta, self.lento, self.res = int(n), float(eta), float(lento), float(resolucion)
        self.ejes = [(int(a), int(b)) for a, b in ejes]
        if any(not (0 <= x < n_actos) for e in self.ejes for x in e):
            raise ValueError("ejes: pares de actos que existan")
        D = len(self.ejes)
        self.m = np.zeros((n_actos, D))
        for d, (a, b) in enumerate(self.ejes):
            self.m[a, d], self.m[b, d] = -1.0, 1.0
        self.contrario = list(range(n_actos))
        for a, b in self.ejes:
            self.contrario[a], self.contrario[b] = b, a
        self.onda, self.grupo, self.efecto = int(onda), bool(grupo), bool(efecto)
        if self.onda < 0:
            raise ValueError("onda: hasta cuántas líneas, 0 o más")
        self.fija = sorteadas is not None        # el control: las coordenadas quedan como nacieron
        self.W, self.visto = np.array(sorteadas, float).reshape(D, n) if self.fija else np.zeros((D, n)), np.zeros(n)          # una fila por eje
        self.S = np.zeros((n_actos, n, n))
        self.juntas = np.zeros((n, n), bool)
        self.duda, self.viejas = str(duda), np.zeros((n, n), bool)
        if self.duda not in ("", "todo", "lee"):
            raise ValueError("marco_duda: todo o lee")
        self.ajeno, self.obedece, self.cambia = np.zeros(n), np.zeros((D, n)), np.zeros(n)
        self.antes = None
        self.averigua, self.hizo = float(averigua), np.zeros((n_actos, n))       # cuántas veces hizo cada acto frente a cada línea
        if self.averigua < 0:
            raise ValueError("averigua: 0 o más")
        self.manda = [None] * D
        self.lugar = np.zeros(3 * D)
        # ¿mis actos hacen lo que espero? (actos.py). Las coordenadas de siempre siguen a W despacio, para que un cambio no se borre solo
        self.compara, self.lenta, self.efectos = False, np.zeros((D, n)), []

    def lazo(self, v: int, q: int) -> float:
        """Cuánto se anuncian una a la otra, ida y vuelta, con el acto que más."""
        return max((min(float(self.S[a, v, q]), float(self.S[b, q, v])) for a, b in enumerate(self.contrario) if a != b), default=0.0)

    def otra_cosa(self, v: int, q: int) -> bool:
        """Una de las dos se vio encendida junto con otra línea que se mueve con la otra, más atada que ellas dos."""
        x = self.lazo(v, q)
        for b in np.flatnonzero(self.juntas[v] != self.juntas[q]):
            if b != v and b != q:
                y = self.lazo(v if self.juntas[b, q] else q, int(b))
                if y >= PASO and y > x:
                    return True
        return False

    def _comparar(self, z: np.ndarray, on: np.ndarray) -> None:
        """Qué hizo lo último en cada eje con la línea que más obedece ahí: (dónde estaba, 0 si no la movió, 1 + 2 e atrás en el eje e, 2 + 2 e
        adelante, cuánto se conoce). Nada si no se sabe."""
        self.lenta += self.lento * (self.W - self.lenta)
        self.efectos = []
        if self.antes is None:
            return
        for e in range(len(self.ejes)):
            sabe, q = 0.0, 0
            for l in on:
                if self.obedece[e, l] > sabe:
                    sabe, q = float(self.obedece[e, l]), int(l)
            if sabe <= 0.0:
                continue
            peso = float(self.visto[q] / (self.visto[q] + 5.0))
            if self.antes[q]:
                self.efectos.append((q, 0, peso))
                continue
            movio = [(int(v), float(self.lenta[e, q] - self.lenta[e, v])) for v in np.flatnonzero(self.antes & ~z & ~self.juntas[q])]
            movio = [m for m in movio if m[1] != 0.0]
            if self.duda == "lee":              # lo que antes de abrir la rama era de otra cosa, al final
                movio = [m for m in movio if not self.viejas[q, m[0]]] or movio
            if self.efecto and movio:           # si algo de lo que se apagó se mueve con ella, es eso
                atadas = [self.lazo(v, q) for v, _ in movio]
                if max(atadas) >= PASO:
                    movio = [movio[atadas.index(max(atadas))]]
            if movio:                           # de lo que se apagó, lo que más cerca estaba
                v, d = min(movio, key=lambda m: abs(m[1]))
                self.efectos.append((v, 1 + 2 * e + (d > 0.0), peso))

    def de_cada_situacion(self) -> list[np.ndarray]:
        """Lo que cada rama guarda si las coordenadas no son comunes (marco_rama): dónde está cada línea y de quién es. S y `juntas` son de todas."""
        return [self.W, self.visto, self.ajeno, self.cambia, self.obedece]

    def otra_situacion(self) -> None:
        """Qué líneas son lugares de una misma cosa se ve de nuevo (ramas.py, separa)."""
        if self.duda:
            self.viejas |= self.juntas
        if self.duda != "todo":
            self.juntas[...] = False
        self.antes = None

    def _soltar_viejas(self, z: np.ndarray) -> None:
        """Lo que se encendió tuvo que venir de algo que se apagó. Si los pares en duda no dejan de dónde, se sueltan."""
        vino = np.flatnonzero(self.antes & ~z)
        for q in np.flatnonzero(z & ~self.antes):
            if len(vino) and (self.juntas if self.duda == "todo" else self.viejas)[q, vino].all():
                for v in vino[self.viejas[q, vino]]:
                    self.viejas[q, v] = self.viejas[v, q] = False
                    if self.duda == "todo":
                        self.juntas[q, v] = self.juntas[v, q] = False

    def olvidar_paso(self) -> None:
        """Lo que se vio antes no se compara con lo que viene (al despertar)."""
        self.antes = None

    def averiguar(self, logit: np.ndarray) -> None:
        """Empuja a los actos de los que falta saber a dónde llevan, frente a lo que se ve."""
        if self.antes is None:
            return
        on = np.flatnonzero(self.antes)
        for a in range(len(self.m)):
            if not self.m[a].any():
                continue
            for q in on:
                p = np.minimum(self.S[a, q], self.S[self.contrario[a], :, q])
                p[self.juntas[q]] = 0.0
                p[q] = 0.0
                if p.max() < PASO:
                    logit[a] += self.averigua / (1.0 + self.hizo[a, q]) / len(on)

    def _ondear(self, q: int) -> int:
        """Desde la línea q, para los dos lados de cada eje. Devuelve cuántas sinapsis cambiaron."""
        k = 0
        for a in range(len(self.m)):
            if not self.m[a].any():
                continue
            v = q
            for _ in range(self.onda):
                p = np.minimum(self.S[a, v], self.S[self.contrario[a], :, v])
                p[self.juntas[v]] = 0.0
                p[v] = 0.0
                if self.grupo:
                    for j in np.flatnonzero(p >= PASO):
                        if self.otra_cosa(v, int(j)):
                            p[j] = 0.0
                i = int(np.argmax(p))
                if p[i] < PASO:
                    break
                d = 0.5 * self.eta * p[i] * (self.m[a] - (self.W[:, i] - self.W[:, v])) * (self.m[a] != 0.0)
                self.W[:, i] += d
                self.W[:, v] -= d
                k += 2 * int((np.abs(d) >= self.res).sum())
                v = i
        return k

    def ver(self, xr: np.ndarray, acto: int, aprende: bool = True, quieta: bool = False) -> int:
        """Llegó una percepción después de hacer `acto`. Deja `lugar` y devuelve cuántas sinapsis cambiaron. quieta: solo aprende lo que es de
        todas las ramas, S y `juntas`; lo de la rama abierta no cambia."""
        z, k = xr[:self.n] > 0, 0
        on = np.flatnonzero(z)
        if self.duda and self.antes is not None and aprende:
            self._soltar_viejas(z)
        if self.compara:
            self._comparar(z, on)
        if not len(on):
            self.antes, self.lugar[:] = None, 0.0
            return 0
        if aprende and self.antes is not None:
            if self.averigua:
                self.hizo[acto, self.antes] += 1.0
            vino, S, m = np.flatnonzero(self.antes), self.S[acto], self.m[acto]
            mueve = m != 0.0
            for q in np.flatnonzero(z & ~self.antes):
                lugares = ~self.juntas[q]
                lugares[q] = True
                if not quieta:
                    self.ajeno[q] += self.lento * (1.0 - S[vino, q].max() - self.ajeno[q])
                    self.cambia[q] += self.lento * (1.0 - self.cambia[q])
                ob = np.zeros(len(m))
                for v in vino:
                    anuncio = S[v, q]
                    d = -self.eta * S[v]
                    d[q] += self.eta
                    x = (np.abs(d) >= self.res) & lugares
                    S[v] += d * x
                    k += int(x.sum())
                    if not quieta and not z[v] and lugares[v]:         # la misma cosa, que pasó de v a q
                        dif = self.W[:, q] - self.W[:, v]
                        ob = m * dif
                        d = 0.5 * self.eta * anuncio * (m - dif) * (mueve & (not self.fija))
                        self.W[:, q] += d
                        self.W[:, v] -= d
                        g = 0.5 * self.eta * anuncio
                        for x in (self.ajeno, self.cambia, *self.obedece):
                            pasa = g * (x[v] - x[q])
                            x[q] += pasa
                            x[v] -= pasa
                        self.visto[q] += 1.0
                        self.visto[v] += 1.0
                        k += 2 * int((np.abs(d) >= self.res).sum())
                if not quieta:
                    self.obedece[:, q] += self.lento * (ob - self.obedece[:, q])
        if aprende and not quieta and not self.fija and self.onda:
            k += sum(self._ondear(int(q)) for q in on)
        if aprende:
            k += int((~self.juntas[np.ix_(on, on)]).sum())
            self.juntas[np.ix_(on, on)] = True
            if self.duda == "todo":
                self.viejas[np.ix_(on, on)] = False
        self.antes = z
        mejor, self.manda = np.full(len(self.ejes), -1.0), [None] * len(self.ejes)
        for q in on:
            a, d = float(self.ajeno[q]) / max(float(self.cambia[q]), 1e-12), int(np.argmax(self.obedece[:, q]))
            if a > mejor[d]:
                self.manda[d], mejor[d] = int(q), a
        self.lugar[:] = 0.0
        for d, q in enumerate(self.manda):
            if q is not None:
                x, f = float(np.clip(self.W[d, q], -1.0, 1.0)), float(self.visto[q] / (self.visto[q] + 5.0))
                self.lugar[3 * d:3 * d + 3] = f * (np.array([max(-x, 0.0), 1.0 - abs(x), max(x, 0.0)]) - 1.0 / 3.0)
        return k
