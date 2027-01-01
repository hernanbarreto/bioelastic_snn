"""Mirar adelante (candidata; adelante = cuántos pasos, 0 la apaga; registro 6.50): qué le va a pasar si hace cada acto, aprendido de lo que le pasó.

La red ya siente cuándo el mundo le da o le quita energía. Acá lo que ve anuncia, por acto y por distancia, dos cosas de 0 a 1: cuánto va a cobrar y cuánto le
van a pegar, en unidades de lo que está en juego, que es lo más grande que le pasó en esta rama.

  a 1 paso    lo que pasó de verdad después de hacer ese acto frente a eso.
  a h pasos   lo que pasó, y por lo que queda, lo que ella misma anuncia a h - 1 pasos desde donde quedó, para el acto que ahí le conviene más. Un golpe entero
              cierra la cuenta de las dos; un cobro entero, la del cobro; los que son una parte, una parte.

Así mira varios pasos sin calcular el juego: cada distancia se apoya en la anterior, y se entera de que después podía esquivar aunque esta vez no haya esquivado.
El crítico no sabe eso: espera lo que suele pasar con lo que ella hace, y si siempre la atrapan cerca de algo, estar cerca vale lo mismo haga lo que haga.

Cuánto, y no si pasó o no. Con la cuenta de sí o no, en W4, donde la paga llega de a poco y moverse cuesta una miga, esa miga valía un golpe y morían todas.

Regla local, la de la salida de la red: cambio = eta (lo que pasó - lo que anunciaba) por la entrada de la sinapsis. Nada más que la sinapsis, su entrada y el
error de la unidad a la que llega. No hay lista de cosas ni de qué es bueno: pared, pelota o perseguidor son las líneas que se encienden.

De a dos líneas. Que algo esté al lado no dice nada sin saber de qué lado, ni dónde está la pelota sin saber hacia dónde va. Cada sinapsis lee dos líneas a la
vez, como una rama de dendrita que solo responde si llegan las dos: su entrada es el producto. Una línea sola es ella con ella misma. Cuantas más sinapsis se
encienden juntas, menos cambia cada una: eta MEDIO / (MEDIO + la suma de sus cuadrados), como la norma del actor.

De a ratos. Un error de FINO o más enseña siempre; uno más chico, tantas veces como le falta para llegar, y entonces enseña FINO. En promedio aprende lo mismo y
cambia muchas menos sinapsis, que es lo que cuesta.

Cuánto le cree. Cada distancia lleva la media de su error y la de no saber nada, que es anunciar siempre lo habitual. Sabe = 1 - error / error de no saber,
entre 0 y 1. Lo que ve a h pasos pesa el producto de lo que saben todas las distancias hasta h, porque se apoya en ellas. Con 0 no cambia nada.

Cómo elige. Solo cuenta lo que importa: al acto que anuncia lo mejor y a los que anuncian casi lo mismo, a menos de lo que ella suele errar a un paso, no les
toca nada; a los demás les resta lo que les falta, por `fuerza` veces lo que hoy separa al acto que más prefiere del que menos. Entre los que quedan parejos decide
como siempre.

Todo esto es de cada rama: lo que anuncia, cuánto le cree y lo que está en juego. Una rama nueva hereda lo que anunciaba la que copia, pero no cuánto le creía ni
lo que estaba en juego: se los tiene que ganar. En reposo usa y no aprende, pero sigue midiendo cuánto acierta: contar no es aprender.

De dónde viene. Es aprendizaje por diferencias con horizonte fijo, con el mejor acto de la distancia anterior como en Q-learning: De Asis, Chan, Pitis, Sutton y
Graves 2020 (https://arxiv.org/abs/1909.03906). Ahí cada distancia suma premios; acá anuncia dos consecuencias, y lo que se agrega es la confianza medida por
distancia, que pese solo lo que importa y las sinapsis de a dos líneas.
"""
from __future__ import annotations

import numpy as np

MEDIO = 64.0            # con cuántas sinapsis encendidas cada una aprende la mitad
FINO = 0.1              # el error desde el que enseña siempre
NACE = -2.0             # el sesgo con que nace: que algo pase es raro
OLVIDA = 0.98           # lo que paga un acierto: el mayor reciente


class Adelante:
    def __init__(self, n: int, n_actos: int, pasos: int, eta: float, lento: float, resolucion: float, fuerza: float = 30.0, semilla: int = 0):
        self.n, self.A, self.H = int(n), int(n_actos), int(pasos)
        self.eta, self.lento, self.res, self.fuerza = float(eta), float(lento), float(resolucion), float(fuerza)
        self.azar = np.random.default_rng([semilla, 5757])
        self.W = np.zeros((self.n * (self.n + 1) // 2 + 1, self.H * 2 * self.A))      # par de líneas (el último, el sesgo) x (distancia, cobro o golpe, acto)
        self.W[-1] = NACE
        self.medias = np.zeros((self.H, 2, 3))                    # error, error de no saber, lo habitual
        self.juego = np.zeros(2)                                  # lo que paga un acierto y lo que está en juego
        self.cuanto, self.tope = (0.0, 0.0), -np.inf              # lo que cobró y lo que le pegaron en este paso; la reserva más llena que tuvo
        self.desconfiar()
        self.olvidar()

    def sinapsis(self) -> list[np.ndarray]:
        return [self.W, self.medias, self.juego]

    def desconfiar(self) -> None:
        """En lo nuevo, lo que anuncia todavía no vale nada, las dos medias empiezan iguales, y lo que está en juego es otra cosa."""
        self.medias[:, :, :2] = 0.25 * self.lento
        self.medias[:, :, 2] = 0.0
        self.juego[1] = 0.0

    def olvidar(self) -> None:
        """Lo de antes no se compara con lo que viene."""
        self.antes = None
        self.p = np.zeros((self.H, 2, self.A))

    def siente(self, E: float | None, antes: float | None, gasto: float) -> None:
        """Qué le hizo el mundo en este paso, leído en su energía y su gasto. Con la reserva llena el mundo recorta el pago: se sabe que cobró y no cuánto, y vale
        lo que se recuerda (como senales.Logro)."""
        self.cuanto = (0.0, 0.0)
        if E is None:
            return
        lleno, self.tope = E >= self.tope, max(E, self.tope)
        if antes is None:
            return
        da = E - antes + gasto
        if abs(da) <= 0.01 * gasto:
            return
        v = abs(da)
        if da > 0.0:
            self.juego[0] = max(da, float(self.juego[0]) * (1.0 if lleno else OLVIDA))
            v = float(self.juego[0]) if lleno else da
        self.juego[1] = max(v, float(self.juego[1]))
        v = v / float(self.juego[1])
        self.cuanto = (v, 0.0) if da > 0.0 else (0.0, v)

    def sabe(self) -> np.ndarray:
        """Por distancia y consecuencia: el producto de lo que sabe cada una hasta ahí."""
        out = np.zeros((self.H, 2))
        for k in range(2):
            c = 1.0
            for h in range(self.H):
                e, b, _ = self.medias[h, k]
                c *= max(0.0, 1.0 - float(e) / float(b))
                out[h, k] = c
        return out

    def ver(self, xr: np.ndarray, acto: int, aprende: bool) -> int:
        """Llegó una percepción después de `acto`. Devuelve cuántas sinapsis cambiaron."""
        l = np.flatnonzero(xr)
        v = xr[l].astype(np.float64)
        i, j = np.triu_indices(len(l))
        on = np.append(l[i] * self.n - l[i] * (l[i] - 1) // 2 + l[j] - l[i], len(self.W) - 1)
        x = np.append(np.where(i == j, v[i], v[i] * v[j]), 1.0)
        z = -(self.W[on] * x[:, None]).sum(0)
        p = (1.0 / (1.0 + np.exp(z))).reshape(self.H, 2, self.A)
        n = 0
        if self.antes is not None:
            on0, x0, p0 = self.antes
            s = 0.0
            for q in x0.tolist():
                s += q * q
            eta, (c, g) = self.eta * MEDIO / (MEDIO + s), self.cuanto
            suerte = self.azar.random() if aprende else 0.0
            for h in range(self.H):
                y = (c, g)
                if h > 0:
                    b = max(range(self.A), key=lambda a: (p[h - 1, 0, a] - p[h - 1, 1, a], -a))      # noqa: B023
                    y = (c + (1.0 - c) * (1.0 - g) * float(p[h - 1, 0, b]), g + (1.0 - g) * float(p[h - 1, 1, b]))
                for k in range(2):
                    m = self.medias[h, k]
                    e = y[k] - float(p0[h, k, acto])
                    d = y[k] - float(m[2])
                    m[0] += self.lento * (e * e - m[0])
                    m[1] += self.lento * (d * d - m[1])
                    m[2] += self.lento * d
                    if not aprende or suerte * FINO >= abs(e):
                        continue
                    w = eta * float(np.copysign(max(abs(e), FINO), e)) * x0
                    w *= np.abs(w) >= self.res
                    self.W[on0, (h * 2 + k) * self.A + acto] += w
                    n += int(np.count_nonzero(w))
        self.antes, self.p = (on, x, p), p
        return n

    def prefiere(self, logit: np.ndarray) -> None:
        """Le resta a cada acto lo que anuncia de menos que el mejor, si importa, tanto como le cree."""
        if self.antes is None or self.juego[1] <= 0.0:
            return
        s, f, us = self.sabe(), self.fuerza * float(logit.max() - logit.min()), []
        for a in range(self.A):
            u = 0.0
            for k, v in ((0, 1.0), (1, -1.0)):
                ant = 0.0
                for h in range(self.H):
                    q = float(self.p[h, k, a])
                    u += v * float(s[h, k]) * (q - ant)
                    ant = q
            us.append(u)
        yerra, mejor = float(np.sqrt(float(self.medias[0, 0, 0]) + float(self.medias[0, 1, 0]))), max(us)
        for a, u in enumerate(us):
            logit[a] += f * min(u - mejor + yerra, 0.0)
