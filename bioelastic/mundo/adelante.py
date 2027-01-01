"""Mirar adelante (candidata; adelante = cuántos pasos, 0 la apaga): qué le va a pasar si hace cada acto, aprendido de lo que le pasó.

La red ya siente cuándo el mundo le da o le quita energía. Acá cada línea que ve anuncia, por acto, dos cosas: un cobro y un golpe. Una fila de sinapsis por
distancia:

  a 1 paso    lo que pasó de verdad después de hacer ese acto frente a eso.
  a h pasos   si no pasó nada todavía, lo que ella misma anuncia a h - 1 pasos desde donde quedó, para el acto que ahí le conviene más. Un golpe cierra la cuenta
              de las dos; un cobro, la del cobro.

Así mira varios pasos sin calcular el juego: cada distancia se apoya en la anterior, y se entera de que después podía esquivar aunque esta vez no haya esquivado.
El crítico no sabe eso: espera lo que suele pasar con lo que ella hace, y si siempre la atrapan cerca de algo, estar cerca vale lo mismo haga lo que haga.

Regla local, la de la salida de la red: cambio = eta (lo que pasó - lo que anunciaba) por la línea que estaba encendida. Nada más que la sinapsis, su línea y el
error de la unidad a la que llega. No hay lista de cosas ni de qué es bueno: pared, pelota o perseguidor son las líneas que se encienden.

De a dos líneas. Que algo esté al lado no dice nada sin saber de qué lado, ni dónde está la pelota sin saber hacia dónde va. Cada sinapsis lee dos líneas a la
vez, como una rama de dendrita que solo responde si llegan las dos: su entrada es el producto. Una línea sola es ella con ella misma. Cuantas más sinapsis se
encienden juntas, menos cambia cada una: eta MEDIO / (MEDIO + la suma de sus cuadrados), como la norma del actor.

Cuánto le cree. Cada distancia lleva la media de su error y la de no saber nada, que es anunciar siempre lo habitual. Sabe = 1 - error / error de no saber,
entre 0 y 1. Lo que ve a h pasos pesa el producto de lo que saben todas las distancias hasta h, porque se apoya en ellas. Con 0 no cambia nada.

Cómo elige. Cada acto recibe lo que anuncia, en unidades de lo que está en juego (el mayor entre lo que paga un acierto y lo que cuesta un fallo),
por `fuerza` veces lo que hoy separa al acto que más prefiere del que menos. Si los actos anuncian lo mismo, decide como siempre.

Cada rama guarda lo suyo. Una rama nueva hereda lo que anunciaba la que copia, pero no cuánto le creía: se lo tiene que ganar. En reposo usa y no
aprende, pero sigue midiendo cuánto acierta: contar no es aprender.
Es aprendizaje por diferencias con horizonte fijo (De Asis y otros 2020), con una salida por consecuencia, y su confianza medida.
"""
from __future__ import annotations

import numpy as np

MEDIO = 64.0            # con cuántas sinapsis encendidas cada una aprende la mitad
NACE = -2.0             # el sesgo con que nace: que algo pase es raro
COMO = ("propio", "sortea", "medida", "juzga", "fija", "importa", "parte", "decima")         # lo que está en estudio; el resto de las variantes, solo en el núcleo
OLVIDA = 0.98           # lo que paga un acierto: el mayor reciente


class Adelante:
    def __init__(self, n: int, n_actos: int, pasos: int, eta: float, lento: float, resolucion: float, fuerza: float = 30.0, como: str = "", semilla: int = 0):
        self.n, self.A, self.H = int(n), int(n_actos), int(pasos)
        self.eta, self.lento, self.res, self.fuerza = float(eta), float(lento), float(resolucion), float(fuerza)
        self.como = frozenset(q for q in como.split(",") if q)
        if self.como - set(COMO):
            raise ValueError(f"adelante_como {sorted(self.como - set(COMO))}: solo en el núcleo")
        self.azar = np.random.default_rng([semilla, 5757])
        self.juego = np.array([0.0, 0.0, 1.0])                   # de cada rama: lo que paga, lo que está en juego y cuánto caso le hace
        self.cuanto, self.mayor, self.caso, self.huella, self.delta2, self.consejo = (0.0, 0.0), 0.0, 1.0, 0.0, 0.0, np.zeros(self.A)
        self.W = np.zeros((self.n * (self.n + 1) // 2 + 1, self.H * 2 * self.A))      # par de líneas (el último, el sesgo) x (distancia, cobro o golpe, acto)
        self.W[-1] = NACE
        self.medias = np.zeros((self.H, 2, 3))                    # error, error de no saber, lo habitual
        self.pasa, self.paga, self.cuesta, self.tope = 0, 0.0, 0.0, -np.inf
        self.desconfiar()
        self.olvidar()

    def sinapsis(self) -> list[np.ndarray]:
        return [self.W, self.medias, self.juego]

    def desconfiar(self) -> None:
        """Lo que anuncia todavía no vale nada: las dos medias empiezan iguales."""
        self.caso = 1.0
        self.mayor = 0.0            # en lo nuevo, lo que está en juego es otra cosa
        self.medias[:, :, :2] = 0.25 * self.lento
        self.medias[:, :, 2] = 0.0

    def olvidar(self) -> None:
        """Lo de antes no se compara con lo que viene."""
        self.antes, self.huella = None, 0.0
        self.p = np.zeros((self.H, 2, self.A))

    def siente(self, E: float | None, antes: float | None, gasto: float) -> None:
        """Qué le hizo el mundo en este paso, leído en su energía y su gasto, y cuánto paga un acierto y cuesta un fallo. Con la reserva llena el mundo recorta el
        pago: se sabe que cobró y no cuánto, y vale lo que se recuerda (como senales.Logro)."""
        self.pasa, self.cuanto = 0, (0.0, 0.0)
        if E is None:
            return
        lleno, self.tope = E >= self.tope, max(E, self.tope)
        if antes is None:
            return
        da = E - antes + gasto
        if da > 0.01 * gasto:
            self.pasa = 1
            self.paga = max(da, self.paga if lleno else OLVIDA * self.paga)
        elif da < -0.01 * gasto:
            self.pasa = -1
            self.cuesta = -da if self.cuesta == 0.0 else self.cuesta + 0.1 * (-da - self.cuesta)
        if "medida" in self.como and self.pasa:
            v = self.paga if self.pasa > 0 and lleno else abs(da)
            self.mayor = max(v, self.mayor)
            self.cuanto = (v / self.mayor, 0.0) if self.pasa > 0 else (0.0, v / self.mayor)

    def anota_juego(self) -> None:
        """Lo que está en juego es de la rama abierta: antes de que cambie se deja donde ella lo guarda, y después se lee."""
        self.juego[2] = self.caso
        if "propio" in self.como:
            self.juego[:2] = self.paga, self.mayor if "medida" in self.como else self.cuesta

    def lee_juego(self) -> None:
        self.caso = float(self.juego[2])
        if "propio" in self.como:
            self.paga = float(self.juego[0])
            if "medida" in self.como:
                self.mayor = float(self.juego[1])
            else:
                self.cuesta = float(self.juego[1])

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
        pasa, paga, cuesta = self.pasa, self.paga, self.cuesta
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
            eta = self.eta * MEDIO / (MEDIO + s)
            suerte = self.azar.random() if "sortea" in self.como and aprende else 0.0
            for h in range(self.H):
                if "medida" in self.como:
                    c, g = self.cuanto
                    if h == 0:
                        y = (c, g)
                    else:
                        b = max(range(self.A), key=lambda a: (p[h - 1, 0, a] - p[h - 1, 1, a], -a))      # noqa: B023
                        y = (c + (1.0 - c) * (1.0 - g) * float(p[h - 1, 0, b]), g + (1.0 - g) * float(p[h - 1, 1, b]))
                elif h == 0:
                    y = (float(pasa > 0), float(pasa < 0))
                elif pasa < 0:
                    y = (0.0, 1.0)
                else:
                    b = max(range(self.A), key=lambda a: (paga * p[h - 1, 0, a] - cuesta * p[h - 1, 1, a], -a))      # noqa: B023
                    y = (1.0 if pasa > 0 else float(p[h - 1, 0, b]), float(p[h - 1, 1, b]))
                for k in range(2):
                    m = self.medias[h, k]
                    e = y[k] - float(p0[h, k, acto])
                    d = y[k] - float(m[2])
                    m[0] += self.lento * (e * e - m[0])
                    m[1] += self.lento * (d * d - m[1])
                    m[2] += self.lento * d
                    if not aprende:
                        continue
                    if "sortea" in self.como:           # aprende tantas veces como se equivoca, y siempre lo mismo
                        q = 10.0 if "decima" in self.como else 4.0 if "parte" in self.como else 1.0
                        if suerte >= q * abs(e):
                            continue
                        e = float(np.copysign(max(abs(e), 1.0 / q), e)) if q > 1.0 else float(np.copysign(1.0, e))
                    c = eta * e * x0
                    c *= np.abs(c) >= self.res
                    self.W[on0, (h * 2 + k) * self.A + acto] += c
                    n += int(np.count_nonzero(c))
        self.antes, self.p = (on, x, p), p
        return n

    def prefiere(self, logit: np.ndarray) -> None:
        """Suma a cada acto lo que anuncia, tanto como le cree."""
        self.consejo[:] = 0.0
        paga, cuesta = (1.0, 1.0) if "medida" in self.como else (self.paga, self.cuesta)
        juego = 0.0 if "medida" in self.como and self.mayor == 0.0 else max(paga, cuesta)
        if self.antes is None or juego <= 0.0:
            return
        s, rango = self.sabe(), float(logit.max() - logit.min())
        f = self.fuerza * (1.0 if "fija" in self.como else rango) / juego
        if "juzga" in self.como:
            f = f * self.caso
        for a in range(self.A):
            u = 0.0
            for k, v in ((0, paga), (1, -cuesta)):
                ant = 0.0
                for h in range(self.H):
                    q = float(self.p[h, k, a])
                    u += v * float(s[h, k]) * (q - ant)
                    ant = q
            self.consejo[a] = u
        if "importa" in self.como:          # lo que separa a dos actos menos que lo que suele errar a un paso no los separa
            e = float(np.sqrt(paga * paga * float(self.medias[0, 0, 0]) + cuesta * cuesta * float(self.medias[0, 1, 0])))
            m = max(self.consejo.tolist())
            for a in range(self.A):
                self.consejo[a] = min(float(self.consejo[a]) - m + e, 0.0)
        for a in range(self.A):
            logit[a] += f * float(self.consejo[a])

    def eligio(self, a: int, pi: np.ndarray, gl: float) -> None:
        """Eligió `a` con esas probabilidades: cuánto más de lo habitual siguió el consejo."""
        media = 0.0
        for p, u in zip(pi.tolist(), self.consejo.tolist()):
            media += p * u
        self.huella = self.huella * gl + float(self.consejo[a]) - media

    def juzgar(self, delta: float) -> None:
        """El crítico esperaba otra cosa. Seguir el consejo vale por lo que da de más sobre lo que la red ya esperaba: si da menos, deja de hacerle caso."""
        if "juzga" in self.como:
            self.delta2 += self.lento * (delta * delta - self.delta2)
            if self.delta2 > 0.0:
                self.caso = min(max(self.caso + self.eta * delta / max(self.delta2 ** 0.5, abs(delta)) * self.huella, 0.0), 1.0)
