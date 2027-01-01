"""La batería: comprar y vender electricidad con precios y demanda reales. Cargar, esperar o descargar, cada media hora.

Los precios son los del mercado mayorista australiano (AEMO), en dólares por MWh, de cinco regiones y 1999 a 2025; también está Elec2, la serie que usan
los trabajos sobre datos que cambian con el tiempo, que solo existe normalizada entre 0 y 1: sobre ella los resultados van en unidades del archivo, no en
dinero, y su escala se hizo con el máximo de toda la serie (experiments/reales/bajar_luz.py dice de dónde sale cada una, su permiso y su suma).

La batería: 1 MW y 4 MWh, ocho medias horas de carga. De cada MWh comprado vuelven 0.85. No cuesta usarla, no se gasta y no mueve el precio: son tres
simplificaciones, y las tres favorecen por igual a todos los que se comparan.

Lo que se sabe y cuándo. Al decidir qué hacer en la media hora t se conocen el precio y la demanda hasta la t - 1. Lo comprado y vendido en t se paga al
precio de t, que se conoce después. Nada usa la serie entera: «caro» y «barato» son contra la última semana, y la unidad de dinero es la mediana de los
últimos 28 días. Las cuatro semanas anteriores al comienzo de la vida son pasado y se conocen al nacer.

La economía es la de los otros mundos: el paso, los spikes y las sinapsis cuestan energía y la reserva se llena en E_max. El dinero entra como energía:
  cuenta="caja"     lo que entra y sale de la cuenta en el momento: cargar cuesta ahora y se recupera al vender. Es la del problema.
  cuenta="margen"   lo que se ganó al vender sobre lo que costó cargar; cargar no cuesta nada en el momento. Suma lo mismo. Para diagnóstico: separa si
                    lo que falla es esperar el fruto de un gasto (Wang y Zhang 2018 pagan así para que su tabla Q aprenda).
Una media hora no da ni quita más de `bocado` de energía: hay precios de 300 veces el habitual y una sola compra dejaría una deuda de meses. El dinero se
cuenta siempre entero. Sin muerte.

Lo que se ve: la hora (24 líneas), cuán caro fue el último precio en la semana (10) y contra lo habitual del mes (7), la demanda en la semana (5), la carga
(9), si es fin de semana (2) y la copia del último acto (3). El símbolo que la red anticipa es en qué cuarto de la semana cae el precio. No hay intentos.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np

DESCARGA, ESPERA, CARGA = 0, 1, 2
N_ACTOS = 3
DIA, SEMANA, MES = 48, 48 * 7, 48 * 28
NIVELES = 8
MWH = 0.5                       # lo que entra o sale en media hora con 1 MW
DATOS = Path("/home/claude/datos/luz")
VECES = np.array([0.0, 0.5, 0.8, 1.25, 2.0, 5.0])        # los cortes de «contra lo habitual del mes»
LARGOS = (24, 10, len(VECES) + 1, 5, NIVELES + 1, 2)
DESDE = np.concatenate([[0], np.cumsum(LARGOS)]).astype(int)
N_OJO = int(DESDE[-1])
N_SENTIDOS = N_OJO + N_ACTOS


@dataclass(frozen=True)
class ConfigBateria:
    rinde: float = 0.85
    cambio: float = 0.05         # energía por cada MWh vendido al precio habitual del mes: con eso la regla de la media paga lo que gasta la red cuando aprende
    bocado: float = 0.3
    cuenta: str = "caja"
    E0: float = 0.5
    E_max: float = 0.7
    basal: float = 0.0004
    por_spike: float = 1.0e-6
    por_sinapsis: float = 4.0e-8


class Cinta(NamedTuple):
    """Una serie, con lo que se puede saber de ella al decidir en cada media hora (índice t: solo usa lo anterior a t)."""
    precio: np.ndarray
    demanda: np.ndarray
    media_hora: np.ndarray      # 0 a 47: la que está por empezar
    finde: np.ndarray
    puesto: np.ndarray          # parte de la última semana con precio menor que el último
    puesto_demanda: np.ndarray
    habitual: np.ndarray        # mediana de los últimos 28 días


def _puesto(x: np.ndarray, n: int) -> np.ndarray:
    """En t: qué parte de los n valores anteriores al último es menor que el último, x[t - 1]; los empates valen medio. 0.5 si todavía no hay n."""
    out = np.full(len(x), 0.5)
    V = np.lib.stride_tricks.sliding_window_view(x, n + 1)[:-1]        # V[i] = x[i .. i + n], para t = i + n + 1
    for i in range(0, len(V), 4096):
        v = V[i:i + 4096]
        out[i + n + 1:i + n + 1 + len(v)] = ((v[:, :-1] < v[:, -1:]).sum(1) + 0.5 * (v[:, :-1] == v[:, -1:]).sum(1)) / n
    return out


def _mediana(x: np.ndarray, n: int) -> np.ndarray:
    """En t: la mediana de los n valores anteriores. Antes de tenerlos, la de los que haya."""
    out = np.full(len(x), np.nan)
    V = np.lib.stride_tricks.sliding_window_view(x, n)[:-1]
    for i in range(0, len(V), 2048):
        v = V[i:i + 2048]
        out[i + n:i + n + len(v)] = np.median(v, axis=1)
    for t in range(1, min(n, len(x))):
        out[t] = np.median(x[:t])
    return out


def cinta(precio, demanda, t0: int, piso: float = 1.0) -> Cinta:
    """t0: minutos desde 1970 del final de la primera media hora. piso: lo habitual no baja de ahí (un dólar; 0.001 en Elec2)."""
    p, d = np.asarray(precio, float), np.asarray(demanda, float)
    m = int(t0) // 30 - 1 + np.arange(len(p))
    return Cinta(p, d, m % DIA, ((m // DIA + 3) % 7 >= 5), _puesto(p, SEMANA), _puesto(d, SEMANA), np.maximum(_mediana(p, MES), piso))


def leer(region: str, desde: int | None = None, largo: int | None = None, carpeta: Path = DATOS) -> tuple[Cinta, int]:
    """La cinta de una región con 28 días antes del comienzo de la vida, y el índice en que empieza. desde: el año. Sin desde, al cumplir los 28 días."""
    with np.load(carpeta / f"{region}.npz") as z:
        p, d, t0 = z["precio"], z["demanda"], int(z["t0"])
    i = MES
    if desde is not None:
        i = max(MES, (int((np.datetime64(f"{desde}-01-01T00:30") - np.datetime64("1970-01-01")) / np.timedelta64(1, "m")) - t0) // 30)
    fin = len(p) if largo is None else i + largo
    if fin > len(p):
        raise ValueError(f"{region} no llega: pide hasta {fin} y hay {len(p)}")
    return cinta(p[i - MES:fin], d[i - MES:fin], t0 + 30 * (i - MES), 0.001 if region == "ELEC2" else 1.0), MES


class Obs(NamedTuple):
    lineas: np.ndarray
    E: float
    simbolo: int
    precio: float               # el último conocido, en dinero: lo leen las reglas
    habitual: float
    media_hora: int
    carga: int
    r_juego: float              # lo que el dinero dio o quitó de energía, sin el costo de vivir: el premio de los otros aprendices
    nuevo: bool = False
    fin: bool = False
    corte: bool = False
    antes: object = None


def cuarto(puesto):
    """El símbolo: en qué cuarto de la semana cae el último precio."""
    return np.minimum((np.asarray(puesto) * 4).astype(int), 3)


def vista(c: Cinta, i: int, n: int) -> np.ndarray:
    """Las líneas que se encienden al decidir en cada media hora de i a i + n, sin la de la carga."""
    j = np.arange(i, i + n)
    return np.stack([DESDE[0] + c.media_hora[j] // 2, DESDE[1] + np.minimum((c.puesto[j] * 10).astype(int), 9),
                     DESDE[2] + np.searchsorted(VECES, c.precio[j - 1] / c.habitual[j], "right"),
                     DESDE[3] + np.minimum((c.puesto_demanda[j] * 5).astype(int), 4), DESDE[5] + c.finde[j].astype(int)], 1)


class MundoBateria:
    def __init__(self, cta: Cinta, desde: int, cfg: ConfigBateria | None = None):
        self.c, self.cfg, self.i0, self.i = cta, cfg or ConfigBateria(), int(desde), int(desde)
        if self.cfg.cuenta not in ("caja", "margen", "premio", "fallos"):       # los dos últimos, solo en el núcleo: la caja, y una sola parte de la red ve el margen
            raise ValueError("cuenta: caja o margen")
        self.t, self.E, self.gasto, self.carga, self.costo = 0, float(self.cfg.E0), 0.0, 0, 0.0
        self.dinero: list[float] = []
        self.cargas: list[int] = []
        self.actos: list[int] = []
        self.episodios: list[list] = []         # un renglón por día: [empieza, termina, dinero, medias horas, True]
        self._obs = self._mirar(0.0, True)

    @property
    def quedan(self) -> int:
        return len(self.c.precio) - self.i

    def _mirar(self, r: float, nuevo: bool = False) -> Obs:
        c, i = self.c, min(self.i, len(self.c.precio) - 1)        # después de la última media hora no hay nada que mirar: repite
        x = np.zeros(N_OJO)
        x[vista(c, i, 1)[0]] = 1.0
        x[DESDE[4] + self.carga] = 1.0
        return Obs(x, self.E, int(cuarto(c.puesto[i])), float(c.precio[i - 1]), float(c.habitual[i]), int(c.media_hora[i]), self.carga, r, nuevo)

    def observar(self) -> Obs:
        return self._obs

    def paso(self, a: int, spikes: float = 0.0, sinapsis: float = 0.0) -> Obs:
        k, c, a = self.cfg, self.c, int(a)
        p, u = float(c.precio[self.i]), k.cambio / float(c.habitual[self.i])
        plata = gana = 0.0
        if a == CARGA and self.carga < NIVELES:
            plata = gana = -p * MWH / k.rinde
            self.costo += -plata
            self.carga += 1
            if k.cuenta == "margen":
                gana = 0.0
        elif a == DESCARGA and self.carga > 0:
            plata = gana = p * MWH
            parte = self.costo / self.carga
            self.costo -= parte
            self.carga -= 1
            if k.cuenta == "margen":
                gana -= parte
        r = min(max(gana * u, -k.bocado), k.bocado)
        g = k.basal + k.por_spike * spikes + k.por_sinapsis * sinapsis
        self.gasto += g
        self.E = float(min(self.E - g + r, k.E_max))
        self.dinero.append(plata)
        self.cargas.append(self.carga)
        self.actos.append(a)
        self.t += 1
        self.i += 1
        if self.t % DIA == 0:
            self.episodios.append([self.t - DIA, self.t, float(sum(self.dinero[-DIA:])), DIA, True])
        self._obs = self._mirar(r)
        return self._obs


class Interfaz:
    N_SENTIDOS, N_ACTOS, ACTO_REPOSO = N_SENTIDOS, N_ACTOS, ESPERA
    OPUESTOS = ((DESCARGA, CARGA),)             # qué actos se oponen: lo sabe el cuerpo (cerebro.con_cuerpo)

    @staticmethod
    def codificar(o: Obs, accion_previa: int) -> np.ndarray:
        x = np.zeros(N_SENTIDOS)
        x[:N_OJO] = o.lineas
        if accion_previa >= 0:
            x[N_OJO + accion_previa] = 1.0
        return x

    @staticmethod
    def simbolo(o: Obs) -> int:
        return o.simbolo


# ---------------------------------------------------------------------- comparadores sin red. Ven lo mismo, en números, y recuerdan lo que vieron
class _Regla:
    aprende = False
    spikes = sinapsis = 0


class Esperar(_Regla):
    def paso(self, o: Obs) -> int:
        return ESPERA


class HoraFija(_Regla):
    """Carga de 2 a 6 y descarga de 17 a 21, todos los días: la costumbre de la noche barata y la tarde cara, escrita antes de mirar los precios."""

    def paso(self, o: Obs) -> int:
        return CARGA if 4 <= o.media_hora < 12 else DESCARGA if 34 <= o.media_hora < 42 else ESPERA


class MediaMovil(_Regla):
    """Carga si el último precio está por debajo de la media de la última semana y descarga si está por encima, con el margen que pide la pérdida de la
    batería repartido entre los dos lados. Nace con la semana anterior, que se conoce."""

    def __init__(self, m: MundoBateria, n: int = SEMANA):
        self.h, self.n = list(m.c.precio[m.i - n:m.i - 1]), n
        self.b = m.cfg.rinde ** 0.5

    def paso(self, o: Obs) -> int:
        self.h = [*self.h[-(self.n - 1):], o.precio]
        q = float(np.mean(self.h))
        return CARGA if o.precio < q * self.b else DESCARGA if o.precio > q / self.b else ESPERA


class Perfil(_Regla):
    """Supone que lo que viene se parece a la media de cada media hora en los últimos 28 días y sigue el mejor plan para las próximas 24 horas, que
    rehace cada seis. Es lo que haría alguien prolijo sin ningún aprendizaje. Recorta los picos a 5 veces lo habitual para que uno solo no ordene el mes."""
    CADA = 12

    def __init__(self, m: MundoBateria, dias: int = 28):
        self.dias, self.rinde, self.h, self.k = dias, m.cfg.rinde, list(m.c.precio[m.i - dias * DIA:m.i - 1]), 0

    def paso(self, o: Obs) -> int:
        self.h = [*self.h[-(self.dias * DIA - 1):], o.precio]           # el último es la media hora anterior a la que empieza
        if self.k % self.CADA == 0:
            perfil = np.clip(np.array(self.h).reshape(self.dias, DIA), -5 * o.habitual, 5 * o.habitual).mean(0)
            self.A = plan(perfil, self.rinde)[1]                # la ventana son días enteros: la posición j es la media hora que viene en j
        self.k += 1
        return int(self.A[(self.k - 1) % self.CADA, o.carga])


def plan(precios: np.ndarray, rinde: float) -> tuple[float, np.ndarray]:
    """Programación dinámica hacia atrás: lo más que se puede ganar desde vacía con esos precios, y el mejor acto en cada media hora y carga."""
    V, A = np.zeros(NIVELES + 1), np.empty((len(precios), NIVELES + 1), np.int8)
    Q = np.full((3, NIVELES + 1), -np.inf)
    for t in range(len(precios) - 1, -1, -1):
        p = float(precios[t])
        Q[ESPERA] = V
        Q[DESCARGA, 1:] = V[:-1] + p * MWH
        Q[CARGA, :-1] = V[1:] - p * MWH / rinde
        a = Q.argmax(0)
        mejor = Q[a, np.arange(NIVELES + 1)]
        a[mejor <= Q[ESPERA]] = ESPERA
        A[t], V = a, mejor
    return float(V[0]), A


class Optimo(_Regla):
    """Conoce todos los precios que vienen: el techo. Nadie puede llegar."""

    def __init__(self, m: MundoBateria):
        self.valor, self.A = plan(m.c.precio[m.i:], m.cfg.rinde)
        self.t = 0

    def paso(self, o: Obs) -> int:
        self.t += 1
        return int(self.A[self.t - 1, o.carga])


class TablaQ:
    """Q(lambda) de Watkins en línea con una tabla chica: hora, cuarto de la semana en que cae el precio y carga. El aprendiz clásico de este problema
    (Wang y Zhang 2018). Mismo premio que la red, sin el costo de vivir."""
    aprende = True
    spikes = sinapsis = 0

    def __init__(self, semilla: int, alfa: float = 0.1, gamma: float = 0.99, lam: float = 0.9, eps: float = 0.05):
        self.q, self.rng = np.zeros((24, 4, NIVELES + 1, N_ACTOS)), np.random.default_rng([semilla, 77])
        self.alfa, self.gamma, self.lam, self.eps, self.s, self.z = alfa, gamma, lam, eps, None, []

    def paso(self, o: Obs) -> int:
        s = (o.media_hora // 2, o.simbolo, o.carga)
        q = self.q[s]
        if self.s is not None:
            d = o.r_juego + self.gamma * q.max() - self.q[self.s]
            for k, (x, e) in enumerate(self.z):
                self.q[x] += self.alfa * d * e
                self.z[k] = (x, e * self.gamma * self.lam)
            self.z = [(x, e) for x, e in self.z if e > 0.01]
        libre = self.rng.random() < self.eps
        a = int(self.rng.integers(N_ACTOS)) if libre else int(self.rng.choice(np.flatnonzero(q == q.max())))
        if q[a] < q.max():
            self.z = []
        self.s = (*s, a)
        self.z = [(x, e) for x, e in self.z if x != self.s] + [(self.s, 1.0)]
        return a


def vivir(agente, m: MundoBateria, pasos: int | None = None) -> MundoBateria:
    o = m.observar()
    for _ in range(m.quedan if pasos is None else min(pasos, m.quedan)):
        o = m.paso(agente.paso(o), float(agente.spikes), float(agente.sinapsis))
    return m


def repetir(m: MundoBateria, actos) -> MundoBateria:
    """Los mismos actos en el mundo: la plata, las cargas y los días de una vida que corrió en el núcleo. La energía no, porque faltan los gastos."""
    for a in actos:
        m.paso(int(a))
    return m
