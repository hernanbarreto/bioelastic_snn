"""El tren: llevar un metro de una estación a la otra y parar en la marca, a horario, con poca energía y sin sacudir. SIMULACIÓN CON FÍSICA PÚBLICA: no es
apta para usar en un tren ni dice nada sobre la seguridad de uno.

La física, y de dónde sale:
  avance      M' dv/dt = F - R(v) - M g i. M' lleva la masa que gira: 1.08 veces la tara (entre 1.05 y 1.15 es lo usual; arXiv 2609.05493, ec. 1).
  resistencia Davis 1926: R' = 1.3 + 29/w + 0.045 V + 0.0005 a V^2 / (w n), en libras por tonelada corta, con w la carga por eje, V en millas por hora, a la
              superficie frontal en pies cuadrados y n los ejes del coche (rosap.ntl.bts.gov/view/dot/79072; la forma está en dot/79083).
  adherencia  la fuerza no pasa de mu por el peso que llevan los ejes que la hacen: todos al frenar, dos de cada tres al traccionar. Riel seco, 0.20; mojado, 0.10;
              con humedad y suciedad puede caer por debajo de 0.03 (RAIB 25/2006, parte 3, punto 9). Acá, seco 0.20 y con lluvia de 0.05 a 0.10.
  mando       freno de servicio hasta 1.0 m/s2, y lo que pide el mando cambia a lo sumo 0.75 m/s3: los dos son los de la especificación del ministerio indio
              de desarrollo urbano para metros (2017). Tracción hasta 1.0 m/s2, y desde 11 m/s a potencia constante.
Inventado, y dicho: seis coches de 38 t vacíos, hasta 84 t de pasajeros, las cinco estaciones, sus distancias y pendientes, y que el tren no compensa su carga
(los de verdad la pesan). Por eso una misma palanca frena distinto según cuánta gente lleva.

Qué cambia sin aviso: la carga, en cada estación; la lluvia, que empieza y termina cada tanto. La pendiente cambia con el lugar. La red no recibe ninguna de
las tres: siente cuánto acelera, y una luz si patina.

Lo que hace: cada medio segundo sube un punto la palanca, la deja o la baja. Nueve puntos, de freno pleno a tracción plena. Lo que ve: cuánto falta hasta la
marca y a qué velocidad va, cuánto tendría que frenar para parar ahí (v^2 / 2d, lo que un conductor ve venir; Lee 1976), cuánto acelera, la palanca, cuánto
atraso lleva, en qué tramo está y si patina.

La medida es la del oficio, por viaje: error de parada en centímetros (30 es lo que piden las puertas de andén), atraso en segundos, energía en kWh, la mayor
aceleración, cuánto sacude (lo que cambia la aceleración, en m/s3, de media) y el tirón al detenerse, que es cuánto venía frenando cuando se paró.

El pago. El viaje cuesta la energía que gasta mientras la gasta, y lo que sacude a los pasajeros mientras los sacude: el cuadrado de lo que cambia la aceleración
en cada paso, que sumado es la medida usual de suavidad (la integral del tirón al cuadrado; Flash y Hogan 1985). Mover la palanca un punto en cada paso durante
todo el viaje cuesta alrededor de la cuarta parte de lo que paga. Cuánto vale eso contra un minuto de atraso es una elección, no un dato. Al parar paga según cuán cerca quedó y cuán a horario, menos el tirón. Pasarse más de 5 metros o
no llegar en vez y media el horario termina el viaje y cuesta.

Tres tareas. "freno" es solo la parada: empieza a velocidad de crucero cerca de la estación, sin horario. "viaje" es de estación a estación. "tramo" es como se
practica en un simulador: dos de cada diez salidas son desde la estación, y las demás, desde cualquier lugar del recorrido, a la hora y a la velocidad que dice
el horario; los viajes enteros se cuentan aparte.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np

BAJA, DEJA, SUBE = 0, 1, 2
N_ACTOS = 3
G, DT, SUB = 9.81, 0.5, 5
TARA, GENTE, COCHES, EJES, GIRA = 228_000.0, 84_000.0, 6, 24, 0.08
FRENO, TRACCION, V_BASE, V_MAX, TIRON = 1.0, 1.0, 11.0, 80 / 3.6, 0.75
NOMINAL = TARA * (1 + GIRA) + 0.5 * GENTE       # la masa con que está ajustada la palanca
SECO, MOJADO, MOTRICES = 0.20, (0.05, 0.10), 2 / 3
TOPE = 4                                        # puntos de freno y de tracción
MARCA, LEJOS = 0.30, 5.0
# los cinco tramos: metros, y pendiente (por mil) desde cada metro
TRAMOS = ((700.0, ((0, 0), (200, 15), (450, 0))), (1100.0, ((0, 0), (300, -25), (800, 0))), (900.0, ((0, 5), (500, 30), (750, 5))),
          (1500.0, ((0, 0), (400, -15), (900, 20), (1300, 0))), (1200.0, ((0, 0), (600, -30), (1000, -10))))


@dataclass(frozen=True)
class ConfigTren:
    tarea: str = "viaje"
    lluvia: tuple = (0.03, 0.06)        # por viaje, la probabilidad de que empiece y de que termine
    pago: float = 0.4                   # el viaje perfecto; en «freno», la mitad, que dura la mitad. Con eso el control clásico paga lo que gasta la red al aprender
    falla: float = 0.1
    kwh: float = 0.002
    tiron: float = 0.05                 # por cada m/s2 de freno al detenerse, desde 0.3
    sacude: float = 0.01                # por el cuadrado de lo que cambia la aceleración, en cada paso
    E0: float = 0.5
    E_max: float = 0.7
    basal: float = 0.0004
    por_spike: float = 1.0e-6
    por_sinapsis: float = 4.0e-8


class Estado(NamedTuple):
    """Lo que la física necesita."""
    x: float                # metros desde la salida
    v: float
    f: float                # lo que pide el mando ya aplicado, en m/s2 de la masa nominal
    punto: int
    a: float                # la aceleración que se siente
    patina: bool
    julios: float


def resistencia(v: float, masa: float) -> float:
    """Davis 1926, en newtons, para los seis coches."""
    w = masa / 907.185 / EJES           # toneladas cortas por eje
    V = v * 2.23694
    return (1.3 + 29.0 / w + 0.045 * V + 0.0005 * 110.0 * V * V / (w * EJES / COCHES)) / 2000.0 * masa * G


def pendiente(tramo: int, x: float) -> float:
    i = 0.0
    for desde, p in TRAMOS[tramo][1]:
        if x >= desde:
            i = p
    return i / 1000.0


def avanzar(s: Estado, punto: int, tramo: int, masa: float, mu: float) -> tuple[Estado, float]:
    """Medio segundo. Devuelve también la mayor aceleración, en valor absoluto. El freno detiene el tren y no lo hace retroceder."""
    x, v, f, a, J = s.x, s.v, s.f, s.a, s.julios
    pide, h, mayor, patina = punto / TOPE * (TRACCION if punto > 0 else FRENO), DT / SUB, 0.0, False
    inercia = masa + GIRA * TARA
    for _ in range(SUB):
        if v <= 0.0 and pide <= 0.0:
            a = 0.0
            f = pide
            break
        f += min(max(pide - f, -TIRON * h), TIRON * h)
        F = f * NOMINAL
        if F > 0.0:
            F = 0.0 if v >= V_MAX else F * min(1.0, V_BASE / max(v, 0.1))
            tope = mu * masa * MOTRICES * G
        else:
            tope = mu * masa * G
        if abs(F) > tope:
            F, patina = math.copysign(tope, F), True
        a = (F - (resistencia(v, masa) if v > 0.0 else 0.0) - masa * G * pendiente(tramo, x)) / inercia
        if v <= 0.0 and a <= 0.0:
            a = 0.0
            continue
        w = v + a * h
        if w <= 0.0:                                    # se detiene en el medio
            x += v * v / (-2.0 * a)
            v = 0.0
        else:
            x += 0.5 * (v + w) * h
            J += max(F, 0.0) * 0.5 * (v + w) * h
            v = w
        mayor = max(mayor, abs(a))
    return Estado(x, v, f, punto, a, patina, J), mayor


def nota(error: float, atraso: float, tiron: float, c: ConfigTren) -> float:
    """Lo que paga una parada a menos de 5 metros."""
    cerca = math.exp(-max(0.0, abs(error) - MARCA))
    hora = 1.0 if c.tarea == "freno" else 1.0 - 0.5 * min(1.0, max(0.0, abs(atraso) - 5.0) / 20.0)
    return c.pago * (0.5 if c.tarea == "freno" else 1.0) * cerca * hora - c.tiron * max(0.0, tiron - 0.3)


def a_que_hora(h, x: float) -> float:
    k = int(np.searchsorted(h[0], x))
    if k == 0 or k == len(h[0]):
        return float(h[1][min(k, len(h[1]) - 1)])
    return float(h[1][k - 1] + (x - h[0][k - 1]) / (h[0][k] - h[0][k - 1]) * (h[1][k] - h[1][k - 1]))


# ---------------------------------------------------------------------- lo que se ve
def _sitios(x: float, c: np.ndarray) -> np.ndarray:
    """Un código de población: los dos sitios vecinos se reparten la actividad."""
    out = np.zeros(len(c))
    k = int(np.searchsorted(c, x))
    if k == 0 or k == len(c):
        out[min(k, len(c) - 1)] = 1.0
    else:
        q = (x - c[k - 1]) / (c[k] - c[k - 1])
        out[k - 1], out[k] = 1.0 - q, q
    return out


C_FALTA = np.concatenate([[-3.0, -1.0, -0.3, 0.0], np.geomspace(0.3, 1500.0, 18)])
C_V = np.linspace(0.0, math.sqrt(V_MAX), 14) ** 2
C_FRENA = np.linspace(0.0, 1.5, 13)
C_A = np.linspace(-1.2, 1.2, 9)
C_ATRASO = np.array([-20.0, -10.0, -4.0, 0.0, 4.0, 10.0, 20.0])
LARGOS = (len(C_FALTA), len(C_V), len(C_FRENA), len(C_A), 2 * TOPE + 1, len(C_ATRASO), len(TRAMOS), 2)
N_OJO = sum(LARGOS)
N_SENTIDOS = N_OJO + N_ACTOS


class Obs(NamedTuple):
    lineas: np.ndarray
    E: float
    simbolo: int
    falta: float                # los leen los controles
    v: float
    a: float
    punto: int
    atraso: float
    tramo: int
    patina: bool
    r_juego: float
    nuevo: bool
    fin: bool
    corte: bool = False
    antes: object = None


class MundoTren:
    def __init__(self, cfg: ConfigTren | None = None, semilla: int = 0, horario=None):
        self.cfg, self.rng = cfg or ConfigTren(), np.random.default_rng([semilla, 7447])
        if self.cfg.tarea not in ("viaje", "freno", "tramo"):
            raise ValueError("tarea: viaje, freno o tramo")
        self.horario = horario or HORARIO
        self.t, self.E, self.gasto = 0, float(self.cfg.E0), 0.0
        self.viajes: list[dict] = []
        self.episodios: list[list] = []
        self.tramo, self.llueve, self.masa, self.mu = len(TRAMOS) - 1, False, TARA + 0.5 * GENTE, SECO
        self._salir()
        self._obs = self._mirar(0.0, True, False)

    def _salir(self) -> None:
        """Otra estación: sube y baja gente, y la lluvia empieza, sigue o para."""
        c, r = self.cfg, self.rng
        self.tramo = (self.tramo + 1) % len(TRAMOS)
        self.llueve = bool(r.random() >= c.lluvia[1]) if self.llueve else bool(r.random() < c.lluvia[0])
        self.mu = float(r.uniform(*MOJADO)) if self.llueve else SECO
        self.masa = TARA + float(np.clip(self.masa - TARA + r.normal(0.0, 0.25) * GENTE, 0.0, GENTE))
        self.k, self.k0, self.mayor, self.sacude, self.r_ep, self.entero = 0, 0, 0.0, 0.0, 0.0, c.tarea != "freno"
        self.largo = TRAMOS[self.tramo][0]
        self.s = Estado(0.0, 0.0, 0.0, 0, 0.0, False, 0.0)
        if c.tarea == "freno":
            v = float(r.uniform(10.0, 18.0))
            # con el riel más resbaladizo, 0.05, todavía alcanza
            self.s = self.s._replace(x=self.largo - v * v / (2 * 0.4) - float(r.uniform(10.0, 40.0)), v=v)
        elif c.tarea == "tramo" and r.random() >= 0.2:
            h = self.horario[self.tramo]
            x = float(r.uniform(0.0, self.largo - 1.0))
            i = min(max(int(np.searchsorted(h[0], x)), 1), len(h[0]) - 1)
            v = float((h[0][i] - h[0][i - 1]) / (h[1][i] - h[1][i - 1]))
            self.s, self.entero = self.s._replace(x=x, v=v), False
            self.k = self.k0 = int(a_que_hora(h, x) / DT)

    def atraso(self) -> float:
        """Contra el horario, que dice a qué hora se pasa por cada lugar."""
        if self.cfg.tarea == "freno":
            return 0.0
        return self.k * DT - a_que_hora(self.horario[self.tramo], self.s.x)

    def _mirar(self, r: float, nuevo: bool, fin: bool, antes=None) -> Obs:
        s, falta, tarde = self.s, self.largo - self.s.x, self.atraso()
        hay = min(s.v * s.v / (2.0 * max(falta, 0.05)), 9.0) if s.v > 0.0 else 0.0
        x = np.concatenate([_sitios(falta, C_FALTA), _sitios(s.v, C_V), _sitios(hay, C_FRENA), _sitios(s.a, C_A), np.eye(2 * TOPE + 1)[s.punto + TOPE],
                            _sitios(tarde, C_ATRASO), np.eye(len(TRAMOS))[self.tramo], np.eye(2)[int(s.patina)]])
        d = hay + s.a                           # lo que hay que frenar menos lo que frena
        return Obs(x, self.E, int(np.searchsorted((-0.15, 0.0, 0.15), d)), falta, s.v, s.a, s.punto, tarde, self.tramo, s.patina, r, nuevo, fin, False, antes)

    def observar(self) -> Obs:
        return self._obs

    def paso(self, a: int, spikes: float = 0.0, sinapsis: float = 0.0) -> Obs:
        c, J, venia = self.cfg, self.s.julios, self.s
        self.s, mayor = avanzar(self.s, min(max(self.s.punto + int(a) - 1, -TOPE), TOPE), self.tramo, self.masa, self.mu)
        self.k += 1
        self.mayor, self.sacude = max(self.mayor, mayor), self.sacude + abs(self.s.a - venia.a)
        r, falta = -c.kwh * (self.s.julios - J) / 3.6e6 - c.sacude * (self.s.a - venia.a) ** 2, self.largo - self.s.x
        paro = self.s.v == 0.0 and venia.v > 0.0 and abs(falta) <= LEJOS
        mal = falta < -LEJOS or self.k * DT > 1.5 * self.horario[self.tramo][1][-1]
        fin, antes = paro or mal, None
        if fin:
            tarde = self.k * DT - self.horario[self.tramo][1][-1] if c.tarea != "freno" else 0.0
            tiron = -self.s.a if paro else 0.0
            r += nota(falta, tarde, tiron, c) if paro and not mal else -c.falla
            self.viajes.append({"t": self.t + 1, "tramo": self.tramo, "llueve": self.llueve, "mu": self.mu, "masa": self.masa, "paro": bool(paro and not mal), "error": falta, "atraso": tarde,
                                "kwh": self.s.julios / 3.6e6, "mayor": self.mayor, "tiron": tiron, "pasos": self.k - self.k0,
                                "sacude": self.sacude / ((self.k - self.k0) * DT), "entero": self.entero})
        g = c.basal + c.por_spike * spikes + c.por_sinapsis * sinapsis
        self.gasto += g
        self.E = float(min(self.E - g + r, c.E_max))
        self.t += 1
        self.r_ep += r
        if fin:
            self.episodios.append([self.t - self.k + self.k0, self.t, self.r_ep, self.k - self.k0, True])
            antes = self._mirar(r, False, True)
            self._salir()
        self._obs = self._mirar(r, fin, fin, antes)
        return self._obs


class Interfaz:
    N_SENTIDOS, N_ACTOS, ACTO_REPOSO = N_SENTIDOS, N_ACTOS, DEJA
    OPUESTOS = ((BAJA, SUBE),)          # qué actos se oponen: lo sabe el cuerpo (cerebro.con_cuerpo)

    @staticmethod
    def codificar(o: Obs, accion_previa: int) -> np.ndarray:
        x = np.zeros(N_SENTIDOS)
        x[:N_OJO] = o.lineas
        if accion_previa >= 0:
            x[N_OJO + accion_previa] = 1.0
        return x

    @staticmethod
    def simbolo(o: Obs) -> int:
        return -1 if o.nuevo else o.simbolo


# ---------------------------------------------------------------------- controles
@dataclass(frozen=True)
class Ajuste:
    """Los números del control clásico. Salen de `exp_tren.py ajustar`, con semillas aparte."""
    b: float = 0.7              # la curva de frenado
    kp: float = 1.0
    margen: float = 0.0         # a cuántos metros antes de la marca apunta
    afloja: float = 0.5         # desde qué velocidad suelta el freno para no dar el tirón
    quieta: float = 0.5         # cuántos puntos tiene que errarle la palanca para moverla
    crucero: tuple = (15.0, 18.0, 16.0, 19.0, 18.0)


class Clasico:
    """Lo de siempre: acelera hasta la velocidad de crucero del tramo, la sostiene, y frena siguiendo v = raíz(2 b d) con un término proporcional al error de
    velocidad. No sabe de lluvia, carga ni pendiente: las corrige cuando se le nota en la velocidad."""
    aprende = False
    spikes = sinapsis = 0

    def __init__(self, q: Ajuste | None = None):
        self.q = q or Ajuste()

    def pide(self, falta: float, v: float, tramo: int, libre: bool) -> float:
        q = self.q
        ref = math.sqrt(2.0 * q.b * max(falta - q.margen, 0.0))
        adelante = v * (DT + q.b / TIRON / 2)                 # lo que recorre hasta que el freno responde
        if math.sqrt(2.0 * q.b * max(falta - q.margen - adelante, 0.0)) > v and not libre:
            return 1.5 * (q.crucero[tramo] - v)
        if v < q.afloja:
            return -0.25
        return -q.b + q.kp * (ref - v)

    def paso(self, o: Obs, libre: bool = False) -> int:
        return self.mueve(self.pide(o.falta, o.v, o.tramo, libre), o.punto)

    def mueve(self, a: float, punto: int) -> int:
        d = min(max(a * TOPE, -TOPE), TOPE) - punto
        return 1 + (d > self.q.quieta) - (d < -self.q.quieta)


class Fisico:
    """Conoce todo lo que la red no: la masa, la adherencia, las pendientes y las ecuaciones. Al salir prueba, en una copia exacta del mundo, muchas maneras de
    hacer el viaje y se queda con la que más paga; cerca de la marca busca entre las secuencias de palanca. Es una cota alcanzable, no el óptimo demostrado."""
    aprende = False
    spikes = sinapsis = 0

    def __init__(self, m: MundoTren, ancho: int = 60):
        self.m, self.ancho, self.plan = m, ancho, []

    def _seguir(self, s: Estado, a: int) -> tuple[Estado, float]:
        """Un paso en la copia, y lo que cuesta."""
        m, c = self.m, self.m.cfg
        n, _ = avanzar(s, min(max(s.punto + a - 1, -TOPE), TOPE), m.tramo, m.masa, m.mu)
        return n, -c.kwh * (n.julios - s.julios) / 3.6e6 - c.sacude * (n.a - s.a) ** 2

    def _llega(self, s: Estado, k: int) -> float:
        m = self.m
        return nota(m.largo - s.x, k * DT - m.horario[m.tramo][1][-1], -s.a, m.cfg)

    def _con(self, q: Ajuste, corta: float) -> tuple[float, list[int], int]:
        """Un viaje entero del clásico con esos números y dejándolo rodar desde `corta`. Devuelve lo que paga, los actos y desde cuál conviene buscar."""
        m, s, k, ctl, A, fino, r = self.m, self.m.s, self.m.k, Clasico(q), [], 0, 0.0
        while True:
            falta = m.largo - s.x
            a = ctl.pide(falta, s.v, m.tramo, False)
            A.append(ctl.mueve(min(a, 0.0) if s.x > corta else a, s.punto))
            if s.v > 3.5 or falta > 20:
                fino = len(A)
            s, p = self._seguir(s, A[-1])
            k, r, falta = k + 1, r + p, m.largo - s.x
            if s.v == 0.0 and A[-1] <= 1 and len(A) > 4:
                return r + (self._llega(s, k) if abs(falta) <= LEJOS else -m.cfg.falla - 0.01 * abs(falta)), A, fino
            if falta < -LEJOS or len(A) > 800:
                return -m.cfg.falla - 1.0, A, fino

    def _planear(self) -> list[int]:
        m = self.m
        V, K = (np.arange(11.0, 22.5, 1.0), (0.35, 0.5, 0.65, 0.8, 2.0)) if m.cfg.tarea != "freno" else ((20.0,), (2.0,))
        frena = (0.4, 0.55, 0.7, 0.8) if m.mu > 0.1 else tuple(x for x in (0.3, 0.4, 0.55, 0.7) if x < 0.9 * m.mu * G)
        _, A, fino = max((self._con(Ajuste(b, 1.0, 0.0, 0.5, q, (float(v),) * len(TRAMOS)), k * m.largo) for v in V for k in K for b in frena for q in (0.5, 1.0)), key=lambda z: z[0])
        # el final, exacto: desde 3.5 m/s busca entre las secuencias, quedándose con las que mejor encaminadas van
        s, k, r = m.s, m.k, 0.0
        for a in A[:fino]:
            s, _ = self._seguir(s, a)
            k += 1
        s1 = s
        for n, a in enumerate(A[fino:]):
            s1, p = self._seguir(s1, a)
            r += p
        listo = [(r + (self._llega(s1, k + len(A) - fino) if s1.v == 0.0 and abs(m.largo - s1.x) <= LEJOS else -9.0), A[fino:])]
        haz, frenar = [(s, [], 0.0)], lambda v: min(0.35, 0.1 + 0.15 * v)
        for j in range(40):
            otro = {}
            for s0, B, r0 in haz:
                for a in (0, 1, 2):
                    if s0.punto + a - 1 > 1 or s0.punto + a - 1 < -TOPE:
                        continue
                    s1, p = self._seguir(s0, a)
                    falta = m.largo - s1.x
                    if s1.v == 0.0:
                        if abs(falta) <= LEJOS:
                            listo.append((r0 + p + self._llega(s1, k + j + 1), [*B, a]))
                    elif falta > -1.0:
                        c = (round(s1.x, 2), round(s1.v, 2), s1.punto)
                        if c not in otro or r0 + p > otro[c][2]:
                            otro[c] = (s1, [*B, a], r0 + p)
            # encaminada: lo que tiene que frenar es parecido a lo que frena, y es poco; y no gastó de más
            haz = sorted(otro.values(), key=lambda z: abs(z[0].v ** 2 / (2 * max(m.largo - z[0].x, 0.02)) - frenar(z[0].v)) + 0.3 * abs(z[0].f + frenar(z[0].v)) - 2 * z[2])[:self.ancho]
            if not haz:
                break
        return A[:fino] + max(listo, key=lambda z: z[0])[1]

    def paso(self, o: Obs) -> int:
        if o.nuevo or not self.plan:
            self.plan = self._planear() or [BAJA]
            self.plan.reverse()
        return self.plan.pop()


def _horario(holgura: float = 1.10) -> list[tuple[np.ndarray, np.ndarray]]:
    """A qué hora pasa por cada lugar un tren con media carga, riel seco y a fondo, con 10 % de holgura: el horario lo escribe alguien que conoce el tren."""
    out = []
    for k, (largo, _) in enumerate(TRAMOS):
        s, ctl, X, T = Estado(0.0, 0.0, 0.0, 0, 0.0, False, 0.0), Clasico(Ajuste(0.8, 1.5, 0.0, 0.5, 0.5, (V_MAX - 0.5,) * len(TRAMOS))), [0.0], [0.0]
        while not (s.v == 0.0 and len(X) > 4):
            s, _ = avanzar(s, s.punto + ctl.mueve(ctl.pide(largo - s.x, s.v, k, False), s.punto) - 1, k, TARA + 0.5 * GENTE, SECO)
            X.append(s.x)
            T.append(T[-1] + DT)
        X[-1] = max(X[-1], largo)
        out.append((np.array(X), holgura * np.array(T)))
    return out


HORARIO = _horario()


def vivir(agente, m: MundoTren, pasos: int) -> MundoTren:
    o = m.observar()
    for _ in range(pasos):
        o = m.paso(agente.paso(o), float(agente.spikes), float(agente.sinapsis))
    return m


def medir(viajes: list[dict], desde: int = 0) -> dict:
    """La del oficio, de los viajes que terminaron desde el paso `desde`. Los errores, en centímetros y solo de los que pararon a menos de 5 metros."""
    V = [v for v in viajes if v["t"] > desde]
    P = [v for v in V if v["paro"]]
    if not P:
        return {"viajes": len(V), "llega": 0.0, "en_la_marca": 0.0}
    q = lambda k: np.array([v[k] for v in P])  # noqa: E731
    e, t = 100 * np.abs(q("error")), q("atraso")
    return {"viajes": len(V), "llega": len(P) / len(V), "en_la_marca": float((e <= 100 * MARCA).sum() / len(V)), "error_cm_mediana": float(np.median(e)), "error_cm_p90": float(np.percentile(e, 90)),
            "atraso_s_medio": float(t.mean()), "a_horario": float((np.abs(t) <= 5).sum() / len(V)), "kwh": float(q("kwh").mean()), "aceleracion_max": float(q("mayor").mean()),
            "sacude": float(q("sacude").mean()), "tiron_al_parar": float(q("tiron").mean()),
            **{f"en_la_marca_{n}": float(np.mean([abs(v["error"]) <= MARCA and v["paro"] for v in U])) if (U := [v for v in V if v["llueve"] == b]) else None for n, b in (("seco", False), ("lluvia", True))}}


VIAJE = ("t", "tramo", "llueve", "mu", "masa", "paro", "error", "atraso", "kwh", "mayor", "tiron", "pasos", "sacude", "entero")


def del_nucleo(r: dict) -> list[dict]:
    """Los viajes de una vida que corrió en el núcleo, como los de `MundoTren.viajes`."""
    return [dict(zip(VIAJE, v)) for v in r["viajes"]]
