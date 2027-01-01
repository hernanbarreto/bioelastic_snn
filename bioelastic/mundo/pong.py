"""Pong: el primer banco de vida real del mundo digital (README 6.19).

El juego es el Pong simplificado de DishBrain (Kagan et al. 2022, Neuron 110:3952): una paleta en la
pared derecha, la pelota rebota en las otras tres paredes y en la paleta, y el peloteo termina cuando
la pelota pasa la paleta. Tras errar hay una pausa sin pelota (en DishBrain, 4 s de estimulación
impredecible y 4 s de reposo) y la pelota vuelve a salir desde un lugar y con una dirección al azar.

Necesidad (README 2.5): el organismo tiene energía E que solo el mundo escribe. Cada paso cuesta el
basal y, para la red, cada spike esperado y cada sinapsis cambiada (los precios de W4). Golpear la
pelota da energía; errarla cuesta energía, como la apuesta errada de W4. La reserva se llena en
E_max = 0.7, el equilibrio del genoma: lleno, golpear no reduce el impulso, y errar siempre lo sube.
Sin muerte en la sesión comparable (E puede quedar en deuda y la deuda pesa en el impulso); con
`muerte=True`, quedarse sin energía termina la vida.

Interfaz delgada, en el mundo (no en el cerebro):
  * `codificar`: la corriente sensorial de DishBrain. Código de lugar en 8 sitios de la posición
    vertical de la pelota relativa al centro de la paleta, con la intensidad del sitio activo como
    código de tasa de la distancia horizontal (0.1 lejos, 1 junto a la paleta: 4 a 40 Hz en
    DishBrain); los 8 sitios del paso anterior; la copia eferente del último acto (3).
  * `AgentePong`: el cerebro `CerebroTasas` tal como está (o una versión pasada) con 3 actos (bajar,
    quedarse, subir). La recompensa es la reducción del impulso de energía (Keramati y Gutkin 2014,
    la misma Homeostasis del mundo) y la temperatura y la ganancia salen de la misma Emocion. El
    cerebro anticipa su próxima entrada: el símbolo es el sitio de lugar del paso siguiente agrupado
    en 4 (abajo lejos, abajo cerca, arriba cerca, arriba lejos). No recibe el punto de llegada ni la
    velocidad de la pelota: recibe lo mismo que DishBrain y que el RL de Khajehnejad et al. (2024),
    más la energía.

Controles (sin aprendizaje): `AgenteAzar` (acto uniforme al azar: el control in silico de
DishBrain), `AgenteSeguidor` (lleva la paleta hacia la altura actual de la pelota: un controlador
proporcional sobre el error de seguimiento) y `AgenteInterceptor` (lleva la paleta al punto de
llegada predicho desplegando los rebotes por el método de las imágenes: un control anticipativo).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import NamedTuple

import numpy as np

from .cerebro import DEFECTO_030, DEFECTO_040, DEFECTO_050, DEFECTO_060, CerebroTasas, con_cuerpo
from .genoma import Genoma
from .repaso_despierto import MemoriaReciente
from .senales import Emocion, Homeostasis, Logro

BAJAR, QUIETO, SUBIR = 0, 1, 2
N_ACTOS = 3
OPUESTOS = ((BAJAR, SUBIR),)  # qué actos se oponen, atrás y adelante: lo sabe el cuerpo (cerebro.con_cuerpo)
N_SITIOS = 8


@dataclass(frozen=True)
class ConfigPong:
    ancho: float = 40.0          # x: 0 es la pared del fondo; la cara de la paleta está en x = ancho
    alto: float = 40.0
    paleta: float = 15.0         # largo de la paleta (calibrado con semillas piloto: README 6.19)
    radio: float = 1.0           # radio de la pelota
    v_pelota: float = 1.0        # rapidez de la pelota por paso
    v_paleta: float = 1.0        # desplazamiento de la paleta por paso con bajar o subir
    angulo_max: float = 50.0     # grados respecto de la horizontal, al salir y tras golpear
    giro_golpe: float = 15.0     # perturbación uniforme del ángulo en cada golpe (grados)
    pausa: int = 30              # pasos sin pelota tras errar
    # economía (los precios por spike y por sinapsis de W4)
    E0: float = 0.5
    E_max: float = 0.7           # la reserva llena: igual al equilibrio E_eq del genoma por defecto
    basal: float = 0.0004
    por_spike: float = 1.0e-6
    por_sinapsis: float = 4.0e-8
    pago_golpe: float = 0.15
    costo_error: float = 0.1
    muerte: bool = False         # sin muerte, la energía puede quedar en deuda (E < 0)
    # resolución del código de lugar: 8 sitios como los electrodos de DishBrain. Más sitios es una
    # variante diagnóstica de la prueba de maestría (README 6.19), fuera de la comparación externa
    sitios: int = 8
    # código de lugar de la altura absoluta de la paleta (0: no, como DishBrain); variante diagnóstica
    sitios_paleta: int = 0
    # mundo que evoluciona en la misma vida (README 6.19): desde el paso `evolucion_desde` (> 0), las
    # llegadas a la paleta se agrupan en bloques de `dominio_llegadas`; si un bloque tiene una tasa de
    # golpe >= `dominio_tasa`, el mundo sube un nivel: la pelota pasa a v_pelota (1 + dv_nivel n) y la
    # paleta a max(paleta_min, paleta - dL_nivel n). Como un entrenador: avanza cuando se domina
    evolucion_desde: int = 0
    nivel_max: int = 30
    dv_nivel: float = 0.15
    dL_nivel: float = 0.6
    paleta_min: float = 6.0
    dominio_llegadas: int = 40
    dominio_tasa: float = 0.9


class ObsPong(NamedTuple):
    """Lo que el mundo entrega en cada paso (los controles y la codificación leen de aquí)."""
    bola: bool          # hay pelota en juego (no en la pausa tras errar)
    bx: float
    by: float
    vx: float
    vy: float
    py: float           # centro de la paleta
    golpe: bool         # la paleta golpeó la pelota en el último paso
    error: bool         # la pelota pasó la paleta en el último paso
    E: float


class MundoPong:
    def __init__(self, cfg: ConfigPong, semilla: int):
        self.cfg = cfg
        self.rng = np.random.default_rng([semilla, 7071])
        self.t = 0
        self.E = float(cfg.E0)
        self.vivo = True
        self.py = cfg.alto / 2
        self.bola = False
        self.bx = self.by = self.vx = self.vy = 0.0
        self.espera = 0
        self.golpe = self.error = False
        self.rallies: list[list] = []      # [t_inicio, t_fin, golpes, terminado]
        self.eventos: list[tuple] = []     # (t, 1 golpe | 0 error)
        self.gasto = 0.0
        self.nivel = 0
        self.v_pel = float(cfg.v_pelota)
        self.pal = float(cfg.paleta)
        self._llegadas: list[int] = []
        self.cambios: list[tuple] = []     # (t, nivel nuevo)
        self.bloques_subida: list[int] = []   # golpes del bloque de llegadas que disparó cada subida
        self._sacar()

    def parametros_nivel(self, n: int) -> tuple[float, float]:
        c = self.cfg
        return c.v_pelota * (1.0 + c.dv_nivel * n), max(c.paleta_min, c.paleta - c.dL_nivel * n)

    def _llegada(self, golpe: int) -> None:
        self.eventos.append((self.t + 1, golpe, self.nivel))
        c = self.cfg
        if c.evolucion_desde <= 0 or self.t + 1 < c.evolucion_desde or self.nivel >= c.nivel_max:
            return
        self._llegadas.append(golpe)
        if len(self._llegadas) < c.dominio_llegadas:
            return
        domina = np.mean(self._llegadas) >= c.dominio_tasa
        golpes = int(sum(self._llegadas))
        self._llegadas = []
        if domina:
            self.bloques_subida.append(golpes)
            self.nivel += 1
            v, L = self.parametros_nivel(self.nivel)
            k = v / self.v_pel
            self.vx *= k
            self.vy *= k
            self.v_pel, self.pal = v, L
            h = L / 2
            self.py = float(np.clip(self.py, h, c.alto - h))
            self.cambios.append((self.t + 1, self.nivel))

    # ------------------------------------------------------------------ juego
    def _sacar(self):
        c = self.cfg
        r = c.radio
        self.bx = float(self.rng.uniform(r, c.ancho / 2))
        self.by = float(self.rng.uniform(r, c.alto - r))
        th = np.deg2rad(self.rng.uniform(-c.angulo_max, c.angulo_max))
        sx = 1.0 if self.rng.random() < 0.5 else -1.0
        self.vx = float(sx * self.v_pel * np.cos(th))
        self.vy = float(self.v_pel * np.sin(th))
        self.bola = True
        self.rallies.append([self.t, None, 0, False])

    def observar(self) -> ObsPong:
        return ObsPong(self.bola, self.bx, self.by, self.vx, self.vy, self.py, self.golpe, self.error, self.E)

    def paso(self, accion: int, spikes: float = 0.0, sinapsis: float = 0.0) -> ObsPong:
        c = self.cfg
        self.golpe = self.error = False
        # paleta
        d = (int(accion) - 1) * c.v_paleta
        h = self.pal / 2
        self.py = float(np.clip(self.py + d, h, c.alto - h))
        # pelota
        if not self.bola:
            self.espera -= 1
            if self.espera <= 0:
                self._sacar()
        else:
            r = c.radio
            self.bx += self.vx
            self.by += self.vy
            if self.by < r:
                self.by, self.vy = 2 * r - self.by, -self.vy
            elif self.by > c.alto - r:
                self.by, self.vy = 2 * (c.alto - r) - self.by, -self.vy
            if self.bx < r:
                self.bx, self.vx = 2 * r - self.bx, -self.vx
            elif self.bx >= c.ancho - r and self.vx > 0:
                if abs(self.by - self.py) <= h + r:
                    self.golpe = True
                    self.rallies[-1][2] += 1
                    self.bx = 2 * (c.ancho - r) - self.bx
                    th = np.arctan2(self.vy, abs(self.vx))
                    th += np.deg2rad(self.rng.uniform(-c.giro_golpe, c.giro_golpe))
                    th = float(np.clip(th, -np.deg2rad(c.angulo_max), np.deg2rad(c.angulo_max)))
                    self.vx = -self.v_pel * np.cos(th)
                    self.vy = self.v_pel * np.sin(th)
                    self._llegada(1)
                else:
                    self.error = True
                    self.bola = False
                    self.espera = c.pausa
                    self.rallies[-1][1] = self.t + 1
                    self.rallies[-1][3] = True
                    self._llegada(0)
        # energía: la escribe solo el mundo
        g = c.basal + c.por_spike * spikes + c.por_sinapsis * sinapsis
        self.gasto += g
        self.E -= g
        if self.golpe:
            self.E += c.pago_golpe
        if self.error:
            self.E -= c.costo_error
        self.E = float(min(self.E, c.E_max))
        if c.muerte and self.E <= 0.0:
            self.E = 0.0
            self.vivo = False
        self.t += 1
        return self.observar()


# ---------------------------------------------------------------------- codificación sensorial
def sitio(o: ObsPong, cfg: ConfigPong) -> int:
    """Sitio de lugar (0..sitios-1) de la altura de la pelota relativa al centro de la paleta; -1 sin
    pelota. Los sitios cubren [-alto/2, alto/2] en franjas iguales; los extremos absorben lo que sobra."""
    if not o.bola:
        return -1
    rel = (o.by - o.py) / cfg.alto + 0.5
    return int(np.clip(np.floor(rel * cfg.sitios), 0, cfg.sitios - 1))


def tasa(o: ObsPong, cfg: ConfigPong) -> float:
    """Código de tasa de la distancia horizontal: 0.1 en la pared del fondo, 1 en la paleta."""
    return float(0.1 + 0.9 * np.clip(o.bx / cfg.ancho, 0.0, 1.0))


def simbolo(s: int, sitios: int = 8) -> int:
    """El símbolo que el cerebro anticipa: el sitio agrupado en 4 (abajo lejos, abajo cerca, arriba
    cerca, arriba lejos)."""
    return s * 4 // sitios


N_SENTIDOS = 2 * N_SITIOS + N_ACTOS          # sitios ahora, sitios antes, copia eferente
N_ENTRADA = N_SENTIDOS + 2                   # más hambre y sesgo (solo para el actor y el crítico)


def n_sentidos(cfg: ConfigPong) -> int:
    return 2 * cfg.sitios + N_ACTOS + cfg.sitios_paleta


def n_entrada(cfg: ConfigPong) -> int:
    return n_sentidos(cfg) + 2


def codificar(o: ObsPong, cfg: ConfigPong, previo: np.ndarray, accion_previa: int, hambre: float) -> np.ndarray:
    S = cfg.sitios
    ns = n_sentidos(cfg)
    x = np.zeros(ns + 2)
    s = sitio(o, cfg)
    if s >= 0:
        x[s] = tasa(o, cfg)
    x[S:2 * S] = previo
    if accion_previa >= 0:
        x[2 * S + accion_previa] = 1.0
    if cfg.sitios_paleta:
        k = int(np.clip(np.floor(o.py / cfg.alto * cfg.sitios_paleta), 0, cfg.sitios_paleta - 1))
        x[2 * S + N_ACTOS + k] = 1.0
    x[ns] = hambre
    x[ns + 1] = 1.0
    return x


# ---------------------------------------------------------------------- versiones del cerebro
VERSIONES = {
    # el default vigente (README 4.1): salida en log-odds, velocidad por modo 0.3, tasa 0.1, período crítico de
    # 4 000 pasos, compuerta g3, vuelta que aprende, exploración corregida, recuerdos con repaso repartido, soltar y marco propio,
    # horizonte que sale de su experiencia y repaso hacia atrás, el mapa y notar que los actos hacen otra cosa
    "default": {},
    # el default 0.6.0: el mismo, sin las dos últimas
    "v060": dict(DEFECTO_060),
    # el default 0.5.0: el 0.6.0 sin horizonte ni repaso hacia atrás, y con el marco que no vuelve a separar
    "v050": dict(DEFECTO_050),
    # el default 0.4.0: el mismo, sin recuerdos, soltar ni marco, y durmiendo
    "v040": dict(DEFECTO_040),
    # el default entre 6.26 y 6.37 (paquete 0.3.0): tasa 0.3, sin la vuelta que aprende ni la exploración
    "v030": dict(DEFECTO_030),
    # el default entre 6.14 y 6.26 (paquete 0.2.0): el mismo, sin sueño
    "sin_sueno": dict(DEFECTO_030, sueno=None),
    # el default entre 6.12 y 6.14: salida en log-odds con la tasa 0.1, sin modos
    "logodds_sin_modos": dict(DEFECTO_030, salida="logodds", modos=0.0, eta=0.1, sueno=None),
    # el default hasta 6.12: salida de H3c con la tasa 0.1, sin modos
    "h3c_sin_modos": dict(DEFECTO_030, salida="h3c", modos=0.0, eta=0.1, sueno=None),
    # control de la regla del reservorio: el default con las ocultas fijas al azar
    "reservorio": dict(DEFECTO_030, plasticidad="reservorio", sueno=None),
    # control descriptivo (agregado después de preinscribir): el default con el actor y el crítico
    # leyendo solo la entrada (escala_rasgos 0: las ocultas siguen aprendiendo y cobrándose, pero no
    # llegan a la lectura). Responde si la capa oculta aporta a la acción
    "actor_directo": dict(DEFECTO_030, escala_rasgos=0.0, sueno=None),
}

# argumentos que van debajo de cualquier versión en este proceso. Vacío es el default vigente
BASE: dict = {}


def base_anterior(paquete: str = "0.2.0") -> None:
    """Para los experimentos medidos contra un default anterior: en este proceso, «default» y las versiones que parten de él
    vuelven a ser las de ese paquete. Se llama solo al correr el experimento, no al importarlo."""
    if paquete not in ("0.2.0", "0.3.0", "0.4.0", "0.5.0", "0.6.0"):
        raise ValueError(f"no hay un default {paquete!r}")
    BASE.update({"0.6.0": DEFECTO_060, "0.5.0": DEFECTO_050, "0.4.0": DEFECTO_040}.get(paquete, DEFECTO_030), **({"sueno": None} if paquete == "0.2.0" else {}))


def config_version(version: str) -> dict:
    """Los argumentos de CerebroTasas de una versión, sobre la base del proceso."""
    return {**BASE, **VERSIONES[version]}


class AgentePong:
    """Interfaz delgada entre el mundo Pong y el cerebro. No agrega piezas al cerebro."""

    aprende = True

    def __init__(self, cfg: ConfigPong, semilla: int, version: str = "default", genoma: Genoma | None = None):
        self.cfg = cfg
        g = (genoma or Genoma.defecto()).valores()
        self.g = g
        self.rng = np.random.default_rng(semilla)
        kw = con_cuerpo(config_version(version), OPUESTOS)
        kw.setdefault("accion_reposo", 1)       # dormida, la paleta se queda (README 6.26)
        tendencia = kw.pop("tendencia", 0.0)          # temperatura por la tendencia (README 6.23)
        self.g = g = g.con(**kw.pop("genes", {}))     # genes distintos de los del default (README 6.38)
        self.red = CerebroTasas(n_entrada(cfg), N_ACTOS, g, self.rng, semilla=semilla,
                                sentidos=np.arange(n_sentidos(cfg)), **kw)
        self.homeo = Homeostasis(g)
        self.emo = Emocion(g, tendencia=tendencia)
        self.logro = Logro(self.red.precios, **self.red.logro) if self.red.logro else None      # el resultado como premio (README 6.42)
        # repaso despierto (README 6.25): la memoria reciente la guarda el mundo, no el cerebro
        self.memoria = MemoriaReciente.para(self.red)
        self.previo = np.zeros(cfg.sitios)
        self.sitio_previo = -1
        self.accion = -1
        self.V_prev = None
        self.E_prev = None
        self.spikes = 0
        self.sinapsis = 0

    def _impulso(self, E: float) -> float:
        return self.homeo.D(E, 0.0, 0.0)

    def paso(self, o: ObsPong) -> int:
        g = self.g
        cfg = self.cfg
        if self.E_prev is None:
            self.E_prev = o.E
        Dp, Dn = self._impulso(self.E_prev), self._impulso(o.E)
        r = g.g_recompensa * min(Dp - Dn, Dp)
        if self.logro is not None:
            r = self.logro.paso(o.E, self.spikes, self.sinapsis, r)
            self.red.bien = max(self.logro.u, 0.0)
        self.E_prev = o.E
        hambre = float(np.clip(2.0 * (g.E_eq - o.E) / g.E_eq, 0.0, 1.0))
        self.emo.paso(r, abs(r))
        s = sitio(o, cfg)
        # llega el símbolo que la percepción anterior debía anticipar (válido si había pelota antes y ahora)
        self.red.resultado(simbolo(s, cfg.sitios) if s >= 0 else 0, s >= 0 and self.sitio_previo >= 0, hambre,
                           E=o.E)
        x = codificar(o, cfg, self.previo, self.accion, hambre)
        V = self.red.percibir(x, None)
        if self.V_prev is not None:
            delta = r + getattr(self.red, "gamma", g.gamma) * V - self.V_prev
            self.red.aprender(delta, self.emo.ganancia())
        self.V_prev = V
        if self.memoria is not None:
            self.memoria.tras_aprender(self.red, x, r, self.emo.ganancia())
        sesgo, T = np.zeros(N_ACTOS), self.emo.temperatura()
        a = self.red.actuar(sesgo, T)
        if self.memoria is not None:
            self.memoria.tras_actuar(x, sesgo, T, a)
        self.previo = x[:cfg.sitios].copy()
        self.sitio_previo = s
        self.accion = a
        self.spikes, self.sinapsis = self.red.actividad()
        return self.red.que_hace(a)


class AgenteAzar:
    aprende = False

    def __init__(self, cfg: ConfigPong, semilla: int):
        self.rng = np.random.default_rng([semilla, 31])
        self.spikes = self.sinapsis = 0

    def paso(self, o: ObsPong) -> int:
        return int(self.rng.integers(N_ACTOS))


class AgenteSeguidor:
    """Controlador proporcional con saturación: mueve la paleta hacia la altura actual de la pelota."""
    aprende = False

    def __init__(self, cfg: ConfigPong, semilla: int = 0):
        self.cfg = cfg
        self.spikes = self.sinapsis = 0

    def paso(self, o: ObsPong) -> int:
        if not o.bola:
            return QUIETO
        e = o.by - o.py
        if abs(e) < self.cfg.v_paleta / 2:
            return QUIETO
        return SUBIR if e > 0 else BAJAR


class AgenteSeguidorCodificado:
    """Seguidor que ve solo el código de lugar (la misma información de posición que la red): sube si
    la pelota está en un sitio por encima de los dos centrales, baja si está por debajo y si no se
    queda. Mide si el código alcanza para jugar sin errar en un nivel."""
    aprende = False

    def __init__(self, cfg: ConfigPong, semilla: int = 0):
        self.cfg = cfg
        self.spikes = self.sinapsis = 0

    def paso(self, o: ObsPong) -> int:
        s = sitio(o, self.cfg)
        if s < 0:
            return QUIETO
        c = self.cfg.sitios // 2
        return SUBIR if s > c else BAJAR if s < c - 1 else QUIETO


def llegada(o: ObsPong, cfg: ConfigPong) -> float:
    """Altura de llegada a la línea de la paleta, desplegando los rebotes (método de las imágenes): en
    el espacio desplegado la trayectoria es una recta y la altura real es la onda triangular de la
    altura desplegada. Si la pelota se aleja, primero rebota en la pared del fondo."""
    r = cfg.radio
    x_pal = cfg.ancho - r
    dist = (x_pal - o.bx) if o.vx > 0 else (o.bx - r) + (x_pal - r)
    t = dist / max(abs(o.vx), 1e-9)
    y = o.by - r + o.vy * t
    L = cfg.alto - 2 * r
    y = np.mod(y, 2 * L)
    return float(r + (y if y <= L else 2 * L - y))


class AgenteInterceptor(AgenteSeguidor):
    """Control anticipativo: mueve la paleta hacia el punto de llegada predicho."""

    def paso(self, o: ObsPong) -> int:
        if not o.bola:
            return QUIETO
        e = llegada(o, self.cfg) - o.py
        if abs(e) < self.cfg.v_paleta / 2:
            return QUIETO
        return SUBIR if e > 0 else BAJAR


# ---------------------------------------------------------------------- sesión y métricas
def jugar(agente, cfg: ConfigPong, semilla: int, pasos: int, serie: int = 0,
          grabar: list[tuple[int, int]] | None = None, grabar_niveles: int = 0) -> dict:
    """Una sesión de `pasos` pasos. Devuelve los peloteos y, con serie > 0, la tasa de golpe por
    llegada y el gasto de la red en ventanas de `serie` pasos. Con `grabar`, una lista de ventanas
    [t0, t1), guarda en cada paso de esas ventanas la pelota, la paleta, los golpes y los errores,
    para dibujar videos sin repetir la simulación (no cambia la sesión). Con `grabar_niveles` = N > 0,
    en cada cambio de nivel guarda los N pasos anteriores (adaptado al nivel que deja) y los N
    siguientes (justo después del escalón)."""
    m = MundoPong(cfg, semilla)
    o = m.observar()
    spk = syn = 0.0
    ventanas = []
    vg = ve = 0
    vs = 0.0
    t_sin_energia = None
    graba = sorted(grabar or [])
    grabacion = [{"t0": int(a), "t1": int(b), "cuadros": []} for a, b in graba]
    escalones: list[dict] = []
    buf: list = []
    n_cambios = 0
    for t in range(pasos):
        a = agente.paso(o)
        s_, y_ = float(getattr(agente, "spikes", 0)), float(getattr(agente, "sinapsis", 0))
        spk += s_
        syn += y_
        vs += s_
        o = m.paso(a, s_, y_)
        if grabacion or grabar_niveles:
            cuadro = [t + 1, int(o.bola), round(o.bx, 2), round(o.by, 2), round(o.py, 2), int(o.golpe),
                      int(o.error), round(o.E, 3), m.nivel, round(m.pal, 2)]
            for gr in grabacion:
                if gr["t0"] <= t < gr["t1"]:
                    gr["cuadros"].append(cuadro)
            if grabar_niveles:
                if len(m.cambios) > n_cambios:
                    n_cambios = len(m.cambios)
                    escalones.append({"t": m.cambios[-1][0], "nivel_a": m.nivel, "antes": buf[:], "despues": [],
                                      "bloque": [m.bloques_subida[-1], cfg.dominio_llegadas]})
                if escalones and len(escalones[-1]["despues"]) < grabar_niveles:
                    escalones[-1]["despues"].append(cuadro)
                buf.append(cuadro)
                if len(buf) > grabar_niveles:
                    buf.pop(0)
        vg += int(o.golpe)
        ve += int(o.error)
        if t_sin_energia is None and o.E <= 0.0:
            t_sin_energia = t + 1
        if serie and (t + 1) % serie == 0:
            ventanas.append([t + 1, vg, ve, vs / serie, m.E, m.nivel])
            vg = ve = 0
            vs = 0.0
        if not m.vivo:
            break
    rallies = [[r[0], r[1] if r[1] is not None else m.t, r[2], r[3]] for r in m.rallies]
    return {"pasos": m.t, "vivo": m.vivo, "E_final": m.E, "t_sin_energia": t_sin_energia,
            "rallies": rallies, "eventos": m.eventos,
            "spikes_por_paso": spk / max(m.t, 1), "sinapsis_por_paso": syn / max(m.t, 1),
            "gasto": m.gasto, "serie": ventanas, "cfg": asdict(cfg), "grabacion": grabacion,
            "cambios": m.cambios, "bloques_subida": m.bloques_subida, "nivel_final": m.nivel,
            "escalones": escalones}


def recortar(res: dict, T: int) -> dict:
    """La misma vida vista hasta el paso T (los primeros T pasos son una sesión de T pasos: el
    aprendizaje es en línea y no depende de lo que viene después)."""
    ev = [e for e in res["eventos"] if e[0] <= T]
    R = []
    for r in res["rallies"]:
        if r[0] >= T:
            break
        fin = min(r[1], T)
        g = sum(1 for e in ev if r[0] < e[0] <= fin and e[1] == 1)
        R.append([r[0], fin, g, bool(r[3]) and r[1] <= T])
    return {"pasos": min(T, res["pasos"]), "eventos": ev, "rallies": R}


def metricas(res: dict, corte: float = 0.25, largo: int = 3) -> dict:
    """Métricas de DishBrain por ventana de tiempo: la primera fracción `corte` de la sesión (los
    primeros 5 de 20 minutos) y el resto. Golpes y errores cuentan en la ventana en la que ocurren.
    Largo medio del peloteo = golpes / errores de la ventana (golpes por peloteo terminado, sin el
    sesgo del peloteo que cruza el corte; sin errores en la ventana, golpes / 1: el peloteo en curso
    cuenta como uno); `largo_medio_peloteos` es la media por peloteo, con cada
    peloteo en la ventana en la que termina y el que sigue en curso al final, en el último paso. Aces
    = peloteos sin golpe; largos = peloteos con al menos `largo` golpes (por la ventana en la que
    terminan).
    Tasa de golpe = golpes / (golpes + errores) de las llegadas a la paleta que ocurren en la ventana."""
    T = res["pasos"]
    tc = corte * T
    out = {}
    R = res["rallies"]
    ev = np.array(res["eventos"], float)
    ev = ev.reshape(len(res["eventos"]), -1) if len(ev) else np.zeros((0, 2))
    for nombre, sel in (("primera", lambda f: f <= tc), ("resto", lambda f: f > tc), ("total", lambda f: f >= 0)):
        g = np.array([r[2] for r in R if sel(r[1])], float)
        e = ev[sel(ev[:, 0])] if len(ev) else ev
        n = len(g)
        ng, ne = int((e[:, 1] == 1).sum()), int((e[:, 1] == 0).sum())
        out[nombre] = {
            "peloteos": n,
            "golpes": ng,
            "errores": ne,
            "largo_medio": ng / max(ne, 1),
            "largo_medio_peloteos": float(g.mean()) if n else float("nan"),
            "aces": float((g == 0).mean()) if n else float("nan"),
            "largos": float((g >= largo).mean()) if n else float("nan"),
            "tasa_golpe": ng / (ng + ne) if ng + ne else float("nan"),
        }
    return out
