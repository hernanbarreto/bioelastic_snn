"""Breakout de MinAtar (Young y Tian 2019) como mundo de la batería de juegos (README 6.20).

El juego es `minatar.Environment("breakout")` sin cambios: grilla de 10 x 10 con una paleta en la fila
de abajo, una pelota que viaja solo en diagonal y tres filas de ladrillos (filas 1 a 3); +1 por ladrillo
roto; al romperlos todos aparecen tres filas nuevas; el episodio termina cuando la pelota llega al piso.
Acciones pegajosas con probabilidad 0.1 (el default de MinAtar) y el conjunto mínimo de acciones (la
versión v1): izquierda, quieto, derecha. Pone a prueba la asignación de crédito diferida (el golpe de la
paleta ocurre varios pasos antes de que la pelota rompa un ladrillo) y el descubrimiento de estrategias
(abrir un túnel en una columna para que la pelota rebote arriba de los ladrillos).

Necesidad (README 2.5): la energía E la escribe solo el mundo, con los precios de Pong y W4: cada paso
cuesta el basal y, para la red, cada spike esperado y cada sinapsis cambiada; cada ladrillo da energía y
perder la pelota cuesta. La reserva se llena en E_max = 0.7, el equilibrio del genoma. Sin muerte: la
energía puede quedar en deuda. Al perder la pelota, el episodio de MinAtar se reinicia en el mismo paso
y la vida sigue.

Interfaz delgada (vectores, no píxeles): la observación es la grilla de MinAtar decodificada en las
posiciones de sus objetos (pelota, rastro, paleta y ladrillos), y `codificar` la pasa a códigos de lugar:
  * la columna de la pelota relativa a la paleta en 19 sitios (de -9 a +9), con la intensidad del sitio
    activo como código de tasa de la cercanía vertical a la paleta (0.1 arriba, 1 en la fila de la
    paleta): el código de DishBrain y de Pong;
  * la fila de la pelota (10), la columna de la pelota (10) y la columna de la paleta (10), códigos de lugar;
  * el desplazamiento de la pelota en el último paso (pelota menos rastro), dx y dy en {-1, 0, +1} (3 + 3);
  * los ladrillos que quedan en cada columna, de 0 a 1 (10);
  * la copia eferente del último acto (3).
El símbolo que el cerebro anticipa es la dirección diagonal de la pelota (4: arriba-izquierda,
arriba-derecha, abajo-derecha, abajo-izquierda), que es parte de su propia entrada siguiente; no hay
símbolo en el primer paso de cada episodio ni cuando el desplazamiento no es diagonal (tras un rebote
que deja a la pelota en la misma fila o columna).

Controles sin aprendizaje: `AgenteSeguidor` (lleva la paleta a la columna actual de la pelota) e
`AgenteInterceptor` (la lleva a la columna en la que la pelota llegará a la fila 8, desplegando los
rebotes en las paredes; usa la dirección interna del juego y no ve los ladrillos).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from minatar import Environment

IZQ, QUIETO, DER = 0, 1, 2
N_ACTOS = 3
ACCION_MINATAR = (1, 0, 3)          # 'l', 'n', 'r' en el mapa de acciones de MinAtar
N_COL = 10


@dataclass(frozen=True)
class ConfigBreakout:
    pegajosa: float = 0.1        # probabilidad de repetir la acción anterior (MinAtar)
    E0: float = 0.5
    E_max: float = 0.7
    basal: float = 0.0004
    por_spike: float = 1.0e-6
    por_sinapsis: float = 4.0e-8
    pago_ladrillo: float = 0.05
    costo_perdida: float = 0.1
    pago_golpe: float = 0.0      # solo diagnóstico y solo en el núcleo, como los dos que siguen
    piso: float | None = None
    ve_caida: bool = False       # solo diagnóstico y solo en el núcleo: ver también dónde va a caer (diag_breakout_arreglo.py)


class ObsBreakout(NamedTuple):
    bx: int             # columna y fila de la pelota (la fila 0 es la de arriba; la paleta está en la 9)
    by: int
    tx: int             # rastro: la posición de la pelota en el paso anterior
    ty: int
    pos: int            # columna de la paleta
    columnas: np.ndarray    # ladrillos por columna (0..3)
    ladrillos: int      # ladrillos rotos en el último paso
    perdida: bool       # la pelota llegó al piso en el último paso (fin del episodio)
    E: float
    nuevo: bool         # primer paso de un episodio
    r_juego: float      # recompensa del juego (MinAtar)
    fin: bool           # el episodio terminó (pérdida)
    corte: bool         # nunca en Breakout
    antes: object       # la observación previa al reinicio, si el episodio terminó
    direccion: int      # dirección interna del juego (solo para el interceptor)


class MundoBreakout:
    def __init__(self, cfg: ConfigBreakout, semilla: int):
        self.cfg = cfg
        self.env = Environment("breakout", sticky_action_prob=cfg.pegajosa)
        self.env.seed(int(np.random.SeedSequence([semilla, 5150]).generate_state(1)[0]))
        self.env.reset()
        self.t = 0
        self.E = float(cfg.E0)
        self.gasto = 0.0
        self.episodios: list[list] = []
        self._ep = [0, None, 0.0, 0, False, 0, 0]      # [inicio, fin, retorno, largo, terminó, golpes, muros]
        self.golpe = self.limpio = False
        self.desde_arriba = 0
        self.golpes = self.ladrillos_arriba = self.limpiezas = 0
        self._obs = self._leer(0, False, True, None)

    def _leer(self, lad: int, fin: bool, nuevo: bool, antes) -> ObsBreakout:
        g = self.env.env
        return ObsBreakout(int(g.ball_x), int(g.ball_y), int(g.last_x), int(g.last_y), int(g.pos),
                           g.brick_map.sum(0).astype(np.int8), lad, fin, self.E, nuevo, float(lad), fin, False,
                           antes, int(g.ball_dir))

    def observar(self) -> ObsBreakout:
        return self._obs

    def paso(self, accion: int, spikes: float = 0.0, sinapsis: float = 0.0) -> ObsBreakout:
        c = self.cfg
        g0 = self.env.env
        y0, d0 = int(g0.ball_y), int(g0.ball_dir)
        quedan = int(np.count_nonzero(g0.brick_map))
        r, term = self.env.act(ACCION_MINATAR[int(accion)])
        r, term = int(r), bool(term)
        # contadores de la maestría (no cambian el juego): golpe de paleta (la pelota estaba en la fila 8
        # bajando y sigue en juego subiendo: los ladrillos están en las filas 1 a 3), ladrillos rotos con
        # la pelota bajando (desde arriba: la firma del túnel) y muros limpiados
        self.golpe = (not term) and y0 == 8 and d0 in (2, 3) and int(g0.ball_dir) in (0, 1)
        self.desde_arriba = r if d0 in (2, 3) else 0
        self.limpio = quedan > 0 and r > 0 and quedan - r == 0
        self.golpes += int(self.golpe)
        self.ladrillos_arriba += self.desde_arriba
        self.limpiezas += int(self.limpio)
        self._ep[5] += int(self.golpe)
        self._ep[6] += int(self.limpio)
        g = c.basal + c.por_spike * spikes + c.por_sinapsis * sinapsis
        self.gasto += g
        self.E -= g
        self.E += c.pago_ladrillo * r
        if term:
            self.E -= c.costo_perdida
        self.E = float(min(self.E, c.E_max))
        self.t += 1
        self._ep[2] += r
        self._ep[3] += 1
        antes = None
        if term:
            antes = self._leer(r, True, False, None)
            self._ep[1] = self.t
            self._ep[4] = True
            self.episodios.append(self._ep)
            self._ep = [self.t, None, 0.0, 0, False, 0, 0]
            self.env.reset()
        self._obs = self._leer(r, term, term, antes)
        return self._obs

    def cuadro(self) -> list:
        """Lo que el video necesita del paso: t, pelota, rastro, paleta, ladrillos (bits de las filas 1 a
        3), ladrillos rotos, pérdida, energía, número de episodio, golpe de paleta, ladrillos rotos desde
        arriba y muro limpiado."""
        o = self._obs
        g = self.env.env
        bits = int(sum(1 << (10 * (f - 1) + k) for f in range(1, 4) for k in range(10) if g.brick_map[f, k]))
        return [self.t, o.bx, o.by, o.tx, o.ty, o.pos, bits, o.ladrillos, int(o.perdida), round(o.E, 3),
                len(self.episodios), int(self.golpe), self.desde_arriba, int(self.limpio)]


# ---------------------------------------------------------------------- interfaz delgada
N_REL = 2 * N_COL - 1
N_SENTIDOS = N_REL + 3 * N_COL + 6 + N_COL + N_ACTOS      # 68


def desplazamiento(o: ObsBreakout) -> tuple[int, int]:
    return int(np.sign(o.bx - o.tx)), int(np.sign(o.by - o.ty))


def simbolo(o: ObsBreakout) -> int:
    """Dirección diagonal de la pelota en este paso: 0 arriba-izquierda, 1 arriba-derecha, 2
    abajo-derecha, 3 abajo-izquierda (la numeración de MinAtar); -1 si no es diagonal o empieza un
    episodio."""
    if o.nuevo:
        return -1
    dx, dy = desplazamiento(o)
    if dx == 0 or dy == 0:
        return -1
    return (0 if dx < 0 else 1) if dy < 0 else (2 if dx > 0 else 3)


def codificar(o: ObsBreakout, accion_previa: int) -> np.ndarray:
    x = np.zeros(N_SENTIDOS)
    rel = o.bx - o.pos + (N_COL - 1)
    x[rel] = 0.1 + 0.9 * o.by / 9.0
    k = N_REL
    x[k + o.by] = 1.0
    x[k + N_COL + o.bx] = 1.0
    x[k + 2 * N_COL + o.pos] = 1.0
    k += 3 * N_COL
    if not o.nuevo:
        dx, dy = desplazamiento(o)
        x[k + dx + 1] = 1.0
        x[k + 3 + dy + 1] = 1.0
    k += 6
    x[k:k + N_COL] = o.columnas / 3.0
    k += N_COL
    if accion_previa >= 0:
        x[k + accion_previa] = 1.0
    return x


class Interfaz:
    N_SENTIDOS = N_SENTIDOS
    N_ACTOS = N_ACTOS
    OPUESTOS = ((0, 2),)          # qué actos se oponen, atrás y adelante: lo sabe el cuerpo (cerebro.con_cuerpo)
    ACTO_REPOSO = 1            # el acto de reposo, para el sueño (README 6.26)
    codificar = staticmethod(codificar)
    simbolo = staticmethod(simbolo)


# ---------------------------------------------------------------------- controles
class AgenteSeguidor:
    aprende = False

    def __init__(self, cfg: ConfigBreakout | None = None, semilla: int = 0):
        self.spikes = self.sinapsis = 0

    def _ir(self, objetivo: int, pos: int) -> int:
        return QUIETO if objetivo == pos else (DER if objetivo > pos else IZQ)

    def paso(self, o: ObsBreakout) -> int:
        return self._ir(o.bx, o.pos)


def llegada(o: ObsBreakout) -> int:
    """Columna de la pelota cuando llegue a la fila 8 bajando, con los rebotes en las paredes y el techo
    (sin ladrillos ni paleta), con la dirección interna del juego."""
    x, y, d = o.bx, o.by, o.direccion
    for _ in range(40):
        if y == 8 and d in (2, 3):
            return x
        nx = x + (-1 if d in (0, 3) else 1)
        ny = y + (-1 if d in (0, 1) else 1)
        if nx < 0 or nx > 9:
            nx = min(max(nx, 0), 9)
            d = [1, 0, 3, 2][d]
        if ny < 0:
            ny = 0
            d = [3, 2, 1, 0][d]
        if ny >= 9:
            return x
        x, y = nx, ny
    return x


class AgenteInterceptor(AgenteSeguidor):
    def paso(self, o: ObsBreakout) -> int:
        return self._ir(llegada(o), o.pos)


def columna_llegada(x: int, y: int, d: int, ladrillos: np.ndarray, strike: bool = False) -> int:
    """Columna de la pelota al llegar a la fila 8 bajando, simulando las reglas de MinAtar con los
    ladrillos dados (una copia) y sin la paleta."""
    bm = ladrillos.copy()
    for _ in range(400):
        if y == 8 and d in (2, 3):
            return x
        nx = x + (-1 if d in (0, 3) else 1)
        ny = y + (-1 if d in (0, 1) else 1)
        toca = False
        if nx < 0 or nx > 9:
            nx = min(max(nx, 0), 9)
            d = [1, 0, 3, 2][d]
        if ny < 0:
            ny = 0
            d = [3, 2, 1, 0][d]
        elif bm[ny, nx] == 1:
            toca = True
            if not strike:
                strike = True
                bm[ny, nx] = 0
                ny = y
                d = [3, 2, 1, 0][d]
        elif ny == 9:
            return x
        if not toca:
            strike = False
        x, y = nx, ny
    return x


class AgentePlanificador(AgenteSeguidor):
    """Control programado para la maestría: va a la columna en la que la pelota llegará a la fila 8,
    simulando el juego con los ladrillos exactos (información privilegiada: el estado interno de
    MinAtar). Atrapa la pelota sin estrategia: da la eficiencia sin estrategia (ladrillos por golpe) y
    pierde la pelota solo cuando una acción pegajosa lo demora en el último paso."""

    def __init__(self, mundo: "MundoBreakout", semilla: int = 0):
        super().__init__()
        self.m = mundo

    def paso(self, o: ObsBreakout) -> int:
        g = self.m.env.env
        return self._ir(columna_llegada(int(g.ball_x), int(g.ball_y), int(g.ball_dir), g.brick_map, bool(g.strike)),
                        o.pos)


def inferir_direccion(o: ObsBreakout, d_prev: int) -> int:
    """Dirección actual de la pelota inferida de lo que muestra la grilla (pelota, rastro y paleta) y
    de la dirección anterior: con desplazamiento diagonal es esa; tras un rebote el desplazamiento no
    es diagonal y la regla del rebote de MinAtar dice qué componente se invirtió (pared: la horizontal;
    techo o ladrillo: la vertical; paleta: la vertical, y también la horizontal si la paleta estaba en
    la columna de llegada y no debajo de la pelota)."""
    dx, dy = desplazamiento(o)
    if o.nuevo:
        return 2 if o.bx == 0 else 3
    if dx != 0 and dy != 0:
        return (0 if dx < 0 else 1) if dy < 0 else (2 if dx > 0 else 3)
    d = d_prev
    if dx == 0:                                   # pared: se invirtió la horizontal
        d = [1, 0, 3, 2][d]
    if dy == 0:                                   # techo, ladrillo o paleta: se invirtió la vertical
        if o.ty == 8 and o.by == 8 and dx != 0 and o.pos == o.bx:
            d = [2, 3, 0, 1][d]                   # paleta en la columna de llegada: las dos
        else:
            d = [3, 2, 1, 0][d]
    return d


def direccion_sin_memoria(o: ObsBreakout) -> int:
    """Dirección de la pelota inferida solo de la observación de este paso (sin la dirección anterior),
    como la ve una política sin memoria: con desplazamiento diagonal es esa; en la pared la horizontal
    se aleja de la pared; en la fila 8 tras la paleta sube; tras un ladrillo o el techo, se supone que
    baja (lo habitual: el ladrillo se golpea desde abajo). Falla solo cuando la pelota rebota en un
    ladrillo desde arriba (el túnel) o en casos parecidos."""
    dx, dy = desplazamiento(o)
    if o.nuevo:
        return 2 if o.bx == 0 else 3
    if dx != 0 and dy != 0:
        return (0 if dx < 0 else 1) if dy < 0 else (2 if dx > 0 else 3)
    if dx == 0:
        h = 1 if o.bx == 0 else -1
        v = dy if dy != 0 else 1
    else:
        h = dx
        if o.by == 8 and o.ty == 8:
            v = -1
            if o.pos == o.bx:
                h = -dx
        else:
            v = 1
    return (0 if h < 0 else 1) if v < 0 else (2 if h > 0 else 3)


class AgentePlanificadorVector(AgenteSeguidor):
    """El mismo planificador con solo la información de la corriente sensorial de la red: posición de
    la pelota y de la paleta, el desplazamiento de la pelota (pelota menos rastro) y los ladrillos por
    columna, que reconstruye pegados arriba (filas 1 a n); con memoria=True, también la dirección del paso
    anterior (`inferir_direccion`), y sin ella la infiere de un solo paso (`direccion_sin_memoria`), como
    la red, que no tiene recurrencia. Sirve para el diagnóstico de la información de entrada."""

    def __init__(self, cfg=None, semilla: int = 0, memoria: bool = False, ladrillos_exactos=None):
        super().__init__()
        self._d = 2
        self.memoria = memoria
        self._m = ladrillos_exactos

    def paso(self, o: ObsBreakout) -> int:
        self._d = inferir_direccion(o, self._d) if self.memoria else direccion_sin_memoria(o)
        if self._m is not None:
            bm = self._m.env.env.brick_map
        else:
            bm = np.zeros((10, 10))
            for k, n in enumerate(o.columnas):
                bm[1:1 + int(n), k] = 1
        return self._ir(columna_llegada(o.bx, o.by, self._d, bm), o.pos)


def retornos(res: dict) -> np.ndarray:
    return np.array([e[2] for e in res["episodios"]], float)
