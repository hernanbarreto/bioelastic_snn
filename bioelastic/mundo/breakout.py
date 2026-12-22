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
        self._ep = [0, None, 0.0, 0, False]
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
        r, term = self.env.act(ACCION_MINATAR[int(accion)])
        r, term = int(r), bool(term)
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
            self._ep = [self.t, None, 0.0, 0, False]
            self.env.reset()
        self._obs = self._leer(r, term, term, antes)
        return self._obs

    def cuadro(self) -> list:
        """Lo que el video necesita del paso: t, pelota, rastro, paleta, ladrillos (bits de las filas 1 a
        3), ladrillos rotos, pérdida, energía y número de episodio."""
        o = self._obs
        g = self.env.env
        bits = int(sum(1 << (10 * (f - 1) + k) for f in range(1, 4) for k in range(10) if g.brick_map[f, k]))
        return [self.t, o.bx, o.by, o.tx, o.ty, o.pos, bits, o.ladrillos, int(o.perdida), round(o.E, 3),
                len(self.episodios)]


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


def retornos(res: dict) -> np.ndarray:
    return np.array([e[2] for e in res["episodios"]], float)
