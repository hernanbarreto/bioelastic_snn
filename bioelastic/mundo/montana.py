"""MountainCar de Gymnasium (MountainCar-v0, acciones discretas) como mundo de la batería (README 6.20).

La dinámica es `gymnasium.envs.classic_control.MountainCarEnv` sin cambios (Moore 1990; Sutton y Barto
2018): un auto sin potencia suficiente en un valle, posición en [-1.2, 0.6], velocidad en [-0.07, 0.07],
tres acciones (empujar a la izquierda, no empujar, empujar a la derecha); llega a la cima con posición
>= 0.5. Como en MountainCar-v0, el episodio se corta a los 200 pasos y vuelve a empezar en el fondo del
valle (posición al azar en [-0.6, -0.4], velocidad 0). La recompensa del juego es -1 por paso: escasa,
porque al azar el auto casi nunca llega a la cima en 200 pasos, y para llegar hay que alejarse primero
de la meta para tomar impulso.

Necesidad (README 2.5): cada paso cuesta energía (el basal y, para la red, los spikes y las sinapsis
cambiadas, con los precios de Pong y W4) hasta llegar a la cima, que da energía. Sin muerte: la energía
puede quedar en deuda. Los episodios se suceden en una misma vida.

Interfaz delgada (vectores, no píxeles): `codificar` pasa la posición y la velocidad a un código de
población de células de lugar en el plano de fase (O'Keefe y Dostrovsky 1971; Pouget, Dayan y Zemel
2000): 9 x 9 campos receptivos gaussianos conjuntivos sobre la posición y la velocidad normalizadas, con
desvío igual al espaciado (cada estado activa unas 9 células), más la copia eferente del último acto. Es
el análogo biológico de la codificación gruesa (CMAC, Albus 1975; Sutton 1996). El símbolo que el
cerebro anticipa es el cuadrante del plano de fase del paso siguiente: a la izquierda o a la derecha
del fondo del valle (-pi/6) y velocidad negativa o no negativa.

Control sin aprendizaje: `AgenteBombeo`, el control por energía (empujar en el sentido de la
velocidad: cada empujón suma energía mecánica, como en el balanceo por energía de Åström y Furuta 2000).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from gymnasium.envs.classic_control.mountain_car import MountainCarEnv

IZQ, NADA, DER = 0, 1, 2
N_ACTOS = 3
POS_MIN, POS_MAX = -1.2, 0.6
VEL_MAX = 0.07
FONDO = -np.pi / 6
K_LUGAR = 9


@dataclass(frozen=True)
class ConfigMontana:
    limite: int = 200            # pasos por episodio (el TimeLimit de MountainCar-v0)
    E0: float = 0.5
    E_max: float = 0.7
    basal: float = 0.0004
    por_spike: float = 1.0e-6
    por_sinapsis: float = 4.0e-8
    pago_cima: float = 0.3


class ObsMontana(NamedTuple):
    x: float            # posición
    v: float            # velocidad
    E: float
    nuevo: bool         # primer paso de un episodio
    r_juego: float      # recompensa del juego (Gymnasium: -1 por paso)
    fin: bool           # llegó a la cima en el último paso
    corte: bool         # el episodio se cortó a los 200 pasos en el último paso
    antes: object       # la observación previa al reinicio, si el episodio terminó o se cortó
    cima: bool          # = fin


class MundoMontana:
    def __init__(self, cfg: ConfigMontana, semilla: int):
        self.cfg = cfg
        self.env = MountainCarEnv()
        s = int(np.random.SeedSequence([semilla, 6060]).generate_state(1)[0])
        st, _ = self.env.reset(seed=s)
        self.t = 0
        self.t_ep = 0
        self.E = float(cfg.E0)
        self.gasto = 0.0
        self.episodios: list[list] = []
        self._ep = [0, None, 0.0, 0, False]
        self._a = NADA
        self._obs = ObsMontana(float(st[0]), float(st[1]), self.E, True, 0.0, False, False, None, False)

    def observar(self) -> ObsMontana:
        return self._obs

    def paso(self, accion: int, spikes: float = 0.0, sinapsis: float = 0.0) -> ObsMontana:
        c = self.cfg
        self._a = int(accion)
        st, r, term, _, _ = self.env.step(int(accion))
        self.t += 1
        self.t_ep += 1
        corte = (not term) and self.t_ep >= c.limite
        g = c.basal + c.por_spike * spikes + c.por_sinapsis * sinapsis
        self.gasto += g
        self.E -= g
        if term:
            self.E += c.pago_cima
        self.E = float(min(self.E, c.E_max))
        self._ep[2] += r
        self._ep[3] += 1
        x, v = float(st[0]), float(st[1])
        antes = None
        if term or corte:
            antes = ObsMontana(x, v, self.E, False, r, bool(term), corte, None, bool(term))
            self._ep[1] = self.t
            self._ep[4] = bool(term)
            self.episodios.append(self._ep)
            self._ep = [self.t, None, 0.0, 0, False]
            st, _ = self.env.reset()
            self.t_ep = 0
            x, v = float(st[0]), float(st[1])
        self._obs = ObsMontana(x, v, self.E, bool(term or corte), float(r), bool(term), corte, antes, bool(term))
        return self._obs

    def cuadro(self) -> list:
        """Lo que el video necesita del paso: t, posición, velocidad, acto, cima, corte, energía,
        número de episodio y paso del episodio."""
        o = self._obs
        x, v = (o.antes.x, o.antes.v) if o.antes is not None else (o.x, o.v)
        return [self.t, round(x, 4), round(v, 5), self._a, int(o.fin), int(o.corte), round(o.E, 3),
                len(self.episodios), self.t_ep]


def altura(x):
    """La forma de la montaña (la del dibujo de Gymnasium)."""
    return np.sin(3 * np.asarray(x)) * 0.45 + 0.55


# ---------------------------------------------------------------------- interfaz delgada
_C = np.linspace(0.0, 1.0, K_LUGAR)
_SIG2 = 2 * (1.0 / (K_LUGAR - 1)) ** 2
N_LUGAR = K_LUGAR * K_LUGAR
N_SENTIDOS = N_LUGAR + N_ACTOS          # 84


def lugar(x: float, v: float) -> np.ndarray:
    u = (x - POS_MIN) / (POS_MAX - POS_MIN)
    w = (v + VEL_MAX) / (2 * VEL_MAX)
    gu = np.exp(-(u - _C) ** 2 / _SIG2)
    gw = np.exp(-(w - _C) ** 2 / _SIG2)
    return np.outer(gu, gw).ravel()


def simbolo(o: ObsMontana) -> int:
    """Cuadrante del plano de fase: 2 (velocidad >= 0) + (a la derecha del fondo del valle); -1 en el
    primer paso de un episodio."""
    if o.nuevo:
        return -1
    return 2 * int(o.v >= 0) + int(o.x >= FONDO)


def codificar(o: ObsMontana, accion_previa: int) -> np.ndarray:
    x = np.zeros(N_SENTIDOS)
    x[:N_LUGAR] = lugar(o.x, o.v)
    if accion_previa >= 0:
        x[N_LUGAR + accion_previa] = 1.0
    return x


class Interfaz:
    N_SENTIDOS = N_SENTIDOS
    N_ACTOS = N_ACTOS
    codificar = staticmethod(codificar)
    simbolo = staticmethod(simbolo)


class AgenteBombeo:
    aprende = False

    def __init__(self, cfg: ConfigMontana | None = None, semilla: int = 0):
        self.spikes = self.sinapsis = 0

    def paso(self, o: ObsMontana) -> int:
        return DER if o.v > 0 else IZQ


def largos(res: dict) -> np.ndarray:
    return np.array([e[3] for e in res["episodios"]], float)


def exitos(res: dict) -> np.ndarray:
    return np.array([e[4] for e in res["episodios"]], bool)
