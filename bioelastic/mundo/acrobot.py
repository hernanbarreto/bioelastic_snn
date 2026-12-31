"""Acrobot de Gymnasium (Acrobot-v1) como mundo de premio escaso no usado para diseñar nada (README, El silencio de la
vida). La interfaz, la economía y los umbrales se fijaron antes de correrlo.

La dinámica es `gymnasium.envs.classic_control.AcrobotEnv` sin cambios (Sutton 1996): un péndulo doble que cuelga, con
torque solo en la articulación del medio (-1, 0 o +1); el episodio termina cuando la punta pasa la altura de un brazo
sobre el eje, y se corta a los 500 pasos.

Economía: la de MountainCar, sin tocar. Cada paso cuesta y llegar da 0.3 de energía. Interfaz: la receta de CartPole,
11 campos gaussianos por variable (los dos ángulos, circulares, y las dos velocidades), más la copia eferente. Símbolo:
el cuadrante del primer brazo (signo del ángulo y de su velocidad) en el paso siguiente.

Control programado: el torque en el sentido de la velocidad de su articulación, que siempre suma energía mecánica (su
potencia es torque por velocidad), como el bombeo de MountainCar.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from gymnasium.envs.classic_control.acrobot import AcrobotEnv

from .montana import reparto

NEG, NADA, POS = 0, 1, 2
N_ACTOS = 3
K_CAMPOS = 11
VEL = np.array([4 * np.pi, 9 * np.pi])


@dataclass(frozen=True)
class ConfigAcrobot:
    limite: int = 500
    E0: float = 0.5
    E_max: float = 0.7
    basal: float = 0.0004
    por_spike: float = 1.0e-6
    por_sinapsis: float = 4.0e-8
    pago_cima: float = 0.3
    rivales: tuple = ()          # (desde qué paso de la vida, en cuántos llega; 0, nadie): el premio es del que llega primero (reparto)
    resto: float = 0.0           # la parte que le queda al que llega segundo


class ObsAcrobot(NamedTuple):
    s: tuple            # (theta1, theta2, velocidad 1, velocidad 2)
    E: float
    nuevo: bool
    r_juego: float
    fin: bool           # la punta llegó
    corte: bool
    antes: object


class MundoAcrobot:
    def __init__(self, cfg: ConfigAcrobot, semilla: int):
        self.cfg = cfg
        self.env = AcrobotEnv()
        self.env.reset(seed=int(np.random.SeedSequence([semilla, 8181]).generate_state(1)[0]))
        self.t = self.t_ep = 0
        self.E = float(cfg.E0)
        self.gasto = 0.0
        self.episodios: list[list] = []
        self._ep = [0, None, 0.0, 0, False]
        self._a = NADA
        self._obs = ObsAcrobot(self._s(), self.E, True, 0.0, False, False, None)

    def _s(self) -> tuple:
        return tuple(float(v) for v in self.env.state)

    def observar(self) -> ObsAcrobot:
        return self._obs

    def paso(self, accion: int, spikes: float = 0.0, sinapsis: float = 0.0) -> ObsAcrobot:
        c = self.cfg
        self._a = int(accion)
        _, r, term, _, _ = self.env.step(int(accion))
        self.t += 1
        self.t_ep += 1
        corte = (not term) and self.t_ep >= c.limite
        g = c.basal + c.por_spike * spikes + c.por_sinapsis * sinapsis
        self.gasto += g
        self.E = float(min(self.E - g + (c.pago_cima * reparto(c, self._ep[0], self.t_ep) if term else 0.0), c.E_max))
        self._ep[2] -= 1.0                       # -1 por paso, también el último: retorno = -largo
        self._ep[3] += 1
        s, antes = self._s(), None
        if term or corte:
            antes = ObsAcrobot(s, self.E, False, float(r), bool(term), corte, None)
            self._ep[1], self._ep[4] = self.t, bool(term)
            self.episodios.append(self._ep)
            self._ep = [self.t, None, 0.0, 0, False]
            self.env.reset()
            self.t_ep = 0
            s = self._s()
        self._obs = ObsAcrobot(s, self.E, bool(term or corte), float(r), bool(term), corte, antes)
        return self._obs

    def cuadro(self) -> list:
        o = self._obs
        s = o.antes.s if o.antes is not None else o.s
        return [self.t, *[round(v, 4) for v in s], self._a, int(o.fin), int(o.corte), round(o.E, 3),
                len(self.episodios), self.t_ep]


_CA = np.arange(K_CAMPOS) / K_CAMPOS             # ángulos: centros en el círculo
_CV = np.linspace(0.0, 1.0, K_CAMPOS)
N_SENTIDOS = 4 * K_CAMPOS + N_ACTOS


def codificar(o: ObsAcrobot, accion_previa: int) -> np.ndarray:
    x = np.zeros(N_SENTIDOS)
    u = (np.array(o.s[:2]) / (2 * np.pi)) % 1.0
    d = np.abs(u[:, None] - _CA[None])
    d = np.minimum(d, 1.0 - d)
    x[:2 * K_CAMPOS] = np.exp(-(d * K_CAMPOS) ** 2 / 2).ravel()
    w = np.clip((np.array(o.s[2:]) + VEL) / (2 * VEL), 0.0, 1.0)
    x[2 * K_CAMPOS:4 * K_CAMPOS] = np.exp(-((w[:, None] - _CV[None]) * (K_CAMPOS - 1)) ** 2 / 2).ravel()
    if accion_previa >= 0:
        x[4 * K_CAMPOS + accion_previa] = 1.0
    return x


def simbolo(o: ObsAcrobot) -> int:
    return -1 if o.nuevo else 2 * int(o.s[2] >= 0) + int(o.s[0] >= 0)


class Interfaz:
    N_SENTIDOS = N_SENTIDOS
    N_ACTOS = N_ACTOS
    OPUESTOS = ((0, 2),)          # qué actos se oponen, atrás y adelante: lo sabe el cuerpo (cerebro.con_cuerpo)
    ACTO_REPOSO = NADA
    codificar = staticmethod(codificar)
    simbolo = staticmethod(simbolo)


class AgenteBombeo:
    aprende = False
    spikes = sinapsis = 0

    def paso(self, o: ObsAcrobot) -> int:
        return POS if o.s[3] > 0 else NEG
