"""CartPole de Gymnasium (CartPole-v1) como chequeo rápido de la batería de juegos (README 6.20).

La dinámica es `gymnasium.envs.classic_control.CartPoleEnv` sin cambios (Barto, Sutton y Anderson
1983): un carro con un péndulo invertido; dos acciones (empujar a la izquierda o a la derecha); el
episodio termina cuando el péndulo pasa los 12 grados o el carro sale de la pista (|x| > 2.4) y, como
en CartPole-v1, se corta a los 500 pasos. La recompensa del juego es +1 por paso en pie. Pone a prueba
el equilibrio inestable con microcorrecciones continuas.

Necesidad (README 2.5): cada paso cuesta energía (el basal y, para la red, los spikes y las sinapsis,
con los precios de Pong y W4); cada paso con el péndulo en pie da energía (pago_paso) y la caída cuesta.
Sin muerte: la energía puede quedar en deuda. Los episodios se suceden en una misma vida.

Interfaz delgada (vectores, no píxeles): `codificar` pasa cada variable del estado (posición y
velocidad del carro, ángulo y velocidad angular del péndulo) a un código de población de 11 campos
receptivos gaussianos (Pouget, Dayan y Zemel 2000), más la copia eferente del último acto. El símbolo
que el cerebro anticipa es el cuadrante del péndulo en el paso siguiente: signo del ángulo y signo de
la velocidad angular.

Control sin aprendizaje: `AgentePD`, un control proporcional y derivativo sobre el ángulo con un
término de posición (la referencia de la teoría de control para este problema).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from gymnasium.envs.classic_control.cartpole import CartPoleEnv

IZQ, DER = 0, 1
N_ACTOS = 2
K_CAMPOS = 11
RANGOS = np.array([[-2.4, 2.4], [-3.0, 3.0], [-0.2095, 0.2095], [-3.5, 3.5]])


@dataclass(frozen=True)
class ConfigCarro:
    limite: int = 500            # pasos por episodio (el TimeLimit de CartPole-v1)
    E0: float = 0.5
    E_max: float = 0.7
    basal: float = 0.0004
    por_spike: float = 1.0e-6
    por_sinapsis: float = 4.0e-8
    pago_paso: float = 0.002
    costo_caida: float = 0.1


class ObsCarro(NamedTuple):
    s: tuple            # (x, x_punto, theta, theta_punto)
    E: float
    nuevo: bool
    r_juego: float      # recompensa del juego (Gymnasium: +1 por paso)
    fin: bool           # se cayó en el último paso
    corte: bool         # se cortó a los 500 pasos
    antes: object


class MundoCarro:
    def __init__(self, cfg: ConfigCarro, semilla: int):
        self.cfg = cfg
        self.env = CartPoleEnv()
        s = int(np.random.SeedSequence([semilla, 7272]).generate_state(1)[0])
        st, _ = self.env.reset(seed=s)
        self.t = 0
        self.t_ep = 0
        self.E = float(cfg.E0)
        self.gasto = 0.0
        self.episodios: list[list] = []
        self._ep = [0, None, 0.0, 0, False]
        self._a = 0
        self._obs = ObsCarro(tuple(float(v) for v in st), self.E, True, 0.0, False, False, None)

    def observar(self) -> ObsCarro:
        return self._obs

    def paso(self, accion: int, spikes: float = 0.0, sinapsis: float = 0.0) -> ObsCarro:
        c = self.cfg
        self._a = int(accion)
        st, r, term, _, _ = self.env.step(int(accion))
        self.t += 1
        self.t_ep += 1
        corte = (not term) and self.t_ep >= c.limite
        g = c.basal + c.por_spike * spikes + c.por_sinapsis * sinapsis
        self.gasto += g
        self.E -= g
        self.E += c.pago_paso if not term else -c.costo_caida
        self.E = float(min(self.E, c.E_max))
        self._ep[2] += r
        self._ep[3] += 1
        s = tuple(float(v) for v in st)
        antes = None
        if term or corte:
            antes = ObsCarro(s, self.E, False, float(r), bool(term), corte, None)
            self._ep[1] = self.t
            self._ep[4] = bool(term)
            self.episodios.append(self._ep)
            self._ep = [self.t, None, 0.0, 0, False]
            st, _ = self.env.reset()
            self.t_ep = 0
            s = tuple(float(v) for v in st)
        self._obs = ObsCarro(s, self.E, bool(term or corte), float(r), bool(term), corte, antes)
        return self._obs

    def cuadro(self) -> list:
        """Lo que el video necesita: t, estado (antes del reinicio si terminó), acto, caída, corte,
        energía, número de episodio y paso del episodio."""
        o = self._obs
        s = o.antes.s if o.antes is not None else o.s
        return [self.t, round(s[0], 4), round(s[1], 4), round(s[2], 5), round(s[3], 4), self._a, int(o.fin),
                int(o.corte), round(o.E, 3), len(self.episodios), self.t_ep]


# ---------------------------------------------------------------------- interfaz delgada
_C = np.linspace(0.0, 1.0, K_CAMPOS)
_SIG2 = 2 * (1.0 / (K_CAMPOS - 1)) ** 2
N_SENTIDOS = 4 * K_CAMPOS + N_ACTOS         # 46


def poblacion(s) -> np.ndarray:
    u = np.clip((np.asarray(s, float) - RANGOS[:, 0]) / (RANGOS[:, 1] - RANGOS[:, 0]), 0.0, 1.0)
    return np.exp(-(u[:, None] - _C[None]) ** 2 / _SIG2).ravel()


def simbolo(o: ObsCarro) -> int:
    if o.nuevo:
        return -1
    return 2 * int(o.s[3] >= 0) + int(o.s[2] >= 0)


def codificar(o: ObsCarro, accion_previa: int) -> np.ndarray:
    x = np.zeros(N_SENTIDOS)
    x[:4 * K_CAMPOS] = poblacion(o.s)
    if accion_previa >= 0:
        x[4 * K_CAMPOS + accion_previa] = 1.0
    return x


class Interfaz:
    N_SENTIDOS = N_SENTIDOS
    N_ACTOS = N_ACTOS
    OPUESTOS = ((IZQ, DER),)          # qué actos se oponen, atrás y adelante: lo sabe el cuerpo (cerebro.con_cuerpo)
    codificar = staticmethod(codificar)
    simbolo = staticmethod(simbolo)


class AgentePD:
    aprende = False

    def __init__(self, cfg: ConfigCarro | None = None, semilla: int = 0):
        self.spikes = self.sinapsis = 0

    def paso(self, o: ObsCarro) -> int:
        x, xd, th, thd = o.s
        return DER if (th + 0.5 * thd + 0.02 * x + 0.1 * xd) > 0 else IZQ
