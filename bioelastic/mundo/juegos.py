"""Batería de juegos: lo común a los mundos de juego (README 6.20).

Cada juego es un mundo con la economía de energía de Pong y W4 (la energía la escribe solo el mundo: el
paso, los spikes y las sinapsis cambiadas cuestan; el premio del juego da energía) y una interfaz
delgada que codifica la observación en la corriente sensorial del cerebro y define el símbolo que el
cerebro anticipa. Los episodios del juego se suceden dentro de una misma vida: el cerebro no se
reinicia y no recibe la señal de fin de episodio, solo la energía que el mundo le cobra o le paga.

`AgenteCerebro` es la misma interfaz que `pong.AgentePong`, sin piezas nuevas en el cerebro: el
`CerebroTasas` vigente (o una versión pasada de `pong.VERSIONES`), la recompensa como reducción del
impulso de energía (Keramati y Gutkin 2014) y la temperatura y la ganancia de la misma `Emocion`.

Contrato de una interfaz de juego (módulo o clase):
  N_SENTIDOS, N_ACTOS
  codificar(o, accion_previa) -> vector sensorial en [0, 1] de largo N_SENTIDOS
  simbolo(o) -> el símbolo (0..3) que llega con la observación o, -1 si no hay (el cerebro anticipa
                el símbolo del paso siguiente con su percepción de este paso)
Contrato de un mundo: observar(), paso(accion, spikes, sinapsis) -> obs con campos E, r_juego, fin,
corte, nuevo y antes (la observación previa al reinicio cuando el episodio terminó), cuadro() y
`episodios` ([t_inicio, t_fin, retorno, largo, terminado]).
"""
from __future__ import annotations

import numpy as np

from .cerebro import CerebroTasas, con_cuerpo
from .genoma import Genoma
from .pong import config_version
from .repaso_despierto import MemoriaReciente
from .senales import Emocion, Homeostasis, Logro


class AgenteCerebro:
    """Interfaz delgada entre un mundo de juego y el cerebro. No agrega piezas al cerebro."""

    aprende = True

    def __init__(self, interfaz, semilla: int, version: str = "default", genoma: Genoma | None = None):
        g = (genoma or Genoma.defecto()).valores()
        self.g = g
        self.it = interfaz
        self.rng = np.random.default_rng(semilla)
        n = interfaz.N_SENTIDOS
        kw = con_cuerpo(config_version(version), getattr(interfaz, "OPUESTOS", ()))
        # dormida, el acto de reposo del juego (None: sin reposo, repite el último; README 6.26)
        kw.setdefault("accion_reposo", getattr(interfaz, "ACTO_REPOSO", None))
        tendencia = kw.pop("tendencia", 0.0)          # temperatura por la tendencia (README 6.23)
        self.g = g = g.con(**kw.pop("genes", {}))     # genes distintos de los del default (README 6.38)
        self.red = CerebroTasas(n + 2, interfaz.N_ACTOS, g, self.rng, semilla=semilla,
                                sentidos=np.arange(n), **kw)
        self.homeo = Homeostasis(g)
        self.emo = Emocion(g, tendencia=tendencia)
        self.logro = Logro(self.red.precios, **self.red.logro) if self.red.logro else None      # el resultado como premio (README 6.42)
        # repaso despierto (README 6.25): la memoria reciente la guarda el mundo, no el cerebro
        self.memoria = MemoriaReciente.para(self.red)
        self.accion = -1
        self.V_prev = None
        self.E_prev = None
        self.spikes = 0
        self.sinapsis = 0
        self._extra = np.zeros(2)

    def paso(self, o) -> int:
        g = self.g
        hambre = float(np.clip(2.0 * (g.E_eq - o.E) / g.E_eq, 0.0, 1.0))
        self._extra[0] = hambre
        self._extra[1] = 1.0
        x = np.concatenate([self.it.codificar(o, self.accion), self._extra])
        self.red.mira_gasto(x, o.E)
        E = o.E + self.red.suspenso             # lo que siente que tiene: lo gastado que va a volver todavía no duele
        if self.E_prev is None:
            self.E_prev = E
        Dp, Dn = self.homeo.D(self.E_prev, 0.0, 0.0), self.homeo.D(E, 0.0, 0.0)
        r = g.g_recompensa * min(Dp - Dn, Dp)
        if self.logro is not None:
            r = self.logro.paso(o.E, self.spikes, self.sinapsis, r)
            self.red.bien = max(self.logro.u, 0.0)
        self.E_prev = E
        self.emo.paso(r, abs(r))
        s = self.it.simbolo(o)
        # llega el símbolo que la percepción anterior debía anticipar
        self.red.resultado(max(s, 0), s >= 0, hambre, E=o.E)
        V = self.red.percibir(x, None)
        if self.V_prev is not None:
            delta = r + getattr(self.red, "gamma", g.gamma) * V - self.V_prev
            self.red.aprender(delta, self.emo.ganancia())
        self.V_prev = V
        if self.memoria is not None:
            self.memoria.tras_aprender(self.red, x, r, self.emo.ganancia())
        sesgo, T = np.zeros(self.it.N_ACTOS), self.emo.temperatura()
        a = self.red.actuar(sesgo, T)
        if self.memoria is not None:
            self.memoria.tras_actuar(x, sesgo, T, a)
        self.accion = a
        self.spikes, self.sinapsis = self.red.actividad()
        return self.red.que_hace(a)


class AgenteAzar:
    aprende = False

    def __init__(self, n_actos: int, semilla: int):
        self.n = n_actos
        self.rng = np.random.default_rng([semilla, 31])
        self.spikes = self.sinapsis = 0

    def paso(self, o) -> int:
        return int(self.rng.integers(self.n))


def vivir(agente, mundo, pasos: int, serie: int = 0, grabar: list[tuple[int, int]] | None = None) -> dict:
    """Una vida de `pasos` pasos. Con serie > 0, el gasto por ventana de `serie` pasos. Con `grabar`, una
    lista de ventanas [t0, t1), guarda el cuadro del mundo en cada paso de esas ventanas (para dibujar
    videos sin repetir la simulación; no cambia la vida)."""
    o = mundo.observar()
    spk = syn = vs = 0.0
    ventanas = []
    graba = sorted(grabar or [])
    grabacion = [{"t0": int(a), "t1": int(b), "cuadros": []} for a, b in graba]
    t_sin_energia = None
    for t in range(pasos):
        a = agente.paso(o)
        s_, y_ = float(getattr(agente, "spikes", 0)), float(getattr(agente, "sinapsis", 0))
        spk += s_
        syn += y_
        vs += s_
        o = mundo.paso(a, s_, y_)
        for gr in grabacion:
            if gr["t0"] <= t < gr["t1"]:
                gr["cuadros"].append(mundo.cuadro())
        if t_sin_energia is None and o.E <= 0.0:
            t_sin_energia = t + 1
        if serie and (t + 1) % serie == 0:
            ventanas.append([t + 1, vs / serie, float(o.E)])
            vs = 0.0
    T = max(mundo.t, 1)
    return {"pasos": mundo.t, "E_final": float(o.E), "t_sin_energia": t_sin_energia,
            "episodios": [list(e) for e in mundo.episodios], "spikes_por_paso": spk / T,
            "sinapsis_por_paso": syn / T, "gasto": mundo.gasto, "serie": ventanas, "grabacion": grabacion}


def media_movil_episodios(episodios: list, n: int = 100, campo: int = 2) -> np.ndarray:
    """Media de `campo` (2 retorno, 3 largo) de los últimos n episodios terminados, en el fin de cada
    episodio (la curva de MinAtar: media móvil de los retornos de 100 episodios)."""
    x = np.array([e[campo] for e in episodios], float)
    if not len(x):
        return x
    c = np.concatenate([[0.0], np.cumsum(x)])
    i = np.arange(1, len(x) + 1)
    lo = np.maximum(0, i - n)
    return (c[i] - c[lo]) / (i - lo)


def paso_hasta(episodios: list, umbral: float, n: int = 100, campo: int = 2, mayor: bool = True,
               minimo: int = 100) -> int | None:
    """Fin del primer episodio en que la media de los últimos n episodios (con al menos `minimo`
    episodios) cruza el umbral (>= con mayor, <= si no). None si no llega."""
    m = media_movil_episodios(episodios, n, campo)
    for k, v in enumerate(m):
        if k + 1 >= minimo and (v >= umbral if mayor else v <= umbral):
            return int(episodios[k][1])
    return None
