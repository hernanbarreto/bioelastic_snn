"""Una vida de desafíos en secuencia para una sola red (README 2.5, regla 10; Lo que sigue, punto 5).

Hasta acá cada juego se midió con una red recién nacida. Acá la misma red pasa de un desafío a otro sin reiniciarse: el mundo
cambia de desafío cuando se domina, o cuando se acaba el tope de pasos, y no avisa. La energía sigue de uno a otro.

Un ojo y un cuerpo para todos los juegos:
  * Entrada común, de N_OJO líneas sensoriales más la copia eferente del último acto (3). Cada juego dibuja en el ojo su código
    de siempre (pong.py, carro.py, montana.py, atrapar.py), sin la copia eferente. No hay etiqueta de tarea: lo que distingue
    a un juego de otro es lo que se ve. Con ojo="comun" todos dibujan desde la primera línea y comparten líneas; con
    ojo="propio" cada juego tiene las suyas, la variante que separa la interferencia en la entrada de la de las ocultas.
  * Salida común, 3 actos: bajar o izquierda, quedarse, subir o derecha. CartPole de Gymnasium tiene dos; acá el del medio es no
    empujar (fuerza 0), sin tocar la dinámica.

Un desafío es un diccionario: juego, racha (intentos seguidos sin fallar para darlo por dominado), tope (pasos para lograrlo) y quedarse (pasos
que sigue ahí después de dominarlo, viviendo de lo que sabe), o pasos (duración fija, se domine o no). En Pong, además, nivel (la escala del mundo que evoluciona de README 6.19, fija) y cruce. Un
intento es una llegada de la pelota a la paleta, una caída de atrapar o un episodio de MountainCar; en CartPole, un episodio que
llega en pie a los 200 pasos, el tope de CartPole-v0.

La calle cerrada (cruce=True, en Pong): con la pelota muy arriba de la paleta, en los sitios 6 y 7 de 8, bajar y subir quedan
cambiados. Es un cambio local: se ve dónde rige, lo demás del juego es igual y se puede resolver.

El espejo (espejo=True, en atrapar): se ve exactamente lo mismo y los actos izquierda y derecha están cambiados.
actos = (tres números), en cualquier juego: el acto i hace lo del acto actos[i]. doble=True, en atrapar: cada acto mueve dos columnas.
Esquivar (esquiva=True, en atrapar): se ve exactamente lo mismo y gana quien termina a dos columnas o más de lo que cae.

Para medir transferencia (README 6.39): desde = i dibuja el juego a partir de la línea i del ojo, la misma escena con otra apariencia.
lado=True, en atrapar: el símbolo dice el lado y la distancia en cuatro grupos, como en Pong (lejos y cerca de cada lado), y alineada no
hay nada que anticipar. simbolos = (4 números) cambia qué quiere decir cada símbolo, y mudo=True no da ninguno: sin símbolo la corteza no
aprende. sin_cuerpo=True, en atrapar, no dibuja la posición de la paleta;
con_cuerpo=True, en Pong, la agrega: 5 sitios más. Con el símbolo de siempre (izquierda, encima, derecha) el mismo número dice cosas distintas en los dos juegos.
"""
from __future__ import annotations

import dataclasses
from typing import NamedTuple

import numpy as np

from . import atrapar as AT
from . import camino as CA
from . import carro as CP
from . import montana as MC
from . import pong as PG
from .juegos import AgenteCerebro

N_ACTOS = 3
CAMPOS = {"pong": 2 * PG.N_SITIOS, "carro": 4 * CP.K_CAMPOS, "montana": MC.N_LUGAR, "atrapar": AT.N_SENTIDOS - AT.N_ACTOS}
N_OJO = {"comun": max(CAMPOS.values()), "propio": sum(CAMPOS.values())}
SITIO_CRUCE = 6


class Obs(NamedTuple):
    lineas: np.ndarray      # lo que ve el ojo, N_OJO líneas en [0, 1]
    simbolo: int            # lo que la percepción anterior debía anticipar, -1 si nada
    E: float
    intento: int            # 1 acierto, 0 fallo, -1 si en este paso no terminó un intento


class _Pong:
    def __init__(self, d: dict, semilla: int):
        b = PG.ConfigPong()
        n = int(d.get("nivel", 0))
        self.cfg = dataclasses.replace(b, v_pelota=b.v_pelota * (1 + b.dv_nivel * n),
                                       paleta=max(b.paleta_min, b.paleta - b.dL_nivel * n))
        self.cruce = bool(d.get("cruce", False))
        self.m = PG.MundoPong(self.cfg, semilla)
        self.o = self.m.observar()
        self.previo, self.s_previo = np.zeros(PG.N_SITIOS), -1

    def ver(self):
        x = PG.codificar(self.o, self.cfg, self.previo, -1, 0.0)[:2 * PG.N_SITIOS]
        s = PG.sitio(self.o, self.cfg)
        sim = PG.simbolo(s) if s >= 0 and self.s_previo >= 0 else -1
        self.previo, self.s_previo = x[:PG.N_SITIOS].copy(), s
        return x, sim

    def acto(self, a: int) -> int:
        return 2 - a if self.cruce and self.s_previo >= SITIO_CRUCE else a

    def paso(self, a, spk, syn):
        self.o = self.m.paso(self.acto(a), spk, syn)
        return 1 if self.o.golpe else 0 if self.o.error else -1

    def control(self) -> int:
        """El seguidor que ve solo el sitio (README 6.19) y sabe dónde está el cruce."""
        return self.acto(PG.AgenteSeguidorCodificado(self.cfg).paso(self.o))


class _Episodios:
    """MountainCar, CartPole y atrapar: el código de cada juego, sin su copia eferente."""

    def __init__(self, mod, mundo, cfg, semilla: int, k: int, espejo: bool = False, lado: bool = False):
        self.mod, self.k, self.espejo, self.lado = mod, k, espejo, lado
        self.m = mundo(cfg, semilla)
        self.o = self.m.observar()

    def ver(self):
        o = self.o
        if self.lado:
            r = o.col - o.paleta
            s = -1 if o.nuevo or r == 0 else 0 if r < -1 else 1 if r == -1 else 2 if r == 1 else 3
        else:
            s = self.mod.simbolo(o)
        return self.mod.codificar(o, -1)[:self.k], s

    def paso(self, a, spk, syn):
        self.o = o = self.m.paso(2 - a if self.espejo else a, spk, syn)
        if self.mod is AT:
            return -1 if not o.fin else int(o.r_juego > 0)
        return -1 if not (o.fin or o.corte) else int(o.fin if self.mod is MC else o.corte)

    def control(self) -> int:
        o = self.o
        if self.mod is AT:
            a = (AT.AgenteQueEsquiva() if self.m.esquiva else AT.AgenteSeguidor()).paso(o)
            return 2 - a if self.espejo else a
        return MC.AgenteBombeo().paso(o) if self.mod is MC else 2 * CP.AgentePD().paso(o)


class _Carro(_Episodios):
    def paso(self, a, spk, syn):
        self.m.env.force_mag = 0.0 if a == 1 else 10.0
        return super().paso(int(a == 2), spk, syn)


class _Camino:
    """El camino corto y el largo (camino.py). cerrado=True cierra el corto, y se ve. espejo=True deja el corto a la derecha.
    pago: cuánto paga llegar; reserva: con cuánta energía empieza la fase, en lugar de la que traía."""

    def __init__(self, d: dict):
        self.espejo = bool(d.get("espejo", False))
        c = CA.ConfigCamino()
        self.m = CA.MundoCamino(dataclasses.replace(c, pago_acierto=float(d.get("pago", c.pago_acierto))), bool(d.get("cerrado", False)))
        self.o = self.m.observar()

    def ver(self):
        return CA.codificar(self.o), CA.simbolo(self.o)

    def paso(self, a, spk, syn):
        self.o = o = self.m.paso(2 - a if self.espejo else a, spk, syn)
        return -1 if o.r == 0.0 else int(o.r > 0)

    def control(self) -> int:
        a = CA.control(self.o)
        return 2 - a if self.espejo else a


def _crear(d: dict, semilla: int):
    j = d["juego"]
    if j == "camino":
        return _Camino(d)
    if j == "pong":
        return _Pong(d, semilla)
    if j == "carro":
        return _Carro(CP, CP.MundoCarro, CP.ConfigCarro(limite=200), semilla, CAMPOS[j])
    if j == "montana":
        return _Episodios(MC, MC.MundoMontana, MC.ConfigMontana(), semilla, CAMPOS[j])
    q = _Episodios(AT, AT.MundoAtrapar, AT.ConfigAtrapar(), semilla, CAMPOS["atrapar"], bool(d.get("espejo", False)), bool(d.get("lado", False)))
    q.m.esquiva, q.m.salto = bool(d.get("esquiva", False)), 2 if d.get("doble") else 1
    return q


class MundoDesafios:
    def __init__(self, guion: list[dict], semilla: int, ojo: str = "comun", E0: float = 0.5):
        self.guion, self.semilla, self.ojo = list(guion), int(semilla), ojo
        self.t = 0
        self.gasto = 0.0
        self.fases: list[dict] = []
        self.fin = False
        self._entrar(E0)

    def _entrar(self, E: float) -> None:
        i = len(self.fases)
        self.d = self.guion[i]
        self.j = _crear(self.d, int(np.random.SeedSequence([self.semilla, 1234, i]).generate_state(1)[0]))
        E = float(self.d.get("reserva", E))
        self.j.m.E = float(E)
        self.j.o = self.j.o._replace(E=float(E))
        self.g0 = self.j.m.gasto
        self.racha = 0
        self.fase = {"desafio": self.d, "t0": self.t, "t1": None, "domina": False, "intentos": []}
        self.fases.append(self.fase)
        if self.d["juego"] == "camino":
            self.fase["por"], self.fase["gastado"] = self.j.m.por, self.j.m.gastado
        self._obs = self._mirar(-1)

    def _mirar(self, intento: int) -> Obs:
        x, s = self.j.ver()
        if self.d.get("con_cuerpo") and self.d["juego"] == "pong":      # la altura de la paleta, en 5 sitios, después de los del juego
            c = np.zeros(5)
            c[min(4, int(self.j.o.py / self.j.cfg.alto * 5))] = 1.0
            x = np.concatenate([x, c])
        if self.d.get("sin_cuerpo") and self.d["juego"] == "atrapar":
            x[2 * AT.COLS - 1:] = 0.0
        if self.d.get("mudo"):
            s = -1
        elif s >= 0 and self.d.get("simbolos") is not None:
            s = self.d["simbolos"][s]
        y = np.zeros(N_OJO[self.ojo])
        i = 0 if self.ojo == "comun" else sum(v for k, v in CAMPOS.items()
                                              if list(CAMPOS).index(k) < list(CAMPOS).index(self.d["juego"]))
        i = i if self.d.get("desde") is None else int(self.d["desde"])
        if i + len(x) > len(y):
            raise ValueError(f"{self.d['juego']} no entra en el ojo desde la línea {i}")
        y[i:i + len(x)] = x
        return Obs(y, int(s), float(self.j.o.E), intento)

    def observar(self) -> Obs:
        return self._obs

    def control(self) -> int:
        return self.j.control()

    def paso(self, a: int, spikes: float = 0.0, sinapsis: float = 0.0) -> Obs:
        r = self.j.paso(int(self.d["actos"][int(a)] if self.d.get("actos") else a), spikes, sinapsis)
        self.t += 1
        self.gasto += self.j.m.gasto - self.g0
        self.g0 = self.j.m.gasto
        f, d = self.fase, self.d
        if r >= 0:
            f["intentos"].append((self.t, r))
            self.racha = self.racha + 1 if r else 0
            if "racha" in d and not f["domina"] and self.racha >= d["racha"]:
                f["domina"], f["t_domina"] = True, self.t
        n = self.t - f["t0"]
        fin = n >= d["pasos"] if "pasos" in d else (self.t >= f["t_domina"] + d.get("quedarse", 0) if f["domina"]
                                                    else n >= d["tope"])
        if fin:
            f["t1"] = self.t
            if len(self.fases) == len(self.guion):
                self.fin = True
            else:
                self._entrar(self.j.o.E)        # el desafío nuevo empieza sin aviso, con la energía que quedó
                self._obs = self._obs._replace(intento=r)
                return self._obs
        self._obs = self._mirar(r)
        return self._obs


class Interfaz:
    """La interfaz delgada de `juegos.AgenteCerebro` para el ojo común."""

    OPUESTOS = ((0, 2),)          # qué actos se oponen, atrás y adelante: lo sabe el cuerpo (cerebro.con_cuerpo)
    ACTO_REPOSO = 1
    N_ACTOS = N_ACTOS

    def __init__(self, ojo: str = "comun"):
        self.n = N_OJO[ojo]
        self.N_SENTIDOS = self.n + N_ACTOS

    def codificar(self, o: Obs, accion_previa: int) -> np.ndarray:
        x = np.zeros(self.N_SENTIDOS)
        x[:self.n] = o.lineas
        if accion_previa >= 0:
            x[self.n + accion_previa] = 1.0
        return x

    @staticmethod
    def simbolo(o: Obs) -> int:
        return o.simbolo


def agente(semilla: int, version: str = "default", ojo: str = "comun") -> AgenteCerebro:
    return AgenteCerebro(Interfaz(ojo), semilla, version)
