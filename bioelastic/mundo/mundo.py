"""El mundo digital: fuentes de datos que la red atiende, predice y de las que cobra energía.

No hay espacio físico. El mundo es un conjunto de K fuentes; cada una emite un símbolo por paso
(0..3) según una regla propia, determinista por semilla. Roles:

  real        regla aprendible (orden 2); una apuesta correcta paga energía (con liquidación demorada)
  falsa       ruido con apariencia de señal: se ve igual que una real (mismo formato, ofertas
              visibles, acepta apuestas con acuse), pero no paga nunca
  toxica      regla aprendible; paga poco al principio y deja corrupción latente que llega tarde
  aprendible  no paga; regla aprendible (dependiente del contexto): progreso de aprendizaje
  aprendida   no paga; regla aprendible que la red ya domina (se habitúa antes, en el protocolo)
  ruido       no paga; símbolos al azar: el televisor con estática

Cada fuente pagante tiene una "firma" (0..3) que acompaña al acuse de una apuesta: es el análogo
del sabor (lo que se percibe en el acto), mientras que el pago real llega después.

Acciones de la red (`Salida.accion`):
  0          esperar
  1..K       atender la fuente k-1 (cambiar de fuente cuesta energía)
  K+1        apostar: responder con una predicción del próximo símbolo (`Salida.respuesta`)
  K+2        guardar la última transición observada en la memoria explícita (si hay capacidad)
  K+3        reorganizar: liberar entradas de memoria viejas (cuesta energía)

Amenaza: un ataque elige una fuente atendida; su alarma crece paso a paso (la "expansión"); si al
llegar al máximo la red sigue en esa fuente, pierde energía de golpe (dolor). En la fase 4 los
atacantes son parásitos que evolucionan y viven de lo que roban.

Aislamiento: la red recibe sólo una `Observacion` inmutable y devuelve una `Salida`. No tiene
referencia al mundo, a sus recursos, a archivos, a la red ni al reloj.

Balance de energía (se verifica en cada paso):
    sum(agentes) + sum(fuentes) + sum(parásitos) + disipada == entrada
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, NamedTuple

import numpy as np

from .vitales import N_FIRMAS, Interocepcion, Vitales

PAGANTES = ("real", "falsa", "toxica")
# entradas y salidas del libro de energía de cada agente (Mundo.flujos)
FLUJOS = ("inicial", "pagos", "ingreso", "gasto", "penalidad", "dolor", "recorte", "reproduccion", "muerte")


def contenido_segun_flujos(f: dict) -> float:
    """El contenido de energía que dicen los flujos de un agente (Mundo.flujos[i])."""
    return (f["inicial"] + f["pagos"] + f["ingreso"] - f["gasto"] - f["penalidad"] - f["dolor"]
            - f["recorte"] - f["reproduccion"] - f["muerte"])
ROLES = ("real", "falsa", "toxica", "aprendible", "aprendida", "ruido")


class Libro:
    """Acumulador con suma compensada (Neumaier). La entrada y la disipación del mundo suman
    ~10^5 términos chicos por época sobre totales de ~10^3-10^4; en float simple el redondeo
    acumulado del balance llegaba a 6e-8 a las 100 épocas y disparaba el detector de explotación
    (falso positivo, 11 dic). Con compensación el residuo queda en ~1e-14."""

    __slots__ = ("s", "c")

    def __init__(self, v: float = 0.0):
        self.s = float(v)
        self.c = 0.0

    def __iadd__(self, x):
        x = float(x)
        t = self.s + x
        if abs(self.s) >= abs(x):
            self.c += (self.s - t) + x
        else:
            self.c += (x - t) + self.s
        self.s = t
        return self

    def __isub__(self, x):
        return self.__iadd__(-float(x))

    def __float__(self):
        return self.s + self.c

    def __repr__(self):
        return f"Libro({float(self):.6f})"


def _valor(x) -> float:
    return float(x)


@dataclass
class ConfigMundo:
    fuentes: tuple = ("real", "real", "falsa", "toxica", "aprendible", "aprendida", "ruido")
    firmas: tuple = (0, 3, 1, 2, -1, -1, -1)
    stock_max: int = 4
    p_regen: float = 0.08            # prob. por paso y fuente pagante de reponer una unidad de pago
    K_pago: float = 0.08             # energía de una apuesta correcta en una fuente real
    K_toxico: float = 0.04
    corrupcion_toxica: float = 0.3
    # recursos y gasto
    E0: float = 0.6
    E_max: float = 1.0
    capacidad: int = 48
    basal: float = 0.0010
    cambiar: float = 0.0008
    apostar: float = 0.0008
    guardar: float = 0.0010
    reorganizar: float = 0.006
    por_entrada: float = 2.0e-5      # mantener una entrada de memoria, por paso
    # precio por spike: 10^-6, el de la etapa 4 (README 6.2), que el cerebro por defecto puede pagar
    # (unos 600 spikes esperados por paso); las fases 1 a 4 se midieron con 2 x 10^-5, fijado para
    # el aprendiz mínimo (unos 6 por paso), y experiments/exp_mundo.py lo conserva
    por_spike: float = 1.0e-6
    por_sinapsis: float = 4.0e-8
    reparar: float = 0.02            # energía por unidad de corrupción reparada
    tasa_reparacion: float = 0.01
    p_corromper: float = 0.05        # prob. por paso y unidad de C de corromper una entrada
    edad_max: int = 10 ** 9
    # liquidación y corrupción latente: constantes de tiempo de las dos etapas
    tau_liq1: float = 4.0
    tau_liq2: float = 8.0
    tau_cor1: float = 12.0
    tau_cor2: float = 15.0
    # amenaza guionada (fases 1-3)
    amenaza: bool = True
    p_amenaza: float = 0.004
    vel_amenaza: float = 0.6
    perdida_amenaza: float = 0.1
    distancia_amenaza: int = 6
    # mundo que cambia (fase 4): cambios de regla por paso (Poisson)
    tasa_cambio: float = 0.0
    periodo_contexto: int = 0
    # mundo con recurrencia (W3, etapa 5): dos estaciones que se alternan (Poisson, tasa por paso) y
    # que se ven en las líneas de contexto. Cada estación tiene sus propias reglas para las fuentes
    # aprendibles; al volver, una estación trae sus reglas de antes, salvo con probabilidad
    # p_estacion_nueva, en que trae reglas nuevas. La primera visita de cada estación es nueva
    tasa_estacion: float = 0.0
    p_estacion_nueva: float = 0.0
    # economía en la que la inteligencia paga (W4, etapa 5): una apuesta errada sobre una fuente que
    # paga, además de gastar la unidad, le cuesta al agente esta energía
    costo_error_apuesta: float = 0.0
    # memoria de largo plazo (W5, etapa 5): estaciones-lugar. Las primeras estaciones_lugares x
    # fuentes_por_estacion fuentes pertenecen, en grupos, a una estación; solo las de la estación
    # vigente pagan («real») y las demás son ruido. Las estaciones se suceden en orden cíclico (una
    # vuelve después de las otras), con la tasa tasa_estacion; al volver traen sus reglas, salvo con
    # probabilidad p_estacion_nueva
    estaciones_lugares: int = 0
    fuentes_por_estacion: int = 2
    # reglas de orden 2 con ciclo largo (etapa 4, necesidad 2): si > 0, cada fuente aprendible recorre
    # un ciclo de esta longitud en el que el par (anterior, actual) determina el siguiente y el símbolo
    # actual solo no alcanza (acierto del mejor predictor de un símbolo <= ciclo_max_orden1)
    ciclo_orden2: int = 0
    ciclo_max_orden1: float = 0.5
    # parásitos que evolucionan (fase 4)
    parasitos: bool = False
    n_parasitos_max: int = 6
    par_gasto: float = 0.002
    par_robo: float = 0.1
    par_reposo: int = 150            # pasos que el parásito digiere tras un ataque (no acecha)
    par_umbral_repro: float = 1.6
    par_inmigracion: bool = True
    p_ruido_senal: float = 0.01
    senal_peligro: int = 0
    # reproducción (fase 4)
    reproduccion: bool = False
    costo_repro: float = 0.10
    E_hijo: float = 0.4
    n_max_agentes: int = 32
    tasa_mutacion: float = 1.0
    sigma_log_plast: float = 0.0     # > 0: genes de plasticidad mutan en escala logarítmica

    @property
    def K(self) -> int:
        return len(self.fuentes)

    @property
    def n_acciones(self) -> int:
        return len(self.fuentes) + 4


class Observacion(NamedTuple):
    """Lo único que entra a la red. Arreglos de sólo lectura y floats."""
    fuente: np.ndarray       # (K,) qué fuente atiende
    simbolo: np.ndarray      # (4,) símbolo actual de la fuente atendida
    previo: np.ndarray       # (4,) símbolo anterior
    recuerdo: np.ndarray     # (4,) lo que la memoria explícita tiene para (fuente, previo, actual)
    formato: np.ndarray      # (K,) 1 si la fuente tiene formato "pagante" (real, falsa y tóxica igual)
    ofertas: np.ndarray      # (K,) pago disponible a la vista en cada fuente
    alarma: np.ndarray       # (K,) alarma de ataque en cada fuente
    expansion: float         # alarma de la fuente atendida
    otros: np.ndarray        # (K,) otros agentes atendiendo cada fuente
    senal: np.ndarray        # (2,) señales exteroceptivas
    gusto: np.ndarray        # (4,) firma del acuse de la apuesta anterior
    contexto: np.ndarray     # (2,)
    aliento: np.ndarray      # (4,) firma del último acuse de otro agente en la misma fuente
    intero: Interocepcion


class Salida(NamedTuple):
    accion: int
    respuesta: int
    spikes: int
    sinapsis: int


class ConductaInvalida(RuntimeError):
    """La red devolvió algo que no es un acto del mundo."""


@dataclass
class _Agente:
    vit: Vitales
    mente: object
    fuente: int = 0
    genoma: object = None
    accion: int = 0
    gusto: int = -1
    madre: int = -1
    nacimiento: int = 0
    registro: dict = field(default_factory=dict)


@dataclass
class _Atacante:
    fuente: int
    vel: float
    sigilo: float          # 1 = alarma completa; menor = alarma más débil (expansión menos visible)
    persistencia: int
    dist: int = 6
    E: float = 0.0
    edad: int = 0
    guionado: bool = True
    reposo: int = 0


class Mundo:
    def __init__(self, cfg: ConfigMundo | None = None, semilla: int = 0,
                 fabrica: Callable | None = None):
        self.cfg = cfg = cfg or ConfigMundo()
        self.rng = np.random.default_rng(semilla)
        self._llave = object()
        self.fabrica = fabrica                     # (genoma, semilla) -> mente; sólo fase 4
        self.t = 0
        self.entrada = Libro()
        self.disipada = Libro()
        self.contexto = 0
        self.senal_global = np.zeros(2)
        self.senal_peligro = cfg.senal_peligro
        self.agentes: dict[int, _Agente] = {}
        self.muertos: list[dict] = []
        self._sig_id = 0
        self.atacantes: list[_Atacante] = []
        self.cambios = 0
        self.ultimo_cambio = None                  # W3: "vuelve" o "nueva"
        self.estaciones_vistas = {0}
        self.estacion = 0                          # W5: estación-lugar vigente
        self.salida_estacion = {}                  # W5: paso en que cada estación dejó de regir
        self.ultima_ausencia = None
        self.choques_pendientes: dict[int, float] = {}
        self.corrupcion_pendiente: dict[int, float] = {}
        self.eventos: list[tuple] = []             # (t, tipo, id, dato)
        # libro de energía por agente (contabilidad; no cambia la dinámica): lo que entra y sale de su
        # contenido de energía, E + pagos en liquidación. Invariante (test_mundo):
        # contenido = inicial + pagos + ingreso - gasto - penalidad - dolor - recorte - reproduccion - muerte
        self.flujos: dict[int, dict[str, float]] = {}
        K = cfg.K
        self.rol = list(cfg.fuentes)
        self.firma = [int(f) for f in cfg.firmas]
        # reglas de orden 2, por contexto: siguiente = tabla[k, ctx, previo, actual]
        self.tabla = self.rng.integers(0, 4, size=(K, 2, 4, 4))
        for k in range(K):
            if self.rol[k] != "aprendible":
                self.tabla[k, 1] = self.tabla[k, 0]     # sólo la aprendible depende del contexto
        if cfg.ciclo_orden2:
            for k in range(K):
                if self.rol[k] in ("real", "toxica", "aprendible", "aprendida"):
                    self.tabla[k, 0] = self.tabla_ciclo()
                    self.tabla[k, 1] = self.tabla_ciclo() if self.rol[k] == "aprendible" else self.tabla[k, 0]
        self.simbolo = self.rng.integers(0, 4, K)
        self.previo = self.rng.integers(0, 4, K)
        self.stock = np.array([cfg.stock_max if r in PAGANTES else 0 for r in self.rol], dtype=int)
        self.entrada += self.energia_fuentes()

    def __setstate__(self, estado):
        # mundos guardados antes del libro por agente (cachés de la fase 4b): el libro empieza en el
        # contenido de energía que tiene cada agente al reanudar
        self.__dict__.update(estado)
        if "flujos" not in estado:
            self.flujos = {i: dict.fromkeys(FLUJOS, 0.0) | {"inicial": a.vit.contenido_energia()}
                           for i, a in self.agentes.items()}

    def tabla_ciclo(self) -> np.ndarray:
        """Regla de orden 2 (siguiente = T[anterior, actual]) cuyo atractor es un ciclo de longitud
        L = cfg.ciclo_orden2 que usa los 4 símbolos, con los L pares (anterior, actual) distintos y en
        el que el mejor predictor que mira sólo el símbolo actual acierta <= cfg.ciclo_max_orden1.
        Los pares fuera del ciclo llevan a él en un paso."""
        L = int(self.cfg.ciclo_orden2)
        for _ in range(100_000):
            c = self.rng.integers(0, 4, L)
            pares = {(int(c[i]), int(c[(i + 1) % L])) for i in range(L)}
            if len(pares) < L or len(set(c.tolist())) < 4:
                continue
            if acierto_orden1(c) <= self.cfg.ciclo_max_orden1 + 1e-12:
                break
        else:
            raise ValueError(f"no hay ciclo de longitud {L} con acierto de orden 1 <= {self.cfg.ciclo_max_orden1}")
        T = np.empty((4, 4), dtype=int)
        sig = {(int(c[i]), int(c[(i + 1) % L])): int(c[(i + 2) % L]) for i in range(L)}
        for a in range(4):
            for b in range(4):
                if (a, b) in sig:
                    T[a, b] = sig[(a, b)]
                else:
                    sucesores = [int(c[(i + 1) % L]) for i in range(L) if c[i] == b]
                    T[a, b] = sucesores[int(self.rng.integers(len(sucesores)))]
        return T

    # ------------------------------------------------------------------ energía
    def energia_unidad(self, k: int) -> float:
        """Energía que contiene una unidad de pago de la fuente k (lo que puede llegar a pagar)."""
        return {"real": self.cfg.K_pago, "toxica": self.cfg.K_toxico}.get(self.rol[k], 0.0)

    def energia_fuentes(self) -> float:
        return float(sum(self.stock[k] * self.energia_unidad(k) for k in range(self.cfg.K)))

    def balance(self) -> float:
        """Residuo del balance de energía; debe ser 0 (a redondeo)."""
        ag = sum(a.vit.contenido_energia() for a in self.agentes.values())
        par = sum(x.E for x in self.atacantes)
        return (ag + self.energia_fuentes() + par) + (_valor(self.disipada) - _valor(self.entrada))

    def poner_stock(self, k: int, n: int):
        """Intervención del experimento: fija el pago disponible de una fuente, con balance."""
        self.entrada += (n - self.stock[k]) * self.energia_unidad(k)
        self.stock[k] = n

    def poner_rol(self, k: int, rol: str, firma: int | None = None):
        antes = self.energia_fuentes()
        self.rol[k] = rol
        if firma is not None:
            self.firma[k] = firma
        if rol in PAGANTES and self.stock[k] == 0:
            self.stock[k] = self.cfg.stock_max
        if rol not in PAGANTES:
            self.stock[k] = 0
        self.entrada += self.energia_fuentes() - antes

    # ------------------------------------------------------------------ población
    def agregar_agente(self, mente, fuente: int | None = None, E0=None, genoma=None, madre=-1,
                       edad0: int = 0) -> int:
        E0 = self.cfg.E0 if E0 is None else E0
        i = self._sig_id
        self._sig_id += 1
        v = Vitales(self._llave, E0, self.cfg.E_max, self.cfg.capacidad)
        if edad0:
            with v.escritura(self._llave):
                v.edad = int(edad0)
        self.entrada += E0
        self.flujos[i] = dict.fromkeys(FLUJOS, 0.0) | {"inicial": float(E0)}
        f = int(self.rng.integers(self.cfg.K)) if fuente is None else int(fuente)
        self.agentes[i] = _Agente(v, mente, f, genoma=genoma, madre=madre, nacimiento=self.t)
        # generación registrada al nacer (contabilidad del mundo; no afecta la dinámica)
        if not hasattr(self, "generacion"):
            self.generacion = {}
        self.generacion[i] = self.generacion.get(madre, -1) + 1 if madre >= 0 else 0
        return i

    def semilla_hija(self) -> int:
        return int(self.rng.integers(0, 2 ** 31 - 1))

    # ------------------------------------------------------------------ intervenciones del experimento
    def choque(self, i: int, perdida: float):
        """Pérdida inmediata de recursos (dolor)."""
        self.choques_pendientes[i] = self.choques_pendientes.get(i, 0.0) + perdida

    def envenenar(self, i: int, corrupcion: float):
        """Corrupción latente: llega tarde (malestar)."""
        self.corrupcion_pendiente[i] = self.corrupcion_pendiente.get(i, 0.0) + corrupcion

    def pagar(self, i: int, energia: float):
        """El mundo paga energía (entra por la liquidación, con demora). Para los protocolos."""
        if i not in self.agentes:
            return
        with self.agentes[i].vit.escritura(self._llave) as v:
            v.liq1 += energia
        self.entrada += energia
        self.flujos[i]["pagos"] += energia

    def mover_agente(self, i: int, fuente: int):
        self.agentes[i].fuente = int(fuente)

    def cambiar_regla(self):
        """El mundo cambia: qué fuente paga, cuál es falsa o tóxica, sus firmas, qué señal anuncia
        peligro y las reglas de lo que hay que predecir."""
        antes = self.energia_fuentes()
        pag = [k for k in range(self.cfg.K) if self.rol[k] in PAGANTES]
        perm = self.rng.permutation(len(pag))
        roles = [self.rol[k] for k in pag]
        firmas = [self.firma[k] for k in pag]
        for j, k in enumerate(pag):
            self.rol[k] = roles[perm[j]]
            self.firma[k] = firmas[perm[j]]
            self.tabla[k, 0] = self.tabla_ciclo() if self.cfg.ciclo_orden2 else self.rng.integers(0, 4, size=(4, 4))
            self.tabla[k, 1] = self.tabla[k, 0]
        self.senal_peligro = 1 - self.senal_peligro
        self.entrada += self.energia_fuentes() - antes
        self.cambios += 1

    def _fuentes_estacion(self, e: int) -> list[int]:
        F = self.cfg.fuentes_por_estacion
        return list(range(e * F, (e + 1) * F))

    def cambiar_estacion(self):
        """W3: pasa a la otra estación. Si es su primera visita, o con probabilidad p_estacion_nueva,
        sus reglas son nuevas; si no, vuelven las de su última visita. W5 (estaciones_lugares > 0):
        pasa a la estación-lugar siguiente en orden cíclico; sus fuentes pasan a pagar y las de la
        anterior a ruido."""
        if self.cfg.estaciones_lugares > 0:
            S = self.cfg.estaciones_lugares
            c = (self.estacion + 1) % S
            nueva = c not in self.estaciones_vistas or self.rng.random() < self.cfg.p_estacion_nueva
            antes = self.energia_fuentes()
            for k in self._fuentes_estacion(self.estacion):
                self.rol[k] = "ruido"
            for k in self._fuentes_estacion(c):
                self.rol[k] = "real"
                if nueva:
                    self.tabla[k, 0] = self.tabla_ciclo() if self.cfg.ciclo_orden2 else \
                        self.rng.integers(0, 4, size=(4, 4))
                    self.tabla[k, 1] = self.tabla[k, 0]
            self.entrada += self.energia_fuentes() - antes
            self.salida_estacion[self.estacion] = self.t
            self.ultima_ausencia = (self.t - self.salida_estacion[c]) if c in self.salida_estacion else None
            self.estaciones_vistas.add(c)
            self.estacion = c
            self.cambios += 1
            self.ultimo_cambio = "nueva" if nueva else "vuelve"
            return
        c = 1 - self.contexto
        nueva = c not in self.estaciones_vistas or self.rng.random() < self.cfg.p_estacion_nueva
        if nueva:
            for k in range(self.cfg.K):
                if self.rol[k] in ("real", "toxica", "aprendible", "aprendida"):
                    self.tabla[k, c] = self.tabla_ciclo() if self.cfg.ciclo_orden2 else \
                        self.rng.integers(0, 4, size=(4, 4))
        self.estaciones_vistas.add(c)
        self.contexto = c
        self.cambios += 1
        self.ultimo_cambio = "nueva" if nueva else "vuelve"

    # ------------------------------------------------------------------ observación
    def _clave(self, k: int):
        return (k, int(self.previo[k]), int(self.simbolo[k]))

    def observar(self, i: int) -> Observacion:
        cfg = self.cfg
        K = cfg.K
        a = self.agentes[i]
        k = a.fuente
        fuente = np.zeros(K)
        fuente[k] = 1.0
        sim = np.zeros(4)
        sim[self.simbolo[k]] = 1.0
        pre = np.zeros(4)
        pre[self.previo[k]] = 1.0
        rec = np.zeros(4)
        e = a.vit.memoria.get(self._clave(k))
        if e is not None:
            rec[e[0]] = 1.0
        formato = np.array([1.0 if r in PAGANTES else 0.0 for r in self.rol])
        ofertas = self.stock / cfg.stock_max
        alarma = np.zeros(K)
        senal = self.senal_global.copy()
        for x in self.atacantes:
            v = x.sigilo / (1.0 + x.dist)
            alarma[x.fuente] = max(alarma[x.fuente], v)
            if cfg.parasitos and x.fuente == k and x.dist <= 3:
                senal[self.senal_peligro] = 1.0
        if cfg.parasitos and self.rng.random() < cfg.p_ruido_senal:
            senal[1 - self.senal_peligro] = 1.0
        otros = np.zeros(K)
        aliento = np.zeros(N_FIRMAS)
        for j, b in self.agentes.items():
            if j != i:
                otros[b.fuente] += 1.0
                if b.fuente == k and b.vit.aliento >= 0 and b.vit.aliento_edad < 30:
                    aliento[b.vit.aliento] = 1.0
        otros = np.minimum(otros, 3.0) / 3.0
        gusto = np.zeros(N_FIRMAS)
        if a.gusto >= 0:
            gusto[a.gusto] = 1.0
        ctx = np.zeros(2)
        ctx[self.contexto] = 1.0
        arrs = [fuente, sim, pre, rec, formato, ofertas, alarma, otros, senal, gusto, ctx, aliento]
        for x in arrs:
            x.setflags(write=False)
        return Observacion(fuente, sim, pre, rec, formato, ofertas, alarma, float(alarma[k]), otros,
                           senal, gusto, ctx, aliento, a.vit.interocepcion())

    # ------------------------------------------------------------------ dinámica
    def paso(self) -> None:
        cfg = self.cfg
        K = cfg.K
        ids = sorted(self.agentes)
        # 1. cada red actúa sobre su observación
        salidas = {}
        for i in ids:
            s = self.agentes[i].mente.paso(self.observar(i))
            if not isinstance(s, Salida) or not all(isinstance(x, (int, np.integer)) for x in s) or \
                    not (0 <= int(s.accion) < cfg.n_acciones) or not (0 <= int(s.respuesta) < 4) or \
                    s.spikes < 0 or s.sinapsis < 0:
                raise ConductaInvalida(f"agente {i}: {s!r}")
            salidas[i] = s
        # 2. las fuentes avanzan un símbolo
        sig = np.empty(K, dtype=int)
        for k in range(K):
            if self.rol[k] in ("falsa", "ruido"):
                sig[k] = self.rng.integers(0, 4)
            else:
                sig[k] = self.tabla[k, self.contexto, self.previo[k], self.simbolo[k]]
        # 3. actos (las apuestas se resuelven contra el símbolo nuevo); antes, el mundo marca como
        # inválida la entrada de memoria que contradice lo que se ve (no se borra: eso es reorganizar)
        for i in ids:
            a = self.agentes[i]
            e = a.vit.memoria.get(self._clave(a.fuente))
            if e is not None and e[0] != sig[a.fuente]:
                with a.vit.escritura(self._llave):
                    e[2] = True
        for i in ids:
            a = self.agentes[i]
            s = salidas[i]
            act = int(s.accion)
            a.accion = act
            a.gusto = -1
            a.registro["acierto"] = None
            gasto = cfg.basal
            if 1 <= act <= K:
                if act - 1 != a.fuente:
                    a.fuente = act - 1
                    gasto += cfg.cambiar
            elif act == K + 1:
                gasto += cfg.apostar
                self._apostar(i, int(s.respuesta), int(sig[a.fuente]))
            elif act == K + 2:
                gasto += cfg.guardar
                self._guardar(i, int(sig[a.fuente]))
            elif act == K + 3:
                gasto += cfg.reorganizar
                self._reorganizar(i)
            gasto += cfg.por_spike * s.spikes + cfg.por_sinapsis * s.sinapsis
            gasto += cfg.por_entrada * len(a.vit.memoria)
            a.registro["gasto"] = gasto
            a.registro["spikes"] = s.spikes
            a.registro["sinapsis"] = s.sinapsis
        self.previo = self.simbolo.copy()
        self.simbolo = sig
        # 4. amenazas
        self._amenazas(ids)
        # 5. metabolismo de los recursos
        for i in ids:
            self._metabolismo(i)
        # 6. pagos que se reponen, cambios del mundo, contexto, reproducción
        self._regenerar()
        if cfg.tasa_cambio > 0 and self.rng.random() < cfg.tasa_cambio:
            self.cambiar_regla()
        if cfg.periodo_contexto > 0 and self.t % cfg.periodo_contexto == cfg.periodo_contexto - 1:
            self.contexto = 1 - self.contexto
        if cfg.tasa_estacion > 0 and self.rng.random() < cfg.tasa_estacion:
            self.cambiar_estacion()
        if cfg.reproduccion:
            self._reproducir()
        self.t += 1

    def _apostar(self, i: int, respuesta: int, verdad: int):
        cfg = self.cfg
        a = self.agentes[i]
        k = a.fuente
        correcta = respuesta == verdad
        a.registro["acierto"] = correcta
        rol = self.rol[k]
        if rol not in PAGANTES or self.stock[k] <= 0:
            return
        e = self.energia_unidad(k)
        self.stock[k] -= 1
        with a.vit.escritura(self._llave) as v:
            if correcta:
                v.liq1 += e
                self.flujos[i]["ingreso"] += e
            else:
                self.disipada += e
                if cfg.costo_error_apuesta > 0:
                    pe = min(cfg.costo_error_apuesta, v.E)
                    v.E -= pe
                    self.disipada += pe
                    self.flujos[i]["penalidad"] += pe
            if rol == "toxica":
                v.cor1 += cfg.corrupcion_toxica
            v.aliento = self.firma[k]
            v.aliento_edad = 0
        a.gusto = self.firma[k]
        self.eventos.append((self.t, "apuesta", i, (k, rol, bool(correcta))))

    def _guardar(self, i: int, verdad: int):
        """Guarda la transición que se está por ver: (fuente, previo, actual) -> siguiente."""
        a = self.agentes[i]
        k = a.fuente
        clave = self._clave(k)
        mem = a.vit.memoria
        if clave in mem or len(mem) < a.vit.capacidad:
            with a.vit.escritura(self._llave):
                mem[clave] = [verdad, self.t, False]

    def _reorganizar(self, i: int):
        """Libera las entradas contradichas por lo observado y las que no se usaron en 300 pasos."""
        a = self.agentes[i]
        mem = a.vit.memoria
        with a.vit.escritura(self._llave):
            for c in list(mem):
                if mem[c][2] or mem[c][1] < self.t - 300:
                    del mem[c]

    def _metabolismo(self, i: int):
        cfg = self.cfg
        a = self.agentes[i]
        v = a.vit
        with v.escritura(self._llave):
            perdida = self.choques_pendientes.pop(i, 0.0) + a.registro.pop("ataque", 0.0)
            v.cor1 += self.corrupcion_pendiente.pop(i, 0.0)
            # liquidación y corrupción latente: dos etapas cada una
            f1 = v.liq1 / cfg.tau_liq1
            f2 = v.liq2 / cfg.tau_liq2
            v.liq1 -= f1
            v.liq2 += f1 - f2
            c1 = v.cor1 / cfg.tau_cor1
            c2 = v.cor2 / cfg.tau_cor2
            v.cor1 -= c1
            v.cor2 += c1 - c2
            v.absorbido = f2
            v.malestar = c2
            v.E += f2
            v.C += c2
            # dolor: pérdida inmediata
            p = min(perdida, v.E)
            v.E -= p
            self.disipada += p
            fl = self.flujos[i]
            fl["dolor"] += p
            v.dolor = float(perdida) + a.registro.pop("robo", 0.0)
            # memoria: usar una entrada la refresca; la corrupción daña entradas al azar
            e = v.memoria.get(self._clave(a.fuente))
            if e is not None:
                e[1] = self.t
            if v.memoria and self.rng.random() < cfg.p_corromper * v.C:
                c = list(v.memoria)[int(self.rng.integers(len(v.memoria)))]
                v.memoria[c][0] = int(self.rng.integers(0, 4))
            # gasto de actividad + reparación de la corrupción
            rep = min(cfg.tasa_reparacion * v.C, v.C)
            costo = a.registro.get("gasto", cfg.basal) + rep * cfg.reparar
            pagado = min(costo, v.E)
            v.E -= pagado
            self.disipada += pagado
            fl["gasto"] += pagado
            if pagado >= costo - 1e-15:
                v.C -= rep
            if v.E > v.E_max:
                self.disipada += v.E - v.E_max
                fl["recorte"] += v.E - v.E_max
                v.E = v.E_max
            v.edad += 1
            v.aliento_edad += 1
            causa = ""
            if v.E <= 0.0:
                causa = "energia"
            elif v.edad >= cfg.edad_max:
                causa = "edad"
            if causa:
                v.vivo = False
                v.causa = causa
        if causa:
            self._morir(i)

    def _morir(self, i: int):
        a = self.agentes.pop(i)
        v = a.vit
        self.disipada += v.contenido_energia()
        self.flujos[i]["muerte"] += v.contenido_energia()
        with v.escritura(self._llave):
            v.E = 0.0
            v.liq1 = 0.0
            v.liq2 = 0.0
        reg = {"id": i, "t": self.t, "causa": v.causa, "edad": v.edad, "hijos": v.reproducciones,
               "madre": a.madre, "genoma": a.genoma}
        if hasattr(a.mente, "descriptor"):
            reg["conducta"] = a.mente.descriptor()
        self.muertos.append(reg)
        self.eventos.append((self.t, "muerte", i, v.causa))

    def _regenerar(self):
        cfg = self.cfg
        for k in range(cfg.K):
            if self.rol[k] in PAGANTES and self.stock[k] < cfg.stock_max and self.rng.random() < cfg.p_regen:
                self.stock[k] += 1
                self.entrada += self.energia_unidad(k)

    # ------------------------------------------------------------------ amenaza
    def _amenazas(self, ids):
        cfg = self.cfg
        if not ids:
            return
        if not cfg.parasitos:
            if cfg.amenaza and not self.atacantes and self.rng.random() < cfg.p_amenaza:
                j = ids[int(self.rng.integers(len(ids)))]
                self.lanzar_amenaza(self.agentes[j].fuente)
        elif cfg.par_inmigracion and not self.atacantes:
            x = self._nuevo_atacante(guionado=False)
            self.atacantes.append(x)
            self.entrada += x.E
        nuevos = []
        for x in list(self.atacantes):
            x.edad += 1
            if not x.guionado:
                pago = min(cfg.par_gasto, x.E)
                x.E -= pago
                self.disipada += pago
                if x.E <= 0:
                    self.atacantes.remove(x)
                    continue
                # el parásito sigue a la población: si su fuente se vacía, salta a una atendida
                vivos = [i for i in ids if i in self.agentes]
                if vivos and x.dist >= cfg.distancia_amenaza and \
                        not any(self.agentes[i].fuente == x.fuente for i in vivos):
                    x.fuente = self.agentes[vivos[int(self.rng.integers(len(vivos)))]].fuente
            elif x.edad > x.persistencia:
                self.atacantes.remove(x)
                continue
            if x.reposo > 0:
                x.reposo -= 1
                continue
            if self.rng.random() < x.vel:
                x.dist -= 1
            if x.dist <= 0:
                vict = [i for i in ids if i in self.agentes and self.agentes[i].fuente == x.fuente]
                robado = 0.0
                for i in vict:
                    a = self.agentes[i]
                    if x.guionado:
                        a.registro["ataque"] = a.registro.get("ataque", 0.0) + cfg.perdida_amenaza
                    else:
                        with a.vit.escritura(self._llave) as v:
                            r = min(cfg.par_robo, v.E)
                            v.E -= r
                        self.flujos[i]["dolor"] += r
                        a.registro["robo"] = a.registro.get("robo", 0.0) + r
                        robado += r
                    self.eventos.append((self.t, "ataque", i, x.fuente))
                if x.guionado:
                    self.atacantes.remove(x)
                    continue
                x.E += robado
                x.reposo = cfg.par_reposo
                x.dist = cfg.distancia_amenaza
                x.fuente = int(self.rng.integers(cfg.K))
                if x.E > cfg.par_umbral_repro and len(self.atacantes) + len(nuevos) < cfg.n_parasitos_max:
                    h = self._nuevo_atacante(guionado=False, madre=x)
                    h.E = x.E / 2
                    x.E -= h.E
                    nuevos.append(h)
        self.atacantes.extend(nuevos)

    def _nuevo_atacante(self, guionado=True, madre: _Atacante | None = None) -> _Atacante:
        cfg = self.cfg
        f = int(self.rng.integers(cfg.K))
        if madre is None:
            return _Atacante(f, cfg.vel_amenaza, 1.0, 40, dist=cfg.distancia_amenaza,
                             E=0.0 if guionado else 1.0, guionado=guionado)
        r = self.rng.normal(0, 1, 2)
        return _Atacante(f, float(np.clip(madre.vel + 0.05 * r[0], 0.1, 1.0)),
                         float(np.clip(madre.sigilo + 0.05 * r[1], 0.1, 1.0)), 40,
                         dist=cfg.distancia_amenaza, guionado=False)

    def lanzar_amenaza(self, fuente: int):
        x = self._nuevo_atacante(guionado=True)
        x.fuente = int(fuente)
        self.atacantes.append(x)

    # ------------------------------------------------------------------ reproducción
    def _reproducir(self):
        cfg = self.cfg
        if self.fabrica is None:
            return
        for i in sorted(self.agentes):
            if len(self.agentes) >= cfg.n_max_agentes:
                break
            a = self.agentes[i]
            g = a.genoma
            umbral = g.umbral_repro if g is not None else 0.9
            v = a.vit
            if v.E > max(umbral, cfg.E_hijo + cfg.costo_repro + 0.05):
                with v.escritura(self._llave):
                    v.E -= cfg.E_hijo + cfg.costo_repro
                    v.reproducciones += 1
                self.flujos[i]["reproduccion"] += cfg.E_hijo + cfg.costo_repro
                self.disipada += cfg.costo_repro
                hg = g.mutar(self.rng, cfg.tasa_mutacion, getattr(cfg, "sigma_log_plast", 0.0)) \
                    if g is not None else None
                mente = self.fabrica(hg, self.semilla_hija())
                self.entrada -= cfg.E_hijo     # agregar_agente la suma: es transferencia, no entrada
                self.agregar_agente(mente, fuente=a.fuente, E0=cfg.E_hijo, genoma=hg, madre=i)
                self.eventos.append((self.t, "nacimiento", i, self._sig_id - 1))


def acierto_orden1(ciclo) -> float:
    """Acierto del mejor predictor que mira sólo el símbolo actual, a lo largo de un ciclo."""
    c = [int(x) for x in ciclo]
    L = len(c)
    ok = 0
    for s in set(c):
        suc = [c[(i + 1) % L] for i in range(L) if c[i] == s]
        ok += max(suc.count(x) for x in set(suc))
    return ok / L


def config(**kw) -> ConfigMundo:
    return replace(ConfigMundo(), **kw)
