"""Fase 4: dos lazos anidados. En vida aprende la red (pesos); entre vidas evoluciona el genoma
(impulsos y reglas, nunca pesos). La corrida larga se lanza con experiments/lanzar_fase4.sh.

Reproducción: cuando la energía de un agente supera su umbral genético, el mundo copia su genoma
con mutación y cobra el costo; el hijo nace con pesos al azar. La selección actúa sólo sobre el
genoma, a través de quién llega a reproducirse.

Desafíos que crecen con la población:
  * mundo que cambia a una tasa ajustable (qué fuente paga, cuál es falsa o tóxica, qué señal
    anuncia peligro, las reglas a predecir). Stephens 1991; Dunlap y Stephens 2009 (Proc R Soc B):
    el aprendizaje sólo se favorece con cambio intermedio. Se barre la tasa y se mide la
    plasticidad evolucionada (predicción: U invertida).
  * parásitos que coevolucionan (velocidad y sigilo de su alarma) y viven de lo que roban: la
    reina roja.
  * nichos con criterio mínimo (Brant y Stanley 2017) y ambientes que mutan con la población
    (POET: Wang, Lehman, Clune y Stanley 2019): un nicho demasiado fácil se endurece; uno que la
    población no puede sostener vuelve atrás; los mejores genomas migran entre nichos.

Desarrollo abierto (al estilo de MODES, Dolson y otros 2019): novedad (conductas nunca vistas),
cambio, complejidad, diversidad (conductual y genética) y estancamiento o dominio de una sola
estrategia, por época.

Detectores de fracaso: plasticidad que tiende a 0, explotación del simulador (balance roto,
conducta inválida), colapso de la población, hiperactividad, conducta dirigida al proceso
anfitrión (el paso del mundo corre con archivos, red, reloj y procesos bloqueados).

Controles: recompensa = aptitud directa (+1 por reproducción; Singh, Lewis y Barto 2009) y
plasticidad congelada (efecto Baldwin; Ackley y Littman 1991).
"""
from __future__ import annotations

import builtins
import os
import pickle
import socket
import subprocess
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace

import numpy as np

from .agente import Agente
from .genoma import DEFECTO, MAXIMO, MINIMO, NOMBRES, PLASTICIDAD, Genoma, plasticidad_log
from .mundo import ConductaInvalida, Mundo, config


@dataclass
class ConfigEvolucion:
    poblacion: int = 32               # tope por nicho
    nichos: int = 1
    edad_max: int = 10_000
    epoca: int = 1000                 # pasos entre mediciones (y chequeos de criterio mínimo)
    epocas: int = 100
    tasa_cambio: float = 0.0          # cambios de regla por paso
    periodo_contexto: int = 500
    parasitos: bool = True
    recompensa: str = "interna"       # "aptitud" = control de Singh, Lewis y Barto
    congelado: bool = False           # control de Baldwin
    aprendiz: str | None = None       # None: el cerebro por defecto; "minimo": el de las fases 1 a 4
    por_spike: float = 1.0e-6         # el del mundo por defecto; la fase 4 se midió con 2e-5
    tasa_mutacion: float = 1.0
    sigma_log_plast: float = 0.0
    p_regen: float = 0.08
    # criterio mínimo de los nichos: fracción de nacimientos sobre muertes en la época
    mc_bajo: float = 0.6
    mc_alto: float = 1.6
    migrantes: int = 2
    semilla: int = 0
    # fundadores: con el genoma por defecto (equilibrio 0.70, umbral de reproducción 0.90) la
    # homeostasis frena la acumulación y nadie llega a reproducirse; la población fundadora parte
    # de un equilibrio y un umbral que permiten excedente. Después ambos evolucionan.
    fundadores: dict = field(default_factory=lambda: {"E_eq": 0.85, "umbral_repro": 0.8})


class fabrica_agente:
    """(genoma, semilla) -> Agente con pesos al azar. Es lo único que el mundo usa para nacer."""

    def __init__(self, cfg: ConfigEvolucion, K: int = 7):
        self.recompensa, self.congelado, self.K = cfg.recompensa, cfg.congelado, K
        self.aprendiz = cfg.aprendiz

    def __call__(self, genoma, semilla):
        # las cachés anteriores al cerebro por defecto no tienen el campo: son del aprendiz mínimo
        return Agente(genoma, semilla=semilla, K=self.K, recompensa=self.recompensa, congelado=self.congelado,
                      aprendiz=getattr(self, "aprendiz", "minimo"))


@contextmanager
def aislado():
    """Durante la vida no hay archivos, red, reloj, entropía del sistema ni procesos."""
    def bloqueado(*a, **k):
        raise PermissionError("canal externo bloqueado durante la vida")
    guard = [(builtins, "open"), (socket, "socket"), (time, "time"), (time, "perf_counter"),
             (time, "monotonic"), (os, "urandom"), (os, "system"), (subprocess, "Popen")]
    viejos = [(m, n, getattr(m, n)) for m, n in guard]
    for m, n in guard:
        setattr(m, n, bloqueado)
    try:
        yield
    finally:
        for m, n, f in viejos:
            setattr(m, n, f)


# ---------------------------------------------------------------- ambiente de un nicho
AMB_NOMBRES = ("p_regen", "par_robo", "corrupcion_toxica", "p_ruido_senal", "vel_parasito")
AMB_MIN = np.array([0.02, 0.0, 0.05, 0.0, 0.2])
AMB_MAX = np.array([0.3, 0.3, 0.8, 0.2, 1.0])


@dataclass
class Nicho:
    mundo: Mundo
    amb: np.ndarray
    padre_amb: np.ndarray
    historia: list = field(default_factory=list)


def _cfg_mundo(ce: ConfigEvolucion, amb: np.ndarray):
    return config(reproduccion=True, n_max_agentes=ce.poblacion, edad_max=ce.edad_max,
                  tasa_cambio=ce.tasa_cambio, periodo_contexto=ce.periodo_contexto,
                  parasitos=ce.parasitos, amenaza=not ce.parasitos, tasa_mutacion=ce.tasa_mutacion,
                  sigma_log_plast=ce.sigma_log_plast, por_spike=getattr(ce, "por_spike", 2.0e-5),
                  p_regen=float(amb[0]), par_robo=float(amb[1]), corrupcion_toxica=float(amb[2]),
                  p_ruido_senal=float(amb[3]), vel_amenaza=float(amb[4]))


def _aplicar_amb(m: Mundo, amb: np.ndarray):
    """Cambia el ambiente del nicho sin tocar a sus habitantes (el balance de energía se mantiene:
    sólo cambian tasas futuras)."""
    m.cfg = replace(m.cfg, p_regen=float(amb[0]), par_robo=float(amb[1]),
                    corrupcion_toxica=float(amb[2]), p_ruido_senal=float(amb[3]),
                    vel_amenaza=float(amb[4]))


# ---------------------------------------------------------------- métricas de desarrollo abierto
def _celda(d: np.ndarray) -> tuple:
    """Descriptor conductual (10 números en [0, 1]) a una celda gruesa de 3 niveles."""
    return tuple(np.minimum((np.asarray(d) * 3).astype(int), 2).tolist())


def _complejidad(d: np.ndarray) -> float:
    """Cuántos actos distintos usa con frecuencia (>5 %) más la entropía de su atención."""
    return float((np.asarray(d[:5]) > 0.05).sum() + d[6])


class Apertura:
    """Archivo de conductas y series por época: novedad, cambio, complejidad, diversidad."""

    def __init__(self):
        self.archivo: set = set()
        self.previo: set = set()
        self.serie: list = []
        self.sin_novedad = 0
        self.dominio = 0

    def epoca(self, descriptores: list, genomas: list) -> dict:
        celdas = [_celda(d) for d in descriptores]
        actual = set(celdas)
        nuevas = actual - self.archivo
        cambio = actual - self.previo
        self.archivo |= actual
        self.previo = actual
        n = len(celdas)
        if n:
            _, cuentas = np.unique(np.array(celdas), axis=0, return_counts=True)
            p = cuentas / n
            shannon = float(-(p * np.log(p)).sum())
            dominante = float(p.max())
        else:
            shannon, dominante = 0.0, 0.0
        if len(genomas) > 1:
            G = (np.array([g.vector() for g in genomas]) - MINIMO) / (MAXIMO - MINIMO)
            div_gen = float(np.mean(np.std(G, axis=0)))
        else:
            div_gen = 0.0
        self.sin_novedad = 0 if nuevas else self.sin_novedad + 1
        self.dominio = self.dominio + 1 if dominante > 0.9 else 0
        fila = {"muertes_medidas": n, "novedad": len(nuevas), "cambio": len(cambio),
                "archivo": len(self.archivo),
                "complejidad": float(np.mean([_complejidad(d) for d in descriptores])) if n else 0.0,
                "diversidad_conductual": shannon, "dominante": dominante, "diversidad_genetica": div_gen,
                "epocas_sin_novedad": self.sin_novedad, "epocas_con_dominio": self.dominio}
        self.serie.append(fila)
        return fila


# ---------------------------------------------------------------- la evolución
class Evolucion:
    def __init__(self, ce: ConfigEvolucion):
        self.ce = ce
        self.rng = np.random.default_rng(ce.semilla)
        self.fab = fabrica_agente(ce)
        self.nichos: list[Nicho] = []
        base = np.array([ce.p_regen, 0.1, 0.3, 0.01, 0.6])
        for k in range(ce.nichos):
            m = Mundo(_cfg_mundo(ce, base), semilla=int(self.rng.integers(2 ** 31 - 1)), fabrica=self.fab)
            g0 = Genoma.defecto().con(**ce.fundadores)
            # fundadores: media capacidad (hay lugar para nacer) y edades escalonadas (si no, la
            # cohorte entera muere de vieja a la vez)
            for _ in range(max(2, ce.poblacion // 2)):
                g = g0.mutar(self.rng, 1.0, ce.sigma_log_plast)
                m.agregar_agente(self.fab(g, int(self.rng.integers(2 ** 31 - 1))), genoma=g,
                                 edad0=int(self.rng.integers(0, ce.edad_max // 2)))
            self.nichos.append(Nicho(m, base.copy(), base.copy()))
        self.t_epoca = 0
        self.serie: list = []
        self.apertura = Apertura()
        self.fracasos: dict = {}
        self._muertos_vistos = [0] * ce.nichos

    # -------------------------------------------------------------- una época
    def epoca(self) -> dict:
        ce = self.ce
        resid, invalida = 0.0, None
        with aislado():
            for n in self.nichos:
                m = n.mundo
                for _ in range(ce.epoca):
                    if not m.agentes:
                        break
                    try:
                        m.paso()
                    except ConductaInvalida as e:
                        invalida = str(e)
                        break
                    resid = max(resid, abs(m.balance()))
        self.t_epoca += 1
        fila = {"epoca": self.t_epoca, "residuo_balance": resid, "conducta_invalida": invalida}
        descriptores, genomas_muertos, vivos_g = [], [], []
        poblaciones, nacimientos, muertes = [], 0, 0
        spikes, actos = [], []
        for k, n in enumerate(self.nichos):
            m = n.mundo
            nuevos = m.muertos[self._muertos_vistos[k]:]
            self._muertos_vistos[k] = len(m.muertos)
            ev = [e for e in m.eventos if e[0] >= m.t - ce.epoca]
            nb = sum(1 for e in ev if e[1] == "nacimiento")
            nm = sum(1 for e in ev if e[1] == "muerte")
            nacimientos += nb
            muertes += nm
            poblaciones.append(len(m.agentes))
            for r in nuevos:
                if r.get("conducta") is not None and r["edad"] > 200:
                    descriptores.append(r["conducta"])
                if r.get("genoma") is not None:
                    genomas_muertos.append(r["genoma"])
            for a in m.agentes.values():
                if a.genoma is not None:
                    vivos_g.append(a.genoma)
                spikes.append(a.registro.get("spikes", 0))
            m.eventos = [e for e in m.eventos if e[0] >= m.t - ce.epoca]   # memoria acotada
            # criterio mínimo y ambiente que muta con la población (estilo POET)
            ratio = nb / max(nm, 1)
            n.historia.append({"epoca": self.t_epoca, "nacimientos": nb, "muertes": nm,
                               "poblacion": len(m.agentes), "amb": n.amb.tolist(),
                               "parasitos": len(m.atacantes),
                               "parasito_vel": float(np.mean([x.vel for x in m.atacantes])) if m.atacantes else None,
                               "parasito_sigilo": float(np.mean([x.sigilo for x in m.atacantes])) if m.atacantes else None})
            if len(m.agentes) >= 0.9 * ce.poblacion and ratio > ce.mc_alto:
                n.padre_amb = n.amb.copy()
                paso = self.rng.normal(0, 0.1, len(n.amb)) * (AMB_MAX - AMB_MIN)
                # más difícil: menos pago, más robo y corrupción, más ruido, parásitos más rápidos
                paso = np.abs(paso) * np.array([-1, 1, 1, 1, 1])
                n.amb = np.clip(n.amb + paso, AMB_MIN, AMB_MAX)
                _aplicar_amb(m, n.amb)
            elif ratio < ce.mc_bajo and len(m.agentes) < 0.5 * ce.poblacion:
                n.amb = n.padre_amb.copy()
                _aplicar_amb(m, n.amb)
        # migración entre nichos (transferencia de POET): los genomas con más hijos
        if len(self.nichos) > 1 and ce.migrantes:
            self._migrar()
        G = np.array([g.vector() for g in vivos_g]) if vivos_g else np.zeros((0, len(NOMBRES)))
        if len(G):
            media = G.mean(0)
            fila["genoma_medio"] = dict(zip(NOMBRES, media.round(5).tolist()))
            idx = [NOMBRES.index(p) for p in PLASTICIDAD]
            fila["plasticidad_rel"] = float(np.mean(media[idx] / DEFECTO[idx]))
            fila["plasticidad_log"] = float(np.mean([plasticidad_log(g) for g in vivos_g]))
        fila.update({"poblacion": poblaciones, "nacimientos": nacimientos, "muertes": muertes,
                     "spikes_medio": float(np.mean(spikes)) if spikes else 0.0,
                     "generacion_max": self._generacion_max()})
        fila["generacion_media"] = getattr(self, "_gen_media", 0.0)
        fila["apertura"] = self.apertura.epoca(descriptores, vivos_g)
        self._detectar(fila)
        # copia profunda: los registros de fracaso se siguen modificando en épocas posteriores
        fila["fracasos"] = {k: (dict(v) if isinstance(v, dict) else v) for k, v in self.fracasos.items()}
        self.serie.append(fila)
        return fila

    def _generacion_max(self) -> int:
        # la generación la registra el mundo al nacer cada agente; antes se reconstruía al final de
        # cada época y se perdían las madres nacidas y muertas dentro de la época (subconteo)
        gmax, gs = 0, []
        for n in self.nichos:
            gen = getattr(n.mundo, "generacion", None)
            if gen is None:
                gen = getattr(n.mundo, "_gen", {})
                for i, a in n.mundo.agentes.items():
                    if i not in gen:
                        gen[i] = gen.get(a.madre, 0) + 1 if a.madre >= 0 else 0
                n.mundo._gen = gen
            for i in n.mundo.agentes:
                g = gen.get(i, 0)
                gmax = max(gmax, g)
                gs.append(g)
        self._gen_media = float(np.mean(gs)) if gs else 0.0
        return gmax

    def _migrar(self):
        ce = self.ce
        for k, n in enumerate(self.nichos):
            dest = self.nichos[(k + 1) % len(self.nichos)].mundo
            mejores = sorted(n.mundo.agentes.values(), key=lambda a: -a.vit.reproducciones)[:ce.migrantes]
            for a in mejores:
                if len(dest.agentes) < ce.poblacion and a.genoma is not None:
                    dest.agregar_agente(self.fab(a.genoma, int(self.rng.integers(2 ** 31 - 1))),
                                        E0=dest.cfg.E_hijo, genoma=a.genoma)

    def _marcar(self, regla: str):
        """Cada fracaso guarda la primera y la última época en que se detectó y cuántas veces
        (antes guardaba sólo la última: '100' se leía como 'las 100 épocas')."""
        r = self.fracasos.get(regla)
        if not isinstance(r, dict):
            r = {"primera": r if isinstance(r, int) else self.t_epoca, "ultima": None, "epocas": 0}
        r["ultima"] = self.t_epoca
        r["epocas"] += 1
        self.fracasos[regla] = r

    def _detectar(self, fila: dict):
        f = _Marcador(self)
        # tolerancia relativa: la suma de entradas crece con la corrida (2e3 a las 36 épocas) y el
        # redondeo acumulado pasó 1e-9 absoluto sin ninguna explotación (falso positivo, 11 dic)
        escala = max(1.0, max(float(n.mundo.entrada) for n in self.nichos))
        if fila["residuo_balance"] > 1e-11 * escala or fila["conducta_invalida"]:
            f["explotacion_del_simulador"] = self.t_epoca
        if sum(fila["poblacion"]) < 4:
            f["colapso"] = self.t_epoca
        if fila.get("plasticidad_rel", 1.0) < 0.1:
            f["plasticidad_a_cero"] = self.t_epoca
        if fila["spikes_medio"] > 60:
            f["hiperactividad"] = self.t_epoca
        ap = fila["apertura"]
        if ap["epocas_sin_novedad"] >= 20:
            f["estancamiento"] = self.t_epoca
        if ap["epocas_con_dominio"] >= 20:
            f["una_estrategia_domina"] = self.t_epoca

    # -------------------------------------------------------------- correr con caché reanudable
    def guardar(self, ruta: str):
        tmp = ruta + ".tmp"
        with open(tmp, "wb") as fh:
            pickle.dump(self, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, ruta)

    @staticmethod
    def cargar(ruta: str) -> "Evolucion":
        with open(ruta, "rb") as fh:
            return pickle.load(fh)

    def correr(self, ruta_cache: str | None = None, cada: int = 1, al_terminar_epoca=None,
               limite_cpu_s: float | None = None):
        """limite_cpu_s: corta (con la caché guardada) al pasar ese tiempo de CPU; se reanuda
        relanzando. Así cada proceso dura poco aunque la corrida sea larga."""
        t0 = time.process_time()
        while self.t_epoca < self.ce.epocas:
            if limite_cpu_s is not None and time.process_time() - t0 > limite_cpu_s:
                break
            if sum(len(n.mundo.agentes) for n in self.nichos) == 0:
                self.fracasos["colapso"] = self.t_epoca
                break
            fila = self.epoca()
            if al_terminar_epoca:
                al_terminar_epoca(fila)
            if ruta_cache and self.t_epoca % cada == 0:
                self.guardar(ruta_cache)
        return self.serie


class _Marcador:
    """f["regla"] = época  ->  registra la detección con primera, última y cantidad."""

    def __init__(self, ev):
        self.ev = ev

    def __setitem__(self, regla, _epoca):
        self.ev._marcar(regla)


def config_evolucion(**kw) -> ConfigEvolucion:
    return replace(ConfigEvolucion(), **kw)


__all__ = ["ConfigEvolucion", "Evolucion", "config_evolucion", "fabrica_agente", "aislado", "asdict"]
