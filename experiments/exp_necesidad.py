"""Etapa 4 en el mundo: el cerebro en tasas (bioelastic/mundo/cerebro.py) anticipa el próximo símbolo
y una compuerta decide cuándo aprende.

Un agente vive en el mundo digital (bioelastic/mundo) con uno de estos cerebros (mismo agente, mismas
señales internas, mismos reflejos, mismo costo por spike y por sinapsis):

  a   compuerta del déficit presente (N = hambre)          g1  compuerta alostática
  b   aprende siempre                                      g2  alostática más sorpresa
  c   sin plasticidad                                      f   azar con probabilidad fija
  d   reservorio que aprende siempre (en 2t, con la compuerta del déficit)
  da  reservorio con la compuerta del déficit
  e   aprendiz mínimo LIF con la tabla de pares (anterior, actual): techo descriptivo
  e1  el mismo aprendiz con una tabla de un solo símbolo (validez del mundo, pilotos)

El experimento se elige con NECESIDAD (2t o 3; por defecto 3): criterios en
results/mundo/criterios_necesidad_<n>.json y vidas en results/mundo/necesidad_<n>/. Necesidad 1 y 2
usaron el cerebro en spikes, que se borró: su código está en e0155a0 y 751393a. Mundo: W2 de
necesidad 2 (reglas de orden 2 de ciclo 12 que cambian, sin memoria explícita, con crianza).

Uso (nice y un hilo; caché reanudable por semilla):
    python experiments/exp_necesidad.py vida a 100            una vida (piloto o medición)
    python experiments/exp_necesidad.py correr a,b,c 0-9      todas las vidas que falten
    python experiments/exp_necesidad.py resumen 0-9           tabla por condición
    python experiments/exp_necesidad.py veredicto             aplica los criterios preinscritos
    python experiments/exp_necesidad.py potencia              cálculo de semillas (necesidad 2)
    python experiments/exp_necesidad.py validar W1            validez del mundo candidato (pilotos)
    NECESIDAD=lo ... calibrar_lo 0.03,0.1,0.3 | veredicto_lo  salida en log-odds (README 6.12)
    NECESIDAD=e5f ... auditar_balance | saturacion lo,pc 100-119 | resumen_saturacion
    NECESIDAD=e5f ... correr lo,lo_siempre 1698-1969 | veredicto_e5f   etapa 4 con log-odds
    NECESIDAD=sn ... correr vm,sn 2786-3057 | veredicto_sn   sueño por necesidad (README 6.23)
    NECESIDAD=se ... correr vm,se 3900-4171 | veredicto_se   sueño de episodios (README 6.26)
    NECESIDAD=e4vm ... correr vm,vm_siempre 4400-4671   etapa 4 con el default vigente (exp_etapa4_vm.py)
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from bioelastic.mundo import Agente, Mundo, config  # noqa: E402
from bioelastic.mundo.mundo import contenido_segun_flujos  # noqa: E402
from bioelastic.mundo.agente import indices_sentidos  # noqa: E402
from bioelastic.mundo.cerebro import CerebroTasas  # noqa: E402
from bioelastic.mundo.genoma import Genoma  # noqa: E402
from bioelastic.mundo.senales import Curiosidad  # noqa: E402

EXP = os.environ.get("NECESIDAD", "3")
SALIDA = pathlib.Path(os.environ.get("NECESIDAD_SALIDA", RAIZ / "results" / "mundo" / f"necesidad_{EXP}"))
CRITERIOS = RAIZ / "results" / "mundo" / f"criterios_necesidad_{EXP}.json"
PREFIJO = f"n{EXP}"

# sobre esto van las condiciones: la red sin ramas, sin exploración y con la vuelta fija
SUELTA = {"suficiencia": None, "ramas": 0, "soltar": 0.0, "marco": 0.0, "explorar": 0.0, "silencio": False, "sustento": False, "retro": None}
# condición -> (plasticidad, compuerta) del cerebro en tasas, o "lif" / "tabla1" (aprendiz mínimo)
CONDICIONES = {"a": ("completa", "deficit"), "b": ("completa", "siempre"), "c": ("congelada", "siempre"),
               "d": ("reservorio", "siempre"), "da": ("reservorio", "deficit"), "f": ("completa", "azar"),
               "g1": ("completa", "alostatica"), "g2": ("completa", "alostatica_sorpresa"),
               "d_g2": ("reservorio", "alostatica_sorpresa"),
               "g3": ("completa", "alostatica_informacion"), "d_g3": ("reservorio", "alostatica_informacion"),
               # necesidad 6: período crítico igual a la crianza, después g3 sin cambios
               "pc": ("completa", "alostatica_informacion", {"periodo_critico": "crianza"}),
               "d_pc": ("reservorio", "alostatica_informacion", {"periodo_critico": "crianza"}),
               # etapa 5, segunda prueba: el default con proyección ortogonal hebbiana (tau del mundo,
               # fijado en la calibración; "hl_<tau>" en la calibración)
               "hl": ("completa", "alostatica_informacion", {"periodo_critico": "crianza", "proyeccion": "tau_mundo"}),
               # prueba formal de la salida en log-odds (README 3.9 y 6.12): el default con la salida que
               # aprende con d = t - e y la tasa fijada en la calibración ("lo_<eta>" en la calibración),
               # y su reservorio
               "lo": ("completa", "alostatica_informacion",
                      {"periodo_critico": "crianza", "salida": "logodds", "eta": "eta_logodds"}),
               "d_lo": ("reservorio", "alostatica_informacion",
                        {"periodo_critico": "crianza", "salida": "logodds", "eta": "eta_logodds"}),
               # etapa 5, octava prueba (README 6.18; séptima en sus criterios): el default (lo) con sueño con repaso generativo,
               # con los parámetros del sueño fijados en la calibración ("su_<r>" en la calibración)
               "su": ("completa", "alostatica_informacion",
                      {"periodo_critico": "crianza", "salida": "logodds", "eta": "eta_logodds",
                       "sueno": "sueno_mundo"}),
               # etapa 5, novena prueba (README 6.23): el default vigente (vm: salida en log-odds, velocidad
               # por modo, tasa 0.3) con el sueño por necesidad (criterios_necesidad_sn.json)
               "sn": ("completa", "alostatica_informacion",
                      {"periodo_critico": "crianza", "salida": "logodds", "eta": "eta_modos", "modos": "eps_modos",
                       "sueno": "sueno_mundo"}),
               # etapa 5, décima prueba (README 6.26): el mismo cerebro con el sueño de episodios, por
               # necesidad y seguro (criterios_necesidad_se.json)
               "se": ("completa", "alostatica_informacion",
                      {"periodo_critico": "crianza", "salida": "logodds", "eta": "eta_modos", "modos": "eps_modos",
                       "sueno": "sueno_mundo"}),
               # la etapa 4 con la salida en log-odds (README, chequeo de la etapa 4 con la salida en
               # log-odds): el mismo aprendizaje sin compuerta, que aprende en cada paso
               "lo_siempre": ("completa", "siempre", {"salida": "logodds", "eta": "eta_logodds"}),
               # la etapa 4 con el default vigente (criterios_necesidad_e4vm.json): la velocidad por modo y
               # la tasa del default, sin compuerta
               "vm_siempre": ("completa", "siempre", {"salida": "logodds", "eta": "eta_modos", "modos": "eps_modos"}),
               # prueba formal de la velocidad por modo local (README 6.14): el default con la salida en
               # log-odds y el circuito lateral que frena los modos fuertes ("vm_<eta>" en la calibración)
               # capas que pagan (dendritas/profunda.py): el default con la vuelta que aprende y las ocultas que nacen en columna
               # («cap»), y lo mismo con tres ocultas de 24, las mismas sinapsis de ida que 32 y 32 («cap3»)
               # y, para saber si cada parte hace falta: solo la vuelta («capv») y tres ocultas de
               # 24 sin la forma («se3»)
               "capv": ("completa", "alostatica_informacion",
                        {"periodo_critico": "crianza", "salida": "logodds", "eta": "eta_modos", "modos": "eps_modos",
                         "sueno": "sueno_mundo", "retro": 0.0}),
               # la forma sin la ráfaga de base (auditoría, README 6.38): el error de las ocultas sin recorte, y cada unidad paga solo sus eventos
               "capr": ("completa", "alostatica_informacion",
                        {"periodo_critico": "crianza", "salida": "logodds", "eta": "eta_modos", "modos": "eps_modos",
                         "sueno": "sueno_mundo", "profundidad": {}, "sin": ("rafaga",)}),
               # la vuelta que aprende con el crítico leyendo solo la entrada, y el default con ese crítico
               "capvc": ("completa", "alostatica_informacion",
                         {"periodo_critico": "crianza", "salida": "logodds", "eta": "eta_modos", "modos": "eps_modos",
                          "sueno": "sueno_mundo", "retro": 0.0, "sin": ("rasgos_critico",)}),
               "sec": ("completa", "alostatica_informacion",
                       {"periodo_critico": "crianza", "salida": "logodds", "eta": "eta_modos", "modos": "eps_modos",
                        "sueno": "sueno_mundo", "sin": ("rasgos_critico",)}),
               "se3": ("completa", "alostatica_informacion",
                        {"periodo_critico": "crianza", "salida": "logodds", "eta": "eta_modos", "modos": "eps_modos",
                         "sueno": "sueno_mundo", "ocultas": (24, 24, 24)}),
               "cap": ("completa", "alostatica_informacion",
                       {"periodo_critico": "crianza", "salida": "logodds", "eta": "eta_modos", "modos": "eps_modos",
                        "sueno": "sueno_mundo", "profundidad": {}}),
               "cap3": ("completa", "alostatica_informacion",
                        {"periodo_critico": "crianza", "salida": "logodds", "eta": "eta_modos", "modos": "eps_modos",
                         "sueno": "sueno_mundo", "profundidad": {}, "ocultas": (24, 24, 24)}),
               "vm": ("completa", "alostatica_informacion",
                      {"periodo_critico": "crianza", "salida": "logodds", "eta": "eta_modos", "modos": "eps_modos"}),
               # prueba formal de la capa rala fija (README 6.20): el default vigente (vm) con la
               # expansión rala de rala_n unidades y rala_k activas entre la entrada y las ocultas, con la
               # tasa fijada en la calibración ("ra_k<k>_<eta>" en la calibración)
               "ra": ("completa", "alostatica_informacion",
                      {"periodo_critico": "crianza", "salida": "logodds", "eta": "eta_rala", "modos": "eps_modos",
                       "rala": "rala_n", "rala_activas": "rala_k"}),
               # curiosidad y memoria temporal (README 6.28): el default vigente (vm) con la novedad como
               # premio intrínseco por necesidad (hipótesis C, w de la calibración en MountainCar), con los
               # grupos prospectivos de la salida (hipótesis D) y con las dos
               "cu": ("completa", "alostatica_informacion",
                      {"periodo_critico": "crianza", "salida": "logodds", "eta": "eta_modos", "modos": "eps_modos",
                       "curiosidad": "w_cur"}),
               "pr": ("completa", "alostatica_informacion",
                      {"periodo_critico": "crianza", "salida": "logodds", "eta": "eta_modos", "modos": "eps_modos",
                       "prospectiva": "gammas_p"}),
               "cupr": ("completa", "alostatica_informacion",
                        {"periodo_critico": "crianza", "salida": "logodds", "eta": "eta_modos", "modos": "eps_modos",
                         "curiosidad": "w_cur", "prospectiva": "gammas_p"}),
               # regulación (README 6.23): el default vigente (vm) con la compuerta de la acción (rga), con
               # la temperatura por la tendencia de la utilidad (rgb) y con las dos (rgab), con los
               # parámetros fijados en la calibración ("rga_u<umbral>_n<n0>" y "rgb_<tau>" en los pilotos)
               "rga": ("completa", "alostatica_informacion",
                       {"periodo_critico": "crianza", "salida": "logodds", "eta": "eta_modos", "modos": "eps_modos",
                        "compuerta_accion": "compuerta_accion_mundo"}),
               "rgb": ("completa", "alostatica_informacion",
                       {"periodo_critico": "crianza", "salida": "logodds", "eta": "eta_modos", "modos": "eps_modos",
                        "tendencia": "tendencia_mundo"}),
               "rgab": ("completa", "alostatica_informacion",
                        {"periodo_critico": "crianza", "salida": "logodds", "eta": "eta_modos", "modos": "eps_modos",
                         "compuerta_accion": "compuerta_accion_mundo", "tendencia": "tendencia_mundo"}),
               # velocidad de aprendizaje (README 6.25): el default vigente (vm) con el repaso despierto
               # (H1, «rd»), con el tercer factor en las ocultas (H2, «tf») y con los dos («rdtf»), con los
               # parámetros fijados en la calibración («rd_k<kappa>_L<largo>» y «tf_<eta>» en la calibración)
               "rd": ("completa", "alostatica_informacion",
                      {"periodo_critico": "crianza", "salida": "logodds", "eta": "eta_modos", "modos": "eps_modos",
                       "repaso": "repaso_mundo"}),
               "tf": ("completa", "alostatica_informacion",
                      {"periodo_critico": "crianza", "salida": "logodds", "eta": "eta_modos", "modos": "eps_modos",
                       "tercer_factor": "tf_mundo"}),
               "rdtf": ("completa", "alostatica_informacion",
                        {"periodo_critico": "crianza", "salida": "logodds", "eta": "eta_modos", "modos": "eps_modos",
                         "repaso": "repaso_mundo", "tercer_factor": "tf_mundo"}),
               "e": "lif", "e1": "tabla1",
               # W3 (etapa 5, tercera prueba): el aprendiz mínimo con una tabla por estación, que
               # recuerda las reglas de cada estación (validación del mundo)
               "e_ctx": "tabla_ctx",
               # W5 (etapa 5, quinta prueba): el aprendiz mínimo que olvida todo en cada cambio
               "e_olv": "tabla_olvida"}
if EXP == "2t":                  # en necesidad 2t el reservorio tenía la compuerta del déficit
    CONDICIONES["d"] = ("reservorio", "deficit")
VENTANA_REAPRENDER = 200         # predicciones por ventana de la velocidad de reaprendizaje
FRACCION_REAPRENDER = 0.9        # se recupera al volver al 90 % del acierto previo al cambio
VENTANA_ACTIVIDAD = 1000         # pasos por ventana de la serie de actividad (criterio 4 de 2.5)

# Configuración fijada en la calibración piloto (semillas 100+) y escrita en el JSON de criterios
# antes de medir. La función `diseno()` la lee de ahí si existe.
DISENO = {
    "mundo": {"capacidad": 0, "fuentes": ["real", "real", "ruido"], "firmas": [0, 3, -1],
              "por_spike": 1e-6, "p_regen": 0.025, "tasa_cambio": 2e-4},
    "crianza": {"pasos": 4000, "E_cria": 0.5, "racion_max": 0.01},
    "horizonte": 30000,
    "red": {"T": 20},
    "ocultas": [32, 32],
    "por_clase": 4,
    "p_azar": None,
}


def diseno() -> dict:
    """El diseño fijado en los criterios ("diseno"; en necesidad 2, antes de fijar el mundo,
    "diseno_base")."""
    if CRITERIOS.exists():
        c = json.loads(CRITERIOS.read_text())
        return c.get("diseno") or c["diseno_base"]
    return DISENO


def _guardar(nombre: str, datos: dict):
    SALIDA.mkdir(parents=True, exist_ok=True)
    tmp = SALIDA / (nombre + ".tmp")
    tmp.write_text(json.dumps(datos, indent=1, default=float))
    os.replace(tmp, SALIDA / (nombre + ".json"))


def _hecho(nombre: str):
    f = SALIDA / (nombre + ".json")
    return json.loads(f.read_text()) if f.exists() else None


class CuriosidadOraculo(Curiosidad):
    """W4 (validación de dosis y respuesta): conoce la regla vigente de cada fuente que paga y acierta
    el próximo símbolo con probabilidad `acierto`; si no, da otro símbolo al azar. Su predicción pone
    `acierto` en el símbolo elegido (calibrada). En las fuentes de ruido predice uniforme."""

    def __init__(self, g, K: int, verdad, acierto: float, semilla: int):
        super().__init__(g, K)
        self.verdad = verdad                 # (k, previo, simbolo) -> próximo símbolo, o None
        self.acierto = float(acierto)
        self.rng = np.random.default_rng(semilla + 31337)
        self._ultima = {}

    def prediccion(self, k, previo, simbolo):
        v = self.verdad(k, previo, simbolo)
        if v is None:
            p = np.full(4, 0.25)
        else:
            c = int(v) if self.rng.random() < self.acierto else \
                int((int(v) + 1 + self.rng.integers(3)) % 4)
            p = np.full(4, (1.0 - self.acierto) / 3.0)
            p[c] = self.acierto
        self._ultima[(k, previo, simbolo)] = p
        return p

    def paso(self, k, previo, simbolo, p_cerebro=None):
        err = 0.0
        if self.prev is not None and self.prev[0] == k:
            p = self._ultima.get(self.prev, np.full(4, 0.25))
            err = 1.0 - p[simbolo]
            self.var[k] += ((err - self.rapido[k]) ** 2 - self.var[k]) / self.TAU_R
            self.rapido[k] += (err - self.rapido[k]) / self.TAU_R
            self.lento[k] += (err - self.lento[k]) / self.TAU_L
            ee = 2.0 * np.sqrt(self.var[k] / self.TAU_R)
            self.lp[k] = max(0.0, self.lento[k] - self.rapido[k] - ee)
        self.prev = (k, previo, simbolo)
        return float(self.lp[k]), err


class CuriosidadOlvida(Curiosidad):
    """W5: la tabla del modelo del mundo que se borra en cada cambio de estación (no recuerda nada
    de las estaciones anteriores). Control de validez del mundo con memoria de largo plazo."""

    def __init__(self, g, K: int, cambios):
        super().__init__(g, K)
        self.cambios = cambios
        self._n = 0

    def paso(self, k, previo, simbolo, p_cerebro=None):
        n = int(self.cambios())
        if n != self._n:
            self.T[...] = 0.25
            self._n = n
        return super().paso(k, previo, simbolo, p_cerebro)


class CuriosidadConContexto(Curiosidad):
    """W3: la tabla del modelo del mundo, una por estación (el contexto visible): recuerda las reglas
    de cada estación. Control de validez del mundo con recurrencia."""

    def __init__(self, g, K: int, contexto, n_ctx: int = 2):
        super().__init__(g, K)
        self.Tc = np.full((n_ctx, K, 4, 4, 4), 0.25)
        self.contexto = contexto
        self._c = 0                       # estación en la que se hizo la predicción pendiente

    def paso(self, k, previo, simbolo, p_cerebro=None):
        self.T = self.Tc[self._c]
        out = super().paso(k, previo, simbolo, p_cerebro)
        self._c = int(self.contexto())
        return out

    def prediccion(self, k, previo, simbolo):
        return self.Tc[int(self.contexto())][k, previo, simbolo]


class CuriosidadUnSimbolo(Curiosidad):
    """La tabla del modelo del mundo indexada sólo por el símbolo actual (control de validez)."""

    def paso(self, k, previo, simbolo, p_cerebro=None):
        return super().paso(k, 0, simbolo, p_cerebro)

    def prediccion(self, k, previo, simbolo):
        return super().prediccion(k, 0, simbolo)


def fabrica(cond: str, semilla: int, d: dict, K: int):
    cond, _, tasa_ = cond.partition("@")          # «cond@0.1»: la misma condición con otra tasa de la corteza
    if cond.startswith("or_"):          # W4: oráculo con acierto controlado
        return "minimo"
    if cond in CONDICIONES:
        spec = CONDICIONES[cond]
    elif cond.startswith("hl_"):          # calibración de la etapa 5: el default con proyección tau
        spec = ("completa", "alostatica_informacion", {"periodo_critico": "crianza", "proyeccion": float(cond[3:])})
    elif cond.startswith("vm_"):        # velocidad por modo con la tasa del nombre (calibración)
        spec = ("completa", "alostatica_informacion",
                {"periodo_critico": "crianza", "salida": "logodds", "eta": float(cond[3:]), "modos": "eps_modos"})
    elif cond.startswith("ra_k"):       # capa rala con k activas y la tasa del nombre (calibración)
        k_, eta_ = cond[4:].split("_")
        spec = ("completa", "alostatica_informacion",
                {"periodo_critico": "crianza", "salida": "logodds", "eta": float(eta_), "modos": "eps_modos",
                 "rala": "rala_n", "rala_activas": int(k_)})
    elif cond.startswith("rga_u") or cond.startswith("rgab_u"):
        # regulación, pilotos: compuerta de la acción con umbral y n0 del nombre (y, en rgab_, la
        # tendencia del nombre): rga_u<umbral>_n<n0> o rgab_u<umbral>_n<n0>_t<tau>
        partes = cond.split("_")
        extra = {"periodo_critico": "crianza", "salida": "logodds", "eta": "eta_modos", "modos": "eps_modos",
                 "compuerta_accion": {"umbral": float(partes[1][1:]), "n0": float(partes[2][1:])}}
        if partes[0] == "rgab":
            extra["tendencia"] = float(partes[3][1:])
        spec = ("completa", "alostatica_informacion", extra)
    elif cond.startswith("rgb_"):       # regulación, pilotos: temperatura por la tendencia con tau del nombre
        spec = ("completa", "alostatica_informacion",
                {"periodo_critico": "crianza", "salida": "logodds", "eta": "eta_modos", "modos": "eps_modos",
                 "tendencia": float(cond[4:])})
    elif cond.startswith("rd_k"):       # repaso despierto con kappa y largo del nombre (calibración)
        k_, L_ = cond[4:].split("_L")
        spec = ("completa", "alostatica_informacion",
                {"periodo_critico": "crianza", "salida": "logodds", "eta": "eta_modos", "modos": "eps_modos",
                 "repaso": {"kappa": float(k_), "largo": int(L_)}})
    elif cond.startswith("tf_"):        # tercer factor en las ocultas con la tasa del nombre (calibración)
        spec = ("completa", "alostatica_informacion",
                {"periodo_critico": "crianza", "salida": "logodds", "eta": "eta_modos", "modos": "eps_modos",
                 "tercer_factor": float(cond[3:])})
    elif cond.startswith("lo_"):        # salida en log-odds con la tasa del nombre (calibración, W2)
        spec = ("completa", "alostatica_informacion",
                {"periodo_critico": "crianza", "salida": "logodds", "eta": float(cond[3:])})
    elif cond.startswith("su_"):        # calibración del sueño: repasos por unidad de presión del nombre
        spec = ("completa", "alostatica_informacion",
                {"periodo_critico": "crianza", "salida": "logodds", "eta": "eta_logodds",
                 "sueno": dict(d["sueno"], repasos_por_unidad=float(cond[3:]))})
    else:
        raise KeyError(cond)
    if spec in ("lif", "tabla1", "tabla_ctx", "tabla_olvida") or cond.startswith("or_"):
        return "minimo"          # el aprendiz mínimo con la tabla del modelo del mundo
    plasticidad, compuerta, *extra = spec
    # sin período crítico salvo que la condición lo pida (necesidad 1 a 5 se midieron sin él), y con
    # la salida de H3c salvo que la condición pida la de log-odds, y sin sueño, exploración ni vuelta que aprende salvo que las pida: las condiciones viejas no cambian
    # con el default del cerebro
    kw = {"periodo_critico": 0, "salida": "h3c", "modos": 0.0, "rala": 0, "sueno": None, **SUELTA}
    marcas = {"crianza": lambda: d["crianza"]["pasos"], "tau_mundo": lambda: d["proyeccion"],
              "eta_logodds": lambda: d["eta_logodds"], "eta_modos": lambda: d["eta_modos"],
              "eps_modos": lambda: d["eps_modos"], "sueno_mundo": lambda: d["sueno"],
              "eta_rala": lambda: d["eta_rala"], "rala_n": lambda: d["rala_n"], "rala_k": lambda: d["rala_k"],
              "repaso_mundo": lambda: d["repaso"], "tf_mundo": lambda: d["tercer_factor"],
              "compuerta_accion_mundo": lambda: d["compuerta_accion"], "tendencia_mundo": lambda: d["tendencia"],
              "w_cur": lambda: d["curiosidad"], "gammas_p": lambda: tuple(d["prospectiva"])}
    kw.update({k: (marcas[v]() if isinstance(v, str) and v in marcas else v)
               for k, v in (extra[0] if extra else {}).items()})
    rt = d["red_tasas"]
    eta = kw.pop("eta", rt["eta"])
    eta = float(tasa_) if tasa_ else eta
    ocultas = tuple(kw.pop("ocultas", d["ocultas"]))
    tendencia = float(kw.pop("tendencia", 0.0) or 0.0)    # de la Emocion del agente, no del cerebro (6.23)
    genes = kw.pop("genes", None)                         # del agente: genes distintos de los del default (6.38)

    args = dict(plasticidad=plasticidad, compuerta=compuerta, ocultas=ocultas, eta=eta, amp=rt.get("amp", 0.125),
                semilla=20_000 + semilla, p_azar=d.get("p_azar") or 0.0, tau=d.get("tau") or 300.0, kappa=d.get("kappa") or 0.5,
                theta=d.get("theta") or 0.6, delta=d.get("delta") or 0.05, tau_lento=d.get("tau_lento") or 1000.0, **kw)

    def f(n_in, n_acc, g, rng):
        return CerebroTasas(n_in, n_acc, g, rng, sentidos=indices_sentidos(K), **args)
    f.args = args
    f.tendencia = tendencia
    f.genes = genes
    return f


def balance_neto(f: dict) -> float:
    """Balance neto de un tramo de vida, en energía (README, auditoría del balance): lo que el
    agente gana con sus apuestas menos lo que paga (gasto de cómputo, actos y basal), las
    penalidades de las apuestas erradas y el daño. Sin el subsidio de la crianza ni el recorte al
    techo E_max."""
    return f["ingreso"] - f["gasto"] - f["penalidad"] - f["dolor"]


def balance_total(f: dict) -> float:
    """Cambio del contenido de energía del agente por su cuenta: el neto menos el recorte al techo
    y la energía que pasó a las crías (sin el subsidio de la crianza)."""
    return balance_neto(f) - f["recorte"] - f["reproduccion"]


def _en_nucleo(fab, m, ag, d: dict, semilla: int) -> dict | None:
    """Con BIOELASTIC_NUCLEO=1, la vida en Rust (README 4.6), bit a bit: deja en el mundo y en el agente lo que las medidas leen, y
    devuelve lo que se fue anotando. None si no se pidió o si la condición tiene una pieza que el núcleo no tiene."""
    if os.environ.get("BIOELASTIC_NUCLEO") != "1" or not isinstance(ag.red, CerebroTasas):
        return None
    from types import SimpleNamespace

    from bioelastic.mundo import nucleo
    try:
        r = nucleo.vidas_w4([nucleo.pedido_w4(m.cfg, semilla, 10_000 + semilla, {**fab.args, "tendencia": fab.tendencia}, d["crianza"],
                                              d["horizonte"], VENTANA_ACTIVIDAD, genoma=ag.genoma)])[0]
    except nucleo.SinNucleo as e:
        print("   en Python:", e, flush=True)
        return None
    i = next(iter(m.agentes))
    if r["causa"]:
        m.agentes.pop(i)
        m.muertos.append({"causa": r["causa"]})
    m.flujos[i] = r["flujos"]
    ag.red.cuenta.update({k: v for k, v in r["cuenta"].items() if k in ag.red.cuenta})
    if ag.red.vm is not None:
        next(iter(ag.red.vm.circ.values())).pasos_acotados = r["pasos_acotados"]
    if r["sueno"]:
        q = r["sueno"]
        ag.red.hip = SimpleNamespace(asambleas=[None] * q["asambleas"], contextos_abiertos=q["contextos_abiertos"])
        ag.red.sn = SimpleNamespace(resumen=lambda: q)
    return r


def vida(cond: str, semilla: int, d: dict | None = None, registrar: bool = False,
         observador=None) -> dict:
    """Una vida completa. Devuelve vida, energía, aprendizaje y desempeño en las fuentes.
    `observador(t, agente, mundo)`, si se da, se llama al final de cada paso (diagnósticos; no cambia
    la vida)."""
    d = d or diseno()
    mk = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d["mundo"].items()}
    m = Mundo(config(**mk), semilla=semilla)
    cfg = m.cfg
    fab = fabrica(cond, semilla, d, cfg.K)
    genes = getattr(fab, "genes", None)
    ag = Agente(Genoma.defecto().con(**genes) if genes else None, semilla=10_000 + semilla, K=cfg.K, aprendiz=fab,
                tendencia=getattr(fab, "tendencia", 0.0))
    if CONDICIONES.get(cond) == "tabla1":
        ag.curio = CuriosidadUnSimbolo(ag.g, cfg.K)
    if CONDICIONES.get(cond) == "tabla_ctx":
        ag.curio = CuriosidadConContexto(ag.g, cfg.K, lambda: m.contexto)
    if cond.startswith("or_"):
        def verdad(k, previo, simbolo):
            if m.rol[k] in ("falsa", "ruido"):
                return None
            return m.tabla[k, m.contexto, previo, simbolo]
        ag.curio = CuriosidadOraculo(ag.g, cfg.K, verdad, float(cond[3:]), semilla)
    if CONDICIONES.get(cond) == "tabla_olvida":
        ag.curio = CuriosidadOlvida(ag.g, cfg.K, lambda: m.cambios)
    if d.get("eta_tabla_control") and CONDICIONES.get(cond) in ("lif", "tabla_ctx", "tabla_olvida"):
        # validación de W3: la tabla de control aprende con la velocidad del cerebro
        ag.curio.g = ag.g.con(eta_pred=float(d["eta_tabla_control"]))
    i = m.agregar_agente(ag)
    Nc, E_cria, r_max, H = (d["crianza"]["pasos"], d["crianza"]["E_cria"], d["crianza"]["racion_max"],
                            d["horizonte"])
    gasto = racion = ingreso = 0.0
    spikes = sinapsis = 0
    n_pred = n_pred_ok = 0           # predicciones del próximo símbolo de una fuente real
    apuestas = {"real": [0, 0], "falsa": [0, 0], "toxica": [0, 0]}
    t_real = 0
    serie_E = []
    pred_serie = []
    # actividad por ventana: spikes por paso de percibir (la red; en el aprendiz mínimo, sus spikes) y
    # fracción de ocultas saturadas o apagadas (media de la ventana > 0.95 o < 0.01)
    tasas = isinstance(ag.red, CerebroTasas)
    serie_act = []
    spk_v, n_v = 0, 0
    h_v = np.zeros_like(ag.red.h) if tasas else None
    t0 = time.process_time()
    cambios_t = []
    tipos = []
    flujos_destete = None
    t = 0
    crudo = _en_nucleo(fab, m, ag, d, semilla) if observador is None and not registrar else None
    if crudo is not None:
        t, gasto, racion, ingreso = crudo["t"], crudo["gasto"], crudo["racion"], crudo["ingreso"]
        spikes, sinapsis, apuestas = int(crudo["spikes"]), int(crudo["sinapsis"]), crudo["apuestas"]
        pred_serie = [tuple(x) for x in crudo["pred"]]
        n_pred = t_real = len(pred_serie)
        n_pred_ok = sum(ok for _, ok in pred_serie)
        serie_E = [round(e, 4) for e in crudo["serie_E"]]
        serie_act = [[x, round(y, 3), round(z, 4)] for x, y, z in crudo["serie_act"]]
        cambios_t, tipos = [x for x, _ in crudo["cambios"]], [y for _, y in crudo["cambios"]]
        flujos_destete = crudo["flujos_destete"]
    while crudo is None and t < H and i in m.agentes:
        if t < Nc:
            # crianza: el progenitor sostiene a la cría en E_cria (déficit moderado: la cría tiene
            # hambre y aprende, pero no muere); repone lo que falta, hasta r_max por paso
            v = m.agentes[i].vit
            r = min(r_max, max(0.0, E_cria - v.contenido_energia()))
            if r > 0:
                m.pagar(i, r)
                racion += r
        k = m.agentes[i].fuente
        n_ev = len(m.eventos)
        n_cambios = m.cambios
        m.paso()
        t += 1
        if m.cambios > n_cambios:
            cambios_t.append(t)
            tipos.append(m.ultimo_cambio)
        if t == Nc and i in m.agentes:
            flujos_destete = dict(m.flujos[i])     # fin de la crianza: el libro de energía al destete
        for e in m.eventos[n_ev:]:
            if e[1] == "apuesta" and e[2] == i:
                _, rol, ok = e[3]
                if rol in apuestas:
                    apuestas[rol][0] += 1
                    apuestas[rol][1] += int(ok)
                    if ok:
                        ingreso += {"real": cfg.K_pago, "toxica": cfg.K_toxico}.get(rol, 0.0)
        if i not in m.agentes:
            break
        a = m.agentes[i]
        reg = a.registro
        gasto += reg["gasto"]
        spikes += reg["spikes"]
        sinapsis += reg["sinapsis"]
        if m.rol[k] == "real":
            t_real += 1
            n_pred += 1
            ok = int(np.argmax(ag._pred) == m.simbolo[k])
            n_pred_ok += ok
            pred_serie.append((t, ok))
        if t % 100 == 0:
            serie_E.append(round(float(a.vit.E), 4))
        n_v += 1
        if tasas:
            h_v += ag.red.h
        else:
            spk_v += reg["spikes"]
        if t % VENTANA_ACTIVIDAD == 0:
            if tasas:
                # spikes de percibir de las ocultas y la salida: los de la capa rala, constantes por
                # construcción, se cobran en la energía pero no entran en la serie (README 6.20)
                spk = ag.red.cuenta["spk_percibir"] - ag.red.cuenta["spk_rala_percibir"]
                hm = h_v / n_v
                serie_act.append([t, round((spk - spk_v) / n_v, 3), round(float(np.mean((hm > 0.95) | (hm < 0.01))), 4)])
                spk_v = spk
                h_v[:] = 0.0
            else:
                serie_act.append([t, round(spk_v / n_v, 3), None])
                spk_v = 0
            n_v = 0
        if observador is not None:
            observador(t, ag, m)
    vivio = t if i not in m.agentes else H
    murio = i not in m.agentes
    causa = m.muertos[-1]["causa"] if murio else ""
    # libro de energía (README, auditoría del balance). balance_por_paso es el neto: ingreso de las
    # apuestas menos gasto, penalidades de las apuestas erradas y daño, sin subsidio ni recorte.
    # Hasta 6.12 era (ingreso - gasto) / vida, sin la penalidad de W4 ni el daño: queda como
    # balance_sin_penalidad_por_paso
    F = dict(m.flujos[i])
    F_post = None if flujos_destete is None else {k: F[k] - flujos_destete[k] for k in F}
    post = vivio - Nc
    out = {"cond": cond, "semilla": semilla, "vida": vivio, "murio": murio, "causa": causa,
           "energia_total": gasto, "racion": racion, "ingreso_apuestas": ingreso,
           "balance_def": "neto",
           "balance_por_paso": balance_neto(F) / max(vivio, 1),
           "balance_sin_penalidad_por_paso": (ingreso - gasto) / max(vivio, 1),
           "balance_total_por_paso": balance_total(F) / max(vivio, 1),
           "balance_destete_por_paso": balance_total(F_post) / post if F_post and post > 0 else None,
           "balance_neto_destete_por_paso": balance_neto(F_post) / post if F_post and post > 0 else None,
           "pasos_destete": max(post, 0) if F_post else 0,
           "flujos": F, "flujos_destete": flujos_destete,
           "contenido_final": contenido_segun_flujos(F) + F["muerte"],
           "spikes": spikes, "sinapsis": sinapsis,
           "pred_real_acierto": n_pred_ok / max(n_pred, 1), "pred_real_n": n_pred,
           "pred_real_acierto_ultimo_tercio": float(np.mean([o for (tt, o) in pred_serie if tt > 2 * vivio / 3]))
           if any(tt > 2 * vivio / 3 for (tt, _) in pred_serie) else float("nan"),
           "pred_real_acierto_tercios": [float(np.mean(v)) if v else float("nan") for v in
                                         ([o for (tt, o) in pred_serie if k * vivio / 3 < tt <= (k + 1) * vivio / 3]
                                          for k in range(3))],
           "frac_tiempo_real": t_real / max(vivio, 1),
           "apuestas": apuestas, "serie_E_cada_100": serie_E, "serie_actividad": serie_act,
           "cambios_t": cambios_t, "cambios_tipo": tipos,
           "acierto_por_tipo": acierto_por_tipo(pred_serie, cambios_t, tipos),
           "reaprendizaje": reaprendizaje(pred_serie, cambios_t, vivio, tipos=tipos),
           "cpu_s": time.process_time() - t0}
    por_spike, por_sin = cfg.por_spike, cfg.por_sinapsis
    if isinstance(ag.red, CerebroTasas):
        c = ag.red.cuenta
        out.update({k: c[k] for k in ("spk_percibir", "spk_aprender", "syn_red", "syn_lectura", "eventos",
                                      "validos")})
        out["necesidad_media"] = c["necesidad"] / max(c["pasos"], 1)
        out["compuerta_media"] = c["compuerta"] / max(c["validos"], 1)
        out["modo_aprender_media"] = c["modo_aprender"] / max(c["validos"], 1)
        out["energia_aprender"] = c["spk_aprender"] * por_spike + (c["syn_red"] + c["syn_lectura"]) * por_sin
        if getattr(ag.red, "ca", None) is not None:
            # regulación (README 6.23): la ganancia media de la compuerta de la acción y las sorpresas
            out["ganancia_accion_media"] = c["ganancia_accion"] / max(c["pasos_accion"], 1)
            out["sorpresas_accion_por_paso"] = c["sorpresas_accion"] / max(c["pasos_accion"], 1)
        if getattr(ag, "emo", None) is not None and getattr(ag.emo, "tendencia", 0.0) > 0:
            out["tendencia"] = ag.emo.tendencia
        if getattr(ag.red, "hip", None) is not None:
            # etapa 5, octava prueba: los repasos ya están en spk_aprender y syn_red (energía de aprender)
            out.update({k: c[k] for k in ("suenos", "repasos", "pasos_dormido", "spk_sueno", "syn_sueno")})
            out["energia_sueno"] = c["spk_sueno"] * por_spike + c["syn_sueno"] * por_sin
            out["fraccion_dormido"] = c["pasos_dormido"] / max(vivio, 1)
            out["repasos_por_evento"] = c["repasos"] / max(c["eventos"], 1)
            out["asambleas"] = len(ag.red.hip.asambleas)
            out["contextos_abiertos"] = ag.red.hip.contextos_abiertos
            if getattr(ag.red, "sn", None) is not None:
                # sueño por necesidad (README 6.23): sondas del olvido; sus spikes están en spk_aprender
                out.update({k: c[k] for k in ("spk_sonda", "sondas", "alarmas")})
                out["energia_sonda"] = c["spk_sonda"] * por_spike
                out["sueno_resumen"] = ag.red.sn.resumen()
        if getattr(ag.red, "ph", None) is not None:
            # etapa 5: los spikes laterales ya están en spk_aprender; las sinapsis laterales se suman
            out["energia_aprender"] += c["syn_lateral"] * por_sin
            out.update({k: c[k] for k in ("capturas", "syn_lateral", "spk_lateral")})
            out["laterales"] = ag.red.ph.lateral()
        elif getattr(ag.red, "vm", None) is not None:
            # velocidad por modo: lo mismo con el circuito lateral que estima los modos
            out["energia_aprender"] += c["syn_lateral"] * por_sin
            out.update({k: c[k] for k in ("syn_lateral", "spk_lateral")})
            out["pasos_acotados"] = sum(ci.pasos_acotados for ci in ag.red.vm.circ.values())
        if getattr(ag.red, "rd", None) is not None:
            # repaso despierto: sus spikes y sinapsis ya están en spk_aprender, syn_red y syn_lectura; acá, aparte
            out.update({k: c[k] for k in ("barridos", "repasadas", "spk_repaso", "syn_repaso")})
            out["energia_repaso_por_paso"] = (c["spk_repaso"] * por_spike + c["syn_repaso"] * por_sin) / max(vivio, 1)
        if getattr(ag.red, "capas_tf", None):
            # tercer factor: sus sinapsis ya están en syn_red; acá, aparte
            out.update({k: c[k] for k in ("eventos_tf", "syn_tf")})
            out["energia_tf_por_paso"] = c["syn_tf"] * por_sin / max(vivio, 1)
        if getattr(ag.red, "capa_rala", None) is not None:
            # capa rala: sus spikes ya están en spk_percibir y spk_aprender; acá, aparte
            out.update({k: c[k] for k in ("spk_rala_percibir", "spk_rala_aprender")})
            out["energia_rala_por_paso"] = (c["spk_rala_percibir"] + c["spk_rala_aprender"]) * por_spike / max(vivio, 1)
    else:
        # aprendiz mínimo: todos sus spikes son de percibir; aprender son sus cambios sinápticos
        # (pesos, lecturas y la tabla del modelo del mundo)
        out["energia_aprender"] = sinapsis * por_sin
    out["energia_aprender_por_paso"] = out["energia_aprender"] / max(vivio, 1)
    return out


def acierto_por_tipo(pred_serie, cambios_t, tipos) -> dict:
    """W3 y W4: acierto de anticipación en los tramos que siguen a un cambio a una estación que vuelve
    con sus reglas («vuelve») y a reglas nuevas («nueva»); «inicial», antes del primer cambio."""
    if not tipos or all(tp is None for tp in tipos):      # W2: los cambios no tienen tipo
        return {}
    ts = np.array(cambios_t, int)
    acc = {"inicial": [0, 0], "vuelve": [0, 0], "nueva": [0, 0]}
    for t, ok in pred_serie:
        j = int(np.searchsorted(ts, t, side="right")) - 1
        tp = "inicial" if j < 0 else tipos[j]
        acc[tp][0] += ok
        acc[tp][1] += 1
    return {k: (v[0] / v[1] if v[1] else None) for k, v in acc.items()} | {f"n_{k}": v[1] for k, v in acc.items()}


def reaprendizaje(pred_serie, cambios_t, fin, ventana=None, fraccion=None, tipos=None) -> list[dict]:
    """Velocidad de reaprendizaje (descriptiva). Para cada cambio de reglas del mundo en t0 (cambian
    a la vez las tablas de todas las fuentes que pagan): «previo», el acierto en las últimas
    `ventana` predicciones sobre fuentes reales antes de t0; «caida», el de las primeras `ventana`
    después; «pasos», los pasos desde t0 hasta que la media de las últimas `ventana` predicciones
    posteriores vuelve a >= `fraccion` × previo. Censurado (pasos None) si antes llega el próximo
    cambio, la muerte o el horizonte. Se omiten los cambios sin `ventana` predicciones previas."""
    ventana = ventana or VENTANA_REAPRENDER
    fraccion = fraccion or FRACCION_REAPRENDER
    ts = np.array([tt for tt, _ in pred_serie], int)
    ok = np.array([o for _, o in pred_serie], float)
    out = []
    lim = list(cambios_t[1:]) + [fin]
    tipos = list(tipos) if tipos is not None else [None] * len(cambios_t)
    for t0, t1, tipo in zip(cambios_t, lim, tipos):
        a = int(np.searchsorted(ts, t0, side="right"))      # primera predicción después del cambio
        b = int(np.searchsorted(ts, t1, side="right"))
        if a < ventana:
            continue
        previo = float(ok[a - ventana:a].mean())
        post = ok[a:b]
        fila = {"t0": int(t0), "previo": previo, "pasos": None, "predicciones": None,
                "caida": float(post[:ventana].mean()) if len(post) >= ventana else None,
                "hasta": int(t1)}
        if tipo is not None:
            fila["tipo"] = tipo
        if len(post) >= ventana:
            media = np.convolve(post, np.ones(ventana) / ventana, mode="valid")
            j = np.nonzero(media >= fraccion * previo)[0]
            if len(j):
                n = int(j[0]) + ventana                       # predicciones hasta recuperar
                fila["predicciones"] = n
                fila["pasos"] = int(ts[a + n - 1] - t0)
        out.append(fila)
    return out


def correr(conds, semillas, prefijo=PREFIJO):
    d = diseno()
    for s in semillas:
        for c in conds:
            nombre = f"{prefijo}_{c}_s{s}"
            if _hecho(nombre) is not None:
                continue
            r = vida(c, s, d)
            _guardar(nombre, r)
            print(nombre, "vida", r["vida"], "pred %.2f" % r["pred_real_acierto"],
                  "aprender/paso %.2e" % r["energia_aprender_por_paso"], "cpu %.0f s" % r["cpu_s"], flush=True)


def tabla(semillas, prefijo=PREFIJO, conds=("a", "b", "c", "d", "e", "f", "e1")):
    filas = {}
    for c in conds:
        R = [_hecho(f"{prefijo}_{c}_s{s}") for s in semillas]
        R = [r for r in R if r is not None]
        if not R:
            continue
        f = lambda k: np.array([r[k] for r in R], float)
        filas[c] = {"n": len(R), "vida_media": float(f("vida").mean()),
                    "sobreviven": int(sum(not r["murio"] for r in R)),
                    "energia_aprender_por_paso": float(f("energia_aprender_por_paso").mean()),
                    "balance_por_paso": float(f("balance_por_paso").mean()),
                    "pred_real_acierto": float(f("pred_real_acierto").mean()),
                    "pred_real_acierto_ultimo_tercio": float(np.nanmean([r.get("pred_real_acierto_ultimo_tercio", np.nan)
                                                                         for r in R])),
                    "necesidad_media": float(np.mean([r.get("necesidad_media", np.nan) for r in R]))}
    return filas


# ------------------------------------------------------------------ regla simétrica (README 5.2)
def _t975(gl: int) -> float:
    from scipy import stats
    return float(stats.t.ppf(0.975, gl))


def comparar(A: list[dict], B: list[dict], clave="vida", H=None, factor: float = 1.0) -> dict:
    """A y B pareadas por semilla. Diferencia media A - factor B con IC 95 % (t pareada); McNemar
    exacto unilateral sobre «sobrevive hasta el horizonte» en las dos direcciones. Con factor 0.9 y
    la vida, el IC > 0 dice que A vive al menos el 90 % de lo que vive B (no inferioridad)."""
    from scipy import stats
    a = np.array([r[clave] for r in A], float)
    b = np.array([r[clave] for r in B], float)
    dlt = a - factor * b
    n = len(dlt)
    m = float(dlt.mean())
    se = float(dlt.std(ddof=1) / np.sqrt(n)) if n > 1 else float("inf")
    h = _t975(n - 1) * se
    sa = np.array([not r["murio"] for r in A])
    sb = np.array([not r["murio"] for r in B])
    b_ = int((sa & ~sb).sum())     # A sobrevive, B no
    c_ = int((~sa & sb).sum())     # B sobrevive, A no
    p_a = float(stats.binomtest(b_, b_ + c_, 0.5, alternative="greater").pvalue) if b_ + c_ else 1.0
    p_b = float(stats.binomtest(c_, b_ + c_, 0.5, alternative="greater").pvalue) if b_ + c_ else 1.0
    return {"n": n, "media": m, "ic95": [m - h, m + h], "a_mejor_en": int((dlt > 0).sum()),
            "b_mejor_en": int((dlt < 0).sum()), "mcnemar_a_sobrevive_b_no": b_, "mcnemar_b_sobrevive_a_no": c_,
            "p_a_mejor": p_a, "p_b_mejor": p_b}


def gana(cmp_: dict) -> bool:
    """A gana a B: IC 95 % de la diferencia de vida enteramente > 0 y McNemar no significativo a favor
    de B (p_b_mejor >= 0.05)."""
    return cmp_["ic95"][0] > 0 and cmp_["p_b_mejor"] >= 0.05


def no_peor(cmp_: dict) -> bool:
    """A no es peor que B: el IC 95 % de A - B no queda enteramente < 0 y McNemar no significativo a
    favor de B."""
    return cmp_["ic95"][1] >= 0 and cmp_["p_b_mejor"] >= 0.05


def no_inferior(cmp_: dict, margen: float = 0.0) -> bool:
    """No inferioridad con margen (necesidad 4): el IC 95 % de A - B (o de A - factor B) queda
    enteramente por encima de -margen, y McNemar no es significativo a favor de B. A diferencia de
    `no_peor`, es una prueba: con potencia preinscrita, el resultado positivo excluye una pérdida
    mayor que el margen."""
    return cmp_["ic95"][0] > -margen and cmp_["p_b_mejor"] >= 0.05


def estabilidad(r: dict, banda=(0.5, 2.0), sat_max=0.25) -> dict | None:
    """Criterio 4 de 2.5 en una vida: en todas las ventanas de `VENTANA_ACTIVIDAD` pasos, los spikes
    por paso de percibir quedan entre banda[0] y banda[1] veces los de la primera ventana (ni
    torpor ni desborde), y la fracción de ocultas saturadas o apagadas no pasa de sat_max."""
    w = r.get("serie_actividad") or []
    if not w:
        return None
    ref = w[0][1]
    raz = [x[1] / ref for x in w] if ref > 0 else [0.0]
    sat = [x[2] for x in w if x[2] is not None]
    ok_a = ref > 0 and banda[0] <= min(raz) and max(raz) <= banda[1]
    ok_s = not sat or max(sat) <= sat_max
    return {"estable": bool(ok_a and ok_s), "actividad": bool(ok_a), "saturacion": bool(ok_s),
            "razon_min": float(min(raz)), "razon_max": float(max(raz)),
            "saturadas_max": float(max(sat)) if sat else None,
            "saturadas_ultima": float(sat[-1]) if sat else None}


def veredicto_n4(prefijo=PREFIJO):
    """Prueba de salida de la etapa 4 (criterios 1 a 4 de 2.5), con los márgenes preinscritos. La
    compuerta a probar y su reservorio salen de los criterios ("principal", "reservorio"; en
    necesidad 4, g2 y d_g2)."""
    crit = json.loads(CRITERIOS.read_text())
    gp, dr = crit.get("principal", "g2"), crit.get("reservorio", "d_g2")
    semillas = crit["semillas_medicion"]
    M = crit["margenes"]
    E4 = crit["estabilidad"]
    conds = crit["condiciones_medidas"]
    sem_c = {c: crit.get("semillas_por_condicion", {}).get(c, semillas) for c in conds}
    R = {c: [_hecho(f"{prefijo}_{c}_s{s}") for s in sem_c[c]] for c in conds}
    faltan = {c: sum(r is None for r in v) for c, v in R.items() if any(r is None for r in v)}
    if faltan:
        print("faltan vidas:", faltan)
        return None
    out = {"semillas": [semillas[0], semillas[-1], len(semillas)],
           "tabla": {c: tabla(sem_c[c], prefijo, (c,)).get(c) for c in conds}, "comparaciones": {}}
    C = out["comparaciones"]
    g2, b = R[gp], R["b"]
    # criterio 1: la compuerta vive más que c y que el reservorio con la misma compuerta
    for y in ("c", dr):
        C[f"vida_{gp}-{y}"] = comparar(g2, R[y])
        C[f"anticipacion_{gp}-{y}"] = comparar(g2, R[y], "pred_real_acierto")
        C[f"balance_{gp}-{y}"] = comparar(g2, R[y], "balance_por_paso")
    c1 = gana(C[f"vida_{gp}-c"]) and gana(C[f"vida_{gp}-{dr}"])
    # criterio 2: balance por paso no menor que el de esos controles (no inferioridad con margen)
    c2 = all(no_inferior(C[f"balance_{gp}-{y}"], M["balance"]) for y in ("c", dr))
    # criterio 3: menos energía de aprender que b, con vida y anticipación no inferiores
    C[f"vida_{gp}-0.9b"] = comparar(g2, b, factor=1 - M["vida"])
    C[f"vida_{gp}-b"] = comparar(g2, b)
    C[f"anticipacion_{gp}-b"] = comparar(g2, b, "pred_real_acierto")
    C[f"energia_aprender_{gp}-b"] = comparar(g2, b, "energia_aprender_por_paso")
    c3_v = no_inferior(C[f"vida_{gp}-0.9b"], 0.0)
    c3_a = no_inferior(C[f"anticipacion_{gp}-b"], M["anticipacion"])
    c3_e = C[f"energia_aprender_{gp}-b"]["ic95"][1] < 0
    # descriptivo: anticipación por tercio de vida (las vidas que tienen el tercio en los dos lados)
    if all("pred_real_acierto_tercios" in r for r in g2 + b):
        for k in range(3):
            par = [(x, y) for x, y in zip(g2, b) if not (np.isnan(x["pred_real_acierto_tercios"][k])
                                                         or np.isnan(y["pred_real_acierto_tercios"][k]))]
            A_ = [{**x, "t": x["pred_real_acierto_tercios"][k]} for x, _ in par]
            B_ = [{**y, "t": y["pred_real_acierto_tercios"][k]} for _, y in par]
            C[f"anticipacion_tercio{k + 1}_{gp}-b"] = comparar(A_, B_, "t")
    c3 = c3_v and c3_a and c3_e
    # criterio 4: actividad estable toda la vida
    est = {c: [estabilidad(r, tuple(E4["banda"]), E4["saturadas_max"]) for r in R[c]]
           for c in conds if c not in ("e",)}
    resumen = {}
    for c, v in est.items():
        v = [x for x in v if x is not None]
        resumen[c] = {"n": len(v), "fraccion_estable": float(np.mean([x["estable"] for x in v])),
                      "fraccion_actividad": float(np.mean([x["actividad"] for x in v])),
                      "fraccion_saturacion": float(np.mean([x["saturacion"] for x in v])),
                      "razon_min": float(min(x["razon_min"] for x in v)),
                      "razon_max": float(max(x["razon_max"] for x in v)),
                      "saturadas_max": float(max((x["saturadas_max"] or 0.0) for x in v)),
                      "saturadas_ultima_media": float(np.mean([(x["saturadas_ultima"] or 0.0) for x in v]))}
    out["estabilidad"] = resumen
    c4 = resumen[gp]["fraccion_estable"] >= E4["fraccion_vidas"]
    out["criterios"] = {f"1_vive_mas_que_c_y_{dr}": c1, "2_balance_no_menor": c2,
                        "3_ahorra_sin_perder": c3, "3_vida_no_inferior": c3_v,
                        "3_anticipacion_no_inferior": c3_a, "3_menos_energia": c3_e,
                        "4_actividad_estable": c4}
    out["etapa_4_cumplida"] = bool(c1 and c2 and c3 and c4)
    _guardar(f"{prefijo}_veredicto", out)
    print(json.dumps({k: out[k] for k in ("criterios", "etapa_4_cumplida", "estabilidad")}, indent=1))
    return out


# ------------------------------------------------------------------ salida en log-odds (README 6.12)
def calibrar_cond(pref: str, valores, semillas=tuple(range(100, 120))):
    """La tasa de las condiciones «<pref>_<eta>» en las semillas piloto: mayor anticipación media,
    empate dentro de 0.005, mayor vida media; regla del borde de un paso más hacia afuera (/3 o x3),
    hasta dos por lado (la de calibrar_lo)."""
    valores = sorted(float(v) for v in valores)
    base_min, base_max = valores[0], valores[-1]
    probados = list(valores)
    while True:
        correr([f"{pref}_{v:g}" for v in probados], semillas)
        filas = []
        for v in sorted(probados):
            R = [_hecho(f"{PREFIJO}_{pref}_{v:g}_s{s_}") for s_ in semillas]
            filas.append({"eta": v, "anticipacion": float(np.mean([r["pred_real_acierto"] for r in R])),
                          "vida": float(np.mean([r["vida"] for r in R]))})
        mejor = max(f["anticipacion"] for f in filas)
        cand = [f for f in filas if f["anticipacion"] >= mejor - 0.005]
        elegido = max(cand, key=lambda f: f["vida"])["eta"]
        nuevo = None
        if elegido == min(probados) and sum(v < base_min for v in probados) < 2:
            nuevo = float(f"{elegido / 3:.1g}")
        elif elegido == max(probados) and sum(v > base_max for v in probados) < 2:
            nuevo = float(f"{elegido * 3:.1g}")
        if nuevo is None or nuevo in probados:
            return {"semillas": list(semillas), "filas": filas, "elegido": elegido,
                    "grilla_preinscrita": valores, "probados": sorted(probados)}
        probados.append(nuevo)


def calibrar_ra(ks, etas, semillas=tuple(range(100, 120))):
    """Capa rala (README 6.20): k activas y tasa de las condiciones «ra_k<k>_<eta>» en las semillas
    piloto. Regla de calibrar_cond sobre todos los pares (k, eta): mayor anticipación media, empate
    dentro de 0.005, mayor vida media; la regla del borde (un paso /3 o x3, hasta dos por lado) en la
    tasa del k elegido."""
    ks = sorted(int(k) for k in ks)
    etas = sorted(float(e) for e in etas)
    probados = {k: list(etas) for k in ks}
    while True:
        correr([f"ra_k{k}_{v:g}" for k in ks for v in probados[k]], semillas)
        filas = []
        for k in ks:
            for v in sorted(probados[k]):
                R = [_hecho(f"{PREFIJO}_ra_k{k}_{v:g}_s{s_}") for s_ in semillas]
                filas.append({"k": k, "eta": v, "anticipacion": float(np.mean([r["pred_real_acierto"] for r in R])),
                              "vida": float(np.mean([r["vida"] for r in R])),
                              "balance_por_paso": float(np.mean([r["balance_por_paso"] for r in R])),
                              "energia_rala_por_paso": float(np.mean([r["energia_rala_por_paso"] for r in R]))})
        mejor = max(f["anticipacion"] for f in filas)
        cand = [f for f in filas if f["anticipacion"] >= mejor - 0.005]
        el = max(cand, key=lambda f: f["vida"])
        k, v, P = el["k"], el["eta"], probados[el["k"]]
        nuevo = None
        if v == min(P) and sum(x < etas[0] for x in P) < 2:
            nuevo = float(f"{v / 3:.1g}")
        elif v == max(P) and sum(x > etas[-1] for x in P) < 2:
            nuevo = float(f"{v * 3:.1g}")
        if nuevo is None or nuevo in P:
            return {"semillas": list(semillas), "filas": filas, "elegido": {"k": k, "eta": v},
                    "grilla_preinscrita": {"k": ks, "eta": etas}, "probados": {str(a): sorted(b) for a, b in probados.items()}}
        P.append(nuevo)


def calibrar_lo(valores, semillas=tuple(range(100, 120))):
    """Prueba formal de la salida en log-odds (criterios_necesidad_lo.json): la tasa de la red con la
    salida en log-odds, en las semillas piloto; mayor anticipación media, empate dentro de 0.005,
    mayor vida media. Regla del borde: si la elegida es un extremo de lo probado, se prueba el valor
    siguiente hacia afuera (x3 o /3), hasta dos pasos por lado."""
    valores = sorted(float(v) for v in valores)
    base_min, base_max = valores[0], valores[-1]
    probados = list(valores)
    while True:
        correr([f"lo_{v:g}" for v in probados], semillas)
        filas = []
        for v in probados:
            R = [_hecho(f"{PREFIJO}_lo_{v:g}_s{s_}") for s_ in semillas]
            filas.append({"eta": v, "anticipacion": float(np.mean([r["pred_real_acierto"] for r in R])),
                          "vida": float(np.mean([r["vida"] for r in R]))})
        mejor = max(f["anticipacion"] for f in filas)
        cand = [f for f in filas if f["anticipacion"] >= mejor - 0.005]
        elegido = max(cand, key=lambda f: f["vida"])["eta"]
        nuevo = None
        if elegido == min(probados) and sum(v < base_min for v in probados) < 2:
            nuevo = float(f"{elegido / 3:.1g}")
        elif elegido == max(probados) and sum(v > base_max for v in probados) < 2:
            nuevo = float(f"{elegido * 3:.1g}")
        if nuevo is None or nuevo in probados:
            return {"semillas": list(semillas), "filas": filas, "elegido": elegido,
                    "grilla_preinscrita": valores, "probados": sorted(probados)}
        probados.append(nuevo)


# ------------------------------------------------------------------ etapa 5, octava prueba: sueño en W4 (séptima en sus criterios)


# ------------------------------------------------------------------ auditoría del balance (README)


# ------------------------------------------------------------------ etapa 4 con la salida en log-odds


def veredicto(prefijo=PREFIJO):
    crit = json.loads(CRITERIOS.read_text())
    semillas = crit.get("semillas_medicion") or crit["semillas"]["medicion"]
    if EXP == "3":
        return veredicto_n3(prefijo)
    if EXP in ("4", "5", "6"):
        return veredicto_n4(prefijo)
    conds = [c for c in crit["condiciones"] if c != "e1"]
    R = {c: [_hecho(f"{prefijo}_{c}_s{s}") for s in semillas] for c in conds}
    faltan = {c: sum(r is None for r in v) for c, v in R.items() if any(r is None for r in v)}
    if faltan:
        print("faltan vidas:", faltan)
        return None
    out = {"semillas": semillas, "tabla": tabla(semillas, prefijo, conds)}
    cmp_ = {f"{x}-{y}": comparar(R[x], R[y]) for x, y in (("a", "c"), ("a", "d"), ("a", "b"), ("a", "e"),
                                                          ("a", "f"), ("b", "c"), ("b", "d"))}
    cmp_["energia_aprender_a-b"] = comparar(R["a"], R["b"], "energia_aprender_por_paso")
    for x, y in (("a", "c"), ("a", "d"), ("a", "b"), ("a", "e")):
        cmp_[f"anticipacion_{x}-{y}"] = comparar(R[x], R[y], "pred_real_acierto")
    out["comparaciones"] = cmp_
    principal = gana(cmp_["a-c"]) and gana(cmp_["a-d"])
    e_ab = cmp_["energia_aprender_a-b"]
    h2 = no_peor(cmp_["a-b"]) and e_ab["ic95"][1] < 0
    out["criterio_principal_cumple"] = principal
    out["hipotesis_necesidad_cumple"] = h2
    out["compuerta_por_el_momento"] = gana(cmp_["a-f"])
    out["reemplaza_al_aprendiz_minimo"] = no_peor(cmp_["a-e"]) and principal and h2
    out["momento_a-f"] = {"gana": gana(cmp_["a-f"]), "comparacion": cmp_["a-f"]}
    _guardar(f"{prefijo}_veredicto", out)
    print(json.dumps(out, indent=1, default=float))
    return out


def veredicto_n3(prefijo=PREFIJO):
    crit = json.loads(CRITERIOS.read_text())
    semillas = crit["semillas_medicion"]
    conds = crit["condiciones_medidas"]
    R = {c: [_hecho(f"{prefijo}_{c}_s{s}") for s in semillas] for c in conds}
    faltan = {c: sum(r is None for r in v) for c, v in R.items() if any(r is None for r in v)}
    if faltan:
        print("faltan vidas:", faltan)
        return None
    out = {"semillas": semillas, "tabla": tabla(semillas, prefijo, conds), "comparaciones": {}}
    C = out["comparaciones"]
    for x, y in (("b", "c"), ("b", "d"), ("b", "da"), ("b", "e")):
        C[f"vida_{x}-{y}"] = comparar(R[x], R[y])
        C[f"anticipacion_{x}-{y}"] = comparar(R[x], R[y], "pred_real_acierto")
    confirmado = gana(C["vida_b-c"]) and gana(C["vida_b-d"])
    out["cerebro_confirmado"] = confirmado
    entran = []
    for g in ("a", "g1", "g2"):
        v = comparar(R[g], R["b"])
        an = comparar(R[g], R["b"], "pred_real_acierto")
        en = comparar(R[g], R["b"], "energia_aprender_por_paso")
        ok = no_peor(v) and an["ic95"][1] >= 0 and en["ic95"][1] < 0
        C[f"vida_{g}-b"], C[f"anticipacion_{g}-b"], C[f"energia_aprender_{g}-b"] = v, an, en
        out[f"compuerta_{g}_entra"] = ok
        if ok:
            t = out["tabla"][g]
            entran.append((-t["pred_real_acierto"], -t["vida_media"], t["energia_aprender_por_paso"], g))
    out["compuerta_por_defecto"] = sorted(entran)[0][3] if entran else "siempre"
    if not confirmado:
        out["decision"] = "el cerebro en tasas no se confirma: se borra"
    else:
        cg = CONDICIONES[out["compuerta_por_defecto"]][1] if entran else "siempre"
        out["decision"] = (f"CerebroTasas pasa al default del agente con plasticidad completa y compuerta {cg}"
                           + ("" if entran else "; ninguna compuerta cumple: en este mundo la necesidad no limita el aprendizaje"))
    _guardar(f"{prefijo}_veredicto", out)
    print(json.dumps(out, indent=1, default=float))
    return out


def validez(prefijo=PREFIJO, semillas=(100, 101, 102, 103, 104)):
    """Validez del mundo en las semillas piloto (preinscrita en los criterios): el techo (e) vive y
    anticipa; la tabla de un símbolo (e1) y el reservorio (d) quedan claramente debajo."""
    crit = json.loads(CRITERIOS.read_text())["validez_del_mundo"]
    R = {c: [_hecho(f"{prefijo}_{c}_s{s}") for s in semillas] for c in ("e", "e1", "d")}
    if any(r is None for v in R.values() for r in v):
        return None
    H = json.loads(CRITERIOS.read_text())["diseno_base"]["horizonte"]
    vida = {c: float(np.mean([r["vida"] for r in v])) for c, v in R.items()}
    ant = {c: float(np.mean([r["pred_real_acierto"] for r in v])) for c, v in R.items()}
    chequeos = {
        "techo_vive": vida["e"] >= crit["techo_vida_min_frac"] * H,
        "techo_anticipa": ant["e"] >= crit["techo_anticipacion_min"],
        "tabla1_falla_anticipacion": ant["e1"] <= crit["tabla1_anticipacion_max"],
        "tabla1_falla_vida": vida["e1"] <= crit["tabla1_vida_max_frac_del_techo"] * vida["e"],
        "reservorio_debajo_anticipacion": ant["d"] <= ant["e"] - crit["reservorio_brecha_anticipacion_min"],
        "reservorio_debajo_vida": vida["d"] <= crit["reservorio_vida_max_frac_del_techo"] * vida["e"],
    }
    return {"vida_media": vida, "anticipacion": ant, "chequeos": chequeos, "valido": all(chequeos.values())}
