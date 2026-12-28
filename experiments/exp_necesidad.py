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
from bioelastic.mundo.cerebro import DEFECTO_030, CerebroTasas  # noqa: E402
from bioelastic.mundo.genoma import Genoma  # noqa: E402
from bioelastic.mundo.senales import Curiosidad  # noqa: E402

EXP = os.environ.get("NECESIDAD", "3")
SALIDA = pathlib.Path(os.environ.get("NECESIDAD_SALIDA", RAIZ / "results" / "mundo" / f"necesidad_{EXP}"))
CRITERIOS = RAIZ / "results" / "mundo" / f"criterios_necesidad_{EXP}.json"
PREFIJO = f"n{EXP}"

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
MEDIDAS = ("a", "b", "c", "d", "da", "d_g2", "d_g3", "d_pc", "e", "f", "g1", "g2", "g3", "pc")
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


def diseno_candidato(nombre: str) -> dict:
    """Necesidad 2: el diseño base con el mundo candidato `nombre` (validez del mundo)."""
    c = json.loads(CRITERIOS.read_text())
    d = json.loads(json.dumps(c["diseno_base"]))
    d["mundo"] = next(w["mundo"] for w in c["mundos_candidatos"]["lista"] if w["nombre"] == nombre)
    return d


def validar(nombre: str, semillas=(100, 101, 102, 103, 104)):
    """Corre la validez del mundo candidato en las semillas piloto: (e), (e1) y (d)."""
    d = diseno_candidato(nombre)
    pref = f"{PREFIJO}v_{nombre}"
    for s in semillas:
        for c in ("e", "e1", "d"):
            n = f"{pref}_{c}_s{s}"
            if _hecho(n) is None:
                r = vida(c, s, d)
                _guardar(n, r)
                print(n, "vida", r["vida"], "anticipa %.2f" % r["pred_real_acierto"], flush=True)
    v = validez(pref, semillas)
    _guardar(f"{pref}_validez", v)
    return v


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
    kw = {"periodo_critico": 0, "salida": "h3c", "modos": 0.0, "rala": 0, "sueno": None, **{k: v for k, v in DEFECTO_030.items() if k != "eta"}}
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
    logro = kw.pop("logro", None)                         # del agente: el resultado como premio (6.42)
    genes = kw.pop("genes", None)                         # del agente: genes distintos de los del default (6.38)

    args = dict(plasticidad=plasticidad, compuerta=compuerta, ocultas=ocultas, eta=eta, amp=rt.get("amp", 0.125),
                semilla=20_000 + semilla, p_azar=d.get("p_azar") or 0.0, tau=d.get("tau") or 300.0, kappa=d.get("kappa") or 0.5,
                theta=d.get("theta") or 0.6, delta=d.get("delta") or 0.05, tau_lento=d.get("tau_lento") or 1000.0, **kw)

    def f(n_in, n_acc, g, rng):
        return CerebroTasas(n_in, n_acc, g, rng, sentidos=indices_sentidos(K), **args)
    f.args = args
    f.tendencia = tendencia
    f.logro = logro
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
        r = nucleo.vidas_w4([nucleo.pedido_w4(m.cfg, semilla, 10_000 + semilla, {**fab.args, "tendencia": fab.tendencia, "logro": fab.logro}, d["crianza"],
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
                tendencia=getattr(fab, "tendencia", 0.0), logro=getattr(fab, "logro", None))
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


def mediana_km(tiempos, eventos) -> float | None:
    """Mediana de Kaplan-Meier con censura por la derecha (eventos: True si se recuperó)."""
    t = np.asarray(tiempos, float)
    ev = np.asarray(eventos, bool)
    S = 1.0
    for u in np.unique(t[ev]):
        n_riesgo = int((t >= u).sum())
        d_ = int(((t == u) & ev).sum())
        S *= 1 - d_ / n_riesgo
        if S <= 0.5:
            return float(u)
    return None


def resumen_reaprendizaje(cond: str, semillas, prefijo=PREFIJO, tipo=None) -> dict:
    """Velocidad de reaprendizaje de una condición en vidas ya medidas (descriptivo). tipo: solo los
    cambios de ese tipo (W3: "vuelve" o "nueva")."""
    F = []
    for s_ in semillas:
        r = _hecho(f"{prefijo}_{cond}_s{s_}")
        F += [{**f, "semilla": s_} for f in r["reaprendizaje"] if f["caida"] is not None
              and (tipo is None or f.get("tipo") == tipo)]
    tiempos = [f["pasos"] if f["pasos"] is not None else f["hasta"] - f["t0"] for f in F]
    eventos = [f["pasos"] is not None for f in F]
    rec = [f["pasos"] for f in F if f["pasos"] is not None]
    return {"condicion": cond, "semillas": [min(semillas), max(semillas), len(semillas)],
            "cambios": len(F), "recuperados": int(sum(eventos)),
            "mediana_km_pasos": mediana_km(tiempos, eventos) if F else None,
            "mediana_pasos_recuperados": float(np.median(rec)) if rec else None,
            "cuartiles_pasos_recuperados": [float(np.percentile(rec, 25)), float(np.percentile(rec, 75))] if rec else None,
            "mediana_predicciones_recuperados": float(np.median([f["predicciones"] for f in F if f["pasos"] is not None])) if rec else None,
            "acierto_previo_medio": float(np.mean([f["previo"] for f in F])) if F else None,
            "acierto_caida_medio": float(np.mean([f["caida"] for f in F])) if F else None,
            "ventana": VENTANA_REAPRENDER, "fraccion": FRACCION_REAPRENDER}


def _semillas(txt: str) -> list[int]:
    if "-" in txt and "," not in txt:
        a, b = txt.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in txt.split(",")]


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


def potencia_n4(objetivo=0.8, margen_vida=0.10, margen_antic=0.03, margen_balance=1e-5):
    """Número de semillas de necesidad 4 (preinscrito): la menor n con potencia >= objetivo para
    cada prueba, con los desvíos de las diferencias pareadas medidos en necesidad 3 (semillas 33 a
    65; t no central, unilateral 2.5 %, que equivale al IC 95 % bilateral).
    - Vida, no inferioridad: g2 - (1 - margen) b > 0, suponiendo g2 = b (media 0.1 b).
    - Anticipación, no inferioridad: g2 - b > -margen, suponiendo g2 = b.
    - Criterio 1: g2 - d con el efecto de N3 (el reservorio que aprende siempre; d_g2 no se midió)
      y g2 - c.
    - Criterio 2: balance g2 - d y g2 - c > -margen, con el efecto de N3.
    Se informa también la potencia si la verdad fuera la estimación puntual de N3."""
    from scipy import stats
    d3 = RAIZ / "results" / "mundo" / "necesidad_3"
    S = range(33, 66)
    L = lambda c, k: np.array([json.loads((d3 / f"n3_{c}_s{s}.json").read_text())[k] for s in S], float)

    def pot(mu, sd, n):
        return float(stats.nct.sf(stats.t.ppf(0.975, n - 1), n - 1, mu * np.sqrt(n) / sd))

    def n_req(mu, sd):
        return next(n for n in range(5, 5000) if pot(mu, sd, n) >= objetivo)

    vb, vg, vc, vd = (L(c, "vida") for c in ("b", "g2", "c", "d"))
    ab, ag = L("b", "pred_real_acierto"), L("g2", "pred_real_acierto")
    bg, bc, bd = (L(c, "balance_por_paso") for c in ("g2", "c", "d"))
    x = vg - (1 - margen_vida) * vb
    y = ag - ab
    pruebas = {
        "vida_g2_no_inferior_a_b": (margen_vida * vb.mean(), x.std(ddof=1), x.mean()),
        "anticipacion_g2_no_inferior_a_b": (margen_antic, y.std(ddof=1), y.mean() + margen_antic),
        "vida_g2_gana_a_d": ((vg - vd).mean(), (vg - vd).std(ddof=1), None),
        "vida_g2_gana_a_c": ((vg - vc).mean(), (vg - vc).std(ddof=1), None),
        "balance_g2_no_menor_que_d": ((bg - bd).mean() + margen_balance, (bg - bd).std(ddof=1), None),
        "balance_g2_no_menor_que_c": ((bg - bc).mean() + margen_balance, (bg - bc).std(ddof=1), None),
    }
    out = {"objetivo": objetivo, "margenes": {"vida": margen_vida, "anticipacion": margen_antic,
                                               "balance": margen_balance}, "pruebas": {}}
    for k, (mu, sd, mu_n3) in pruebas.items():
        out["pruebas"][k] = {"media_supuesta": float(mu), "desvio": float(sd), "n": n_req(mu, sd)}
        if mu_n3 is not None:
            out["pruebas"][k]["media_si_verdad_N3"] = float(mu_n3)
    n = max(v["n"] for v in out["pruebas"].values())
    out["n"] = n
    for k, (mu, sd, mu_n3) in pruebas.items():
        out["pruebas"][k]["potencia_con_n"] = pot(mu, sd, n)
        if mu_n3 is not None:
            out["pruebas"][k]["potencia_con_n_si_verdad_N3"] = pot(mu_n3, sd, n)
    out["vida_media_b_N3"] = float(vb.mean())
    return out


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


def calibrar_e5b(valores, semillas=tuple(range(100, 120))):
    """Etapa 5, segunda prueba: tau del mundo en las semillas piloto; mayor anticipación media,
    empate dentro de 0.005, mayor vida media (criterios_etapa5_2.json)."""
    correr([f"hl_{v:g}" for v in valores], semillas)
    filas = []
    for v in valores:
        R = [_hecho(f"{PREFIJO}_hl_{v:g}_s{s_}") for s_ in semillas]
        filas.append({"tau": v, "anticipacion": float(np.mean([r["pred_real_acierto"] for r in R])),
                      "vida": float(np.mean([r["vida"] for r in R])),
                      "capturas": float(np.mean([r.get("capturas", 0) for r in R]))})
    mejor = max(f["anticipacion"] for f in filas)
    cand = [f for f in filas if f["anticipacion"] >= mejor - 0.005]
    elegido = max(cand, key=lambda f: f["vida"])["tau"]
    return {"semillas": list(semillas), "filas": filas, "elegido": elegido}


def veredicto_e5b(prefijo=PREFIJO):
    """Etapa 5, segunda prueba en el mundo: hl contra pc, no inferioridad con los márgenes de
    necesidad 4 en vida y anticipación."""
    crit = json.loads(CRITERIOS.read_text())
    semillas = crit["semillas_medicion"]
    M = crit["margenes"]
    R = {c: [_hecho(f"{prefijo}_{c}_s{s_}") for s_ in semillas] for c in ("hl", "pc")}
    faltan = {c: sum(r is None for r in v) for c, v in R.items() if any(r is None for r in v)}
    if faltan:
        print("faltan vidas:", faltan)
        return None
    hl, pc = R["hl"], R["pc"]
    C = {"vida_hl-0.9pc": comparar(hl, pc, factor=1 - M["vida"]), "vida_hl-pc": comparar(hl, pc),
         "anticipacion_hl-pc": comparar(hl, pc, "pred_real_acierto"),
         "balance_hl-pc": comparar(hl, pc, "balance_por_paso"),
         "energia_aprender_hl-pc": comparar(hl, pc, "energia_aprender_por_paso")}
    for k in range(3):
        par = [(x, y) for x, y in zip(hl, pc) if not (np.isnan(x["pred_real_acierto_tercios"][k])
                                                      or np.isnan(y["pred_real_acierto_tercios"][k]))]
        C[f"anticipacion_tercio{k + 1}_hl-pc"] = comparar([{**x, "t": x["pred_real_acierto_tercios"][k]} for x, _ in par],
                                                          [{**y, "t": y["pred_real_acierto_tercios"][k]} for _, y in par], "t")
    for tp in ("vuelve", "nueva"):
        par = [(x, y) for x, y in zip(hl, pc) if (x.get("acierto_por_tipo") or {}).get(tp) is not None
               and (y.get("acierto_por_tipo") or {}).get(tp) is not None]
        if len(par) > 2:
            C[f"anticipacion_{tp}_hl-pc"] = comparar([{**x, "t": x["acierto_por_tipo"][tp]} for x, _ in par],
                                                     [{**y, "t": y["acierto_por_tipo"][tp]} for _, y in par], "t")
    for y in ("c", "d_pc"):
        R_y = [_hecho(f"{prefijo}_{y}_s{s_}") for s_ in semillas]
        if all(r is not None for r in R_y):
            C[f"vida_pc-{y}"] = comparar(pc, R_y)
            C[f"anticipacion_pc-{y}"] = comparar(pc, R_y, "pred_real_acierto")
    cv = no_inferior(C["vida_hl-0.9pc"], 0.0)
    ca = no_inferior(C["anticipacion_hl-pc"], M["anticipacion"])
    out = {"semillas": [semillas[0], semillas[-1], len(semillas)], "tau_mundo": crit["diseno"]["proyeccion"],
           "tabla": tabla(semillas, prefijo, ("hl", "pc", "c", "d_pc")), "comparaciones": C,
           "capturas_por_vida": float(np.mean([r["capturas"] for r in hl])),
           "laterales_consolidadas_media": {l: float(np.mean([r["laterales"][l]["consolidadas"] for r in hl]))
                                            for l in hl[0]["laterales"]},
           "reaprendizaje": {c: resumen_reaprendizaje(c, semillas, prefijo) for c in ("hl", "pc")},
           "reaprendizaje_por_tipo": ({c: {tp: resumen_reaprendizaje(c, semillas, prefijo, tp)
                                           for tp in ("vuelve", "nueva")} for c in ("hl", "pc")}
                                      if any("tipo" in f for r in hl for f in r["reaprendizaje"]) else None),
           "criterios": {"vida_no_inferior": cv, "anticipacion_no_inferior": ca},
           "etapa_4_se_sostiene": (bool(gana(C["vida_pc-c"]) and gana(C["vida_pc-d_pc"]))
                                   if "vida_pc-c" in C and "vida_pc-d_pc" in C else None),
           "entra_al_default": bool(cv and ca)}
    _guardar(f"{prefijo}_veredicto", out)
    print(json.dumps({k: out[k] for k in ("criterios", "entra_al_default", "capturas_por_vida")}, indent=1))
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


def _km_boot(A, B, tipo="nueva", n_boot=1000, semilla=0):
    """IC 95 % por bootstrap de semillas (pareado) de la diferencia de medianas de Kaplan-Meier."""
    rng = np.random.default_rng(semilla)
    n = len(A)
    dif = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        a = _reap([A[j] for j in i], tipo)["mediana_km_pasos"]
        b = _reap([B[j] for j in i], tipo)["mediana_km_pasos"]
        if a is not None and b is not None:
            dif.append(a - b)
    return [float(np.percentile(dif, 2.5)), float(np.percentile(dif, 97.5))] if dif else None


def veredicto_vm(prefijo=PREFIJO, balance="libro"):
    """Prueba formal de la velocidad por modo en W4 (criterios_necesidad_vm.json): vm contra lo, el
    default vigente. (a) No inferioridad con los márgenes de necesidad 4: vida (vm - 0.9 lo, IC > 0, y
    McNemar no significativo a favor de lo), anticipación (margen 0.03), balance (margen 1e-5) y
    estabilidad (95 %). (b) Ganancia en el primer nivel del principio de prioridad que no empate:
    anticipación (IC > 0); si empata (el IC contiene 0), velocidad (IC por bootstrap de la diferencia
    de medianas de Kaplan-Meier tras reglas nuevas < 0); si empata, energía de aprender (IC < 0).
    Pasa al default con (a) y (b)."""
    crit = json.loads(CRITERIOS.read_text())
    semillas = crit["semillas_medicion"]
    M = crit["margenes"]
    if balance == "reconstruido":
        # corrección de medición con las vidas guardadas antes del libro de energía: balance_por_paso
        # con la penalidad de la apuesta errada reconstruida (_balance_reconstruido, de la auditoría)
        car = SALIDA / "sin_libro"
        costo = crit["diseno"]["mundo"]["costo_error_apuesta"]
        R = {c: [_leer(car, f"{prefijo}_{c}_s{s_}") for s_ in semillas] for c in ("vm", "lo")}
        R = {c: [None if r is None else {**r, "balance_por_paso": _balance_reconstruido(r, costo)["con_penalidad"]}
                 for r in v] for c, v in R.items()}
    else:
        R = {c: [_hecho(f"{prefijo}_{c}_s{s_}") for s_ in semillas] for c in ("vm", "lo")}
    faltan = {c: sum(r is None for r in v) for c, v in R.items() if any(r is None for r in v)}
    if faltan:
        print("faltan vidas:", faltan)
        return None
    vm, lo = R["vm"], R["lo"]
    C = {"vida_vm-0.9lo": comparar(vm, lo, factor=1 - M["vida"]), "vida_vm-lo": comparar(vm, lo),
         "anticipacion_vm-lo": comparar(vm, lo, "pred_real_acierto"),
         "balance_vm-lo": comparar(vm, lo, "balance_por_paso"),
         "energia_aprender_vm-lo": comparar(vm, lo, "energia_aprender_por_paso")}
    for tp in ("vuelve", "nueva"):
        par = [(x, y) for x, y in zip(vm, lo) if (x.get("acierto_por_tipo") or {}).get(tp) is not None
               and (y.get("acierto_por_tipo") or {}).get(tp) is not None]
        if len(par) > 2:
            C[f"anticipacion_{tp}_vm-lo"] = comparar([{**x, "t": x["acierto_por_tipo"][tp]} for x, _ in par],
                                                     [{**y, "t": y["acierto_por_tipo"][tp]} for _, y in par], "t")
    reap = {c: {tp: _reap(R[c], tp) for tp in ("vuelve", "nueva")} for c in ("vm", "lo")}
    km_ic = _km_boot(vm, lo)
    est = {c: [estabilidad(r) for r in R[c]] for c in ("vm", "lo")}
    frac_est = {c: float(np.mean([e is not None and e["estable"] for e in v])) for c, v in est.items()}
    a = {"vida": no_inferior(C["vida_vm-0.9lo"], 0.0),
         "anticipacion": no_inferior(C["anticipacion_vm-lo"], M["anticipacion"]),
         "balance": no_inferior(C["balance_vm-lo"], M["balance"]),
         "estabilidad": bool(frac_est["vm"] >= 0.95)}
    ica = C["anticipacion_vm-lo"]["ic95"]
    ice = C["energia_aprender_vm-lo"]["ic95"]
    if ica[0] > 0:
        nivel, gana_ = "anticipacion", True
    elif ica[1] < 0:
        nivel, gana_ = "anticipacion", False
    elif km_ic is not None and (km_ic[1] < 0 or km_ic[0] > 0):
        nivel, gana_ = "velocidad", bool(km_ic[1] < 0)
    elif ice[1] < 0 or ice[0] > 0:
        nivel, gana_ = "energia", bool(ice[1] < 0)
    else:
        nivel, gana_ = "empate", False
    out = {"semillas": [semillas[0], semillas[-1], len(semillas)],
           "eta_modos": crit["diseno"]["eta_modos"], "eps_modos": crit["diseno"]["eps_modos"],
           "tabla": tabla(semillas, prefijo, ("vm", "lo")), "comparaciones": C, "reaprendizaje_por_tipo": reap,
           "km_nueva_vm-lo_ic95_bootstrap": km_ic, "fraccion_estable": frac_est,
           "saturadas_ultima_media": {c: float(np.nanmean([e["saturadas_ultima"] for e in v if e and
                                                           e["saturadas_ultima"] is not None])) for c, v in est.items()},
           "no_inferioridad": a, "ganancia": {"nivel": nivel, "gana": gana_},
           "pasa_al_default": bool(all(a.values()) and gana_), "balance": balance}
    _guardar(f"{prefijo}_veredicto" + ("_reconstruido" if balance == "reconstruido" else ""), out)
    print(json.dumps({k: out[k] for k in ("no_inferioridad", "ganancia", "pasa_al_default", "fraccion_estable")},
                     indent=1))
    return out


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


def veredicto_par(cand: str, base: str, prefijo=PREFIJO, nombre: str | None = None, extra: dict | None = None):
    """Prueba formal en W4 de la condición cand contra base, el default vigente, con los criterios de
    necesidad 4 (los de veredicto_vm) y el balance neto del libro de energía. (a) No inferioridad: vida
    (cand - 0.9 base, IC > 0, y McNemar no significativo a favor de base), anticipación (margen
    0.03), balance (margen 1e-5) y estabilidad (95 %). (b) Ganancia en el primer nivel del principio de
    prioridad que no empate: anticipación; velocidad (bootstrap de la diferencia de medianas de
    Kaplan-Meier tras reglas nuevas); energía de aprender. Pasa al default con (a) y (b)."""
    crit = json.loads(CRITERIOS.read_text())
    semillas = crit["semillas_medicion"]
    M = crit["margenes"]
    R = {c: [_hecho(f"{prefijo}_{c}_s{s_}") for s_ in semillas] for c in (cand, base)}
    faltan = {c: sum(r is None for r in v) for c, v in R.items() if any(r is None for r in v)}
    if faltan:
        print("faltan vidas:", faltan)
        return None
    A, B = R[cand], R[base]
    par = f"{cand}-{base}"
    C = {f"vida_{cand}-0.9{base}": comparar(A, B, factor=1 - M["vida"]), f"vida_{par}": comparar(A, B),
         f"anticipacion_{par}": comparar(A, B, "pred_real_acierto"),
         f"balance_{par}": comparar(A, B, "balance_por_paso"),
         f"energia_aprender_{par}": comparar(A, B, "energia_aprender_por_paso"),
         f"energia_total_por_paso_{par}": comparar([{**r, "x": r["energia_total"] / max(r["vida"], 1)} for r in A],
                                                   [{**r, "x": r["energia_total"] / max(r["vida"], 1)} for r in B], "x")}
    for tp in ("vuelve", "nueva"):
        pr = [(x, y) for x, y in zip(A, B) if (x.get("acierto_por_tipo") or {}).get(tp) is not None
              and (y.get("acierto_por_tipo") or {}).get(tp) is not None]
        if len(pr) > 2:
            C[f"anticipacion_{tp}_{par}"] = comparar([{**x, "t": x["acierto_por_tipo"][tp]} for x, _ in pr],
                                                     [{**y, "t": y["acierto_por_tipo"][tp]} for _, y in pr], "t")
    reap = {c: {tp: _reap(R[c], tp) for tp in ("vuelve", "nueva")} for c in (cand, base)}
    km_ic = _km_boot(A, B)
    est = {c: [estabilidad(r) for r in R[c]] for c in (cand, base)}
    frac_est = {c: float(np.mean([e is not None and e["estable"] for e in v])) for c, v in est.items()}
    a = {"vida": no_inferior(C[f"vida_{cand}-0.9{base}"], 0.0),
         "anticipacion": no_inferior(C[f"anticipacion_{par}"], M["anticipacion"]),
         "balance": no_inferior(C[f"balance_{par}"], M["balance"]),
         "estabilidad": bool(frac_est[cand] >= 0.95)}
    ica = C[f"anticipacion_{par}"]["ic95"]
    ice = C[f"energia_aprender_{par}"]["ic95"]
    if ica[0] > 0:
        nivel, gana_ = "anticipacion", True
    elif ica[1] < 0:
        nivel, gana_ = "anticipacion", False
    elif km_ic is not None and (km_ic[1] < 0 or km_ic[0] > 0):
        nivel, gana_ = "velocidad", bool(km_ic[1] < 0)
    elif ice[1] < 0 or ice[0] > 0:
        nivel, gana_ = "energia", bool(ice[1] < 0)
    else:
        nivel, gana_ = "empate", False
    flu = {c: {k: float(np.mean([r["flujos"][k] / max(r["vida"], 1) for r in R[c]]))
               for k in ("ingreso", "gasto", "penalidad", "dolor")} for c in (cand, base)}
    out = {"semillas": [semillas[0], semillas[-1], len(semillas)], **(extra or {}),
           "tabla": tabla(semillas, prefijo, (cand, base)), "comparaciones": C, "reaprendizaje_por_tipo": reap,
           f"km_nueva_{par}_ic95_bootstrap": km_ic, "fraccion_estable": frac_est,
           "saturadas_ultima_media": {c: float(np.nanmean([e["saturadas_ultima"] for e in v if e and
                                                           e["saturadas_ultima"] is not None])) for c, v in est.items()},
           "flujos_por_paso": flu,
           "no_inferioridad": a, "ganancia": {"nivel": nivel, "gana": gana_},
           "pasa_al_default": bool(all(a.values()) and gana_), "balance": "libro"}
    _guardar(nombre or f"{prefijo}_veredicto", out)
    print(json.dumps({k: out[k] for k in ("no_inferioridad", "ganancia", "pasa_al_default", "fraccion_estable")},
                     indent=1))
    return out


def veredicto_ra(prefijo=PREFIJO):
    """Prueba formal de la capa rala fija en W4 (criterios_necesidad_ra.json): ra contra vm, el
    default vigente."""
    crit = json.loads(CRITERIOS.read_text())
    d, M = crit["diseno"], crit["margenes"]
    out = veredicto_par("ra", "vm", prefijo, extra={k: d[k] for k in ("rala_n", "rala_k", "eta_rala",
                                                                     "eta_modos", "eps_modos")})
    if out is None:
        return None
    C = out["comparaciones"]
    # no_inferior() exige, en toda comparación, el McNemar de la supervivencia; el texto preinscrito lo
    # pide solo para la vida. Lectura según el texto: anticipación y balance, solo con el IC
    texto = {"vida": out["no_inferioridad"]["vida"],
             "anticipacion": bool(C["anticipacion_ra-vm"]["ic95"][0] > -M["anticipacion"]),
             "balance": bool(C["balance_ra-vm"]["ic95"][0] > -M["balance"]),
             "estabilidad": out["no_inferioridad"]["estabilidad"]}
    # regla 8 de 2.5: entra si gana en una prueba válida y no empeora la vida ni la anticipación en W4
    r8 = {"gana_en_una_prueba_valida": out["ganancia"]["gana"], "no_empeora_la_vida": texto["vida"],
          "no_empeora_la_anticipacion": texto["anticipacion"]}
    r8["entra"] = bool(all(r8.values()))
    out.update({"no_inferioridad_segun_el_texto": texto, "regla_8": r8,
                "nota_mcnemar": "no_inferior() aplica a toda comparación el McNemar de la supervivencia "
                                "(p_b_mejor >= 0.05); el texto preinscrito lo pide solo para la vida. "
                                "no_inferioridad_segun_el_texto lee anticipación y balance solo con el IC"})
    _guardar(f"{prefijo}_veredicto", out)
    print(json.dumps({k: out[k] for k in ("no_inferioridad_segun_el_texto", "regla_8")}, indent=1))
    return out


def piloto_rg(conds, semillas=tuple(range(100, 120)), prefijo=PREFIJO):
    """Chequeo piloto de la regulación en W4 (criterios_necesidad_rg.json, piloto): vida y anticipación
    medias de cada condición contra vm en las semillas piloto; pasa si la vida media es al menos 0.9
    veces la de vm y la anticipación media no es menor que la de vm menos 0.03."""
    crit = json.loads(CRITERIOS.read_text())
    M = crit["margenes"]
    R = {c: [_hecho(f"{prefijo}_{c}_s{s_}") for s_ in semillas] for c in ["vm", *conds]}
    faltan = {c: sum(r is None for r in v) for c, v in R.items() if any(r is None for r in v)}
    if faltan:
        print("faltan vidas:", faltan)
        return None
    med = {c: {"vida": float(np.mean([r["vida"] for r in v])),
               "anticipacion": float(np.mean([r["pred_real_acierto"] for r in v])),
               **({"ganancia_accion": float(np.mean([r["ganancia_accion_media"] for r in v]))}
                  if "ganancia_accion_media" in v[0] else {})} for c, v in R.items()}
    out = {"semillas": [semillas[0], semillas[-1]], "medias": med,
           "pasa": {c: bool(med[c]["vida"] >= (1 - M["vida"]) * med["vm"]["vida"] and
                            med[c]["anticipacion"] >= med["vm"]["anticipacion"] - M["anticipacion"]) for c in conds}}
    _guardar(f"{prefijo}_piloto", out)
    print(json.dumps(out, indent=1))
    return out


def veredicto_rg(prefijo=PREFIJO):
    """Regla 8 de la regulación en W4 (criterios_necesidad_rg.json): rga, rgb y rgab contra vm, cada una
    con los criterios de veredicto_ra (no inferioridad de la vida con el McNemar; anticipación solo con
    el IC)."""
    crit = json.loads(CRITERIOS.read_text())
    d, M = crit["diseno"], crit["margenes"]
    res = {}
    for cand in crit["principal"]:
        out = veredicto_par(cand, "vm", prefijo, nombre=f"{prefijo}_veredicto_{cand}",
                            extra={k: d[k] for k in ("compuerta_accion", "tendencia", "eta_modos", "eps_modos")})
        if out is None:
            res[cand] = None
            continue
        C = out["comparaciones"]
        texto = {"vida": out["no_inferioridad"]["vida"],
                 "anticipacion": bool(C[f"anticipacion_{cand}-vm"]["ic95"][0] > -M["anticipacion"]),
                 "balance": bool(C[f"balance_{cand}-vm"]["ic95"][0] > -M["balance"]),
                 "estabilidad": out["no_inferioridad"]["estabilidad"]}
        r8 = {"no_empeora_la_vida": texto["vida"], "no_empeora_la_anticipacion": texto["anticipacion"]}
        r8["cumple"] = bool(all(r8.values()))
        if not texto["vida"]:
            # causa de la pérdida de vida (regla 8 refinada, 2.5): el libro de energía y la anticipación
            R = {c: [_hecho(f"{prefijo}_{c}_s{s_}") for s_ in crit["semillas_medicion"]] for c in (cand, "vm")}
            fl = {k: comparar([{**a, "x": a["flujos"][k] / max(a["vida"], 1)} for a in R[cand]],
                              [{**b, "x": b["flujos"][k] / max(b["vida"], 1)} for b in R["vm"]], "x")
                  for k in ("ingreso", "gasto", "penalidad")}
            aprende_peor = bool(C[f"anticipacion_{cand}-vm"]["ic95"][1] < 0)
            por_energia = bool(fl["gasto"]["ic95"][0] > 0 and fl["ingreso"]["ic95"][1] >= 0)
            r8["causa"] = {"flujos_por_paso": fl, "aprende_peor_en_w4": aprende_peor, "por_energia": por_energia,
                           "lectura": ("aprende peor: no entra" if aprende_peor else
                                       "deuda de energía, si no pierde en ninguna prueba de juego" if por_energia
                                       else "sin causa aislada: no entra")}
        out.update({"no_inferioridad_segun_el_texto": texto, "regla_8_w4": r8})
        _guardar(f"{prefijo}_veredicto_{cand}", out)
        res[cand] = {"no_inferioridad_segun_el_texto": texto, "regla_8_w4": r8,
                     "vida": C[f"vida_{cand}-vm"], "anticipacion": C[f"anticipacion_{cand}-vm"]}
    _guardar(f"{prefijo}_veredicto", res)
    print(json.dumps({c: (v and v["regla_8_w4"]) for c, v in res.items()}, indent=1))
    return res


def piloto_vel(cond: str, semillas=tuple(range(100, 120))) -> dict:
    """Chequeo piloto de la velocidad de aprendizaje (criterios_necesidad_vel.json, campo piloto): el
    candidato elegido en Pong contra vm en las semillas piloto de W4. Pasa si su vida media no es menor
    que 0.9 veces la de vm y su anticipación media no es menor que la de vm menos 0.03."""
    correr(["vm", cond], semillas)
    R = {c: [_hecho(f"{PREFIJO}_{c}_s{s_}") for s_ in semillas] for c in ("vm", cond)}
    m = {c: {"vida": float(np.mean([r["vida"] for r in v])), "anticipacion": float(np.mean([r["pred_real_acierto"] for r in v])),
             "balance_por_paso": float(np.mean([r["balance_por_paso"] for r in v])),
             "energia_aprender_por_paso": float(np.mean([r["energia_aprender_por_paso"] for r in v]))} for c, v in R.items()}
    pasa = bool(m[cond]["vida"] >= 0.9 * m["vm"]["vida"] and m[cond]["anticipacion"] >= m["vm"]["anticipacion"] - 0.03)
    out = {"cond": cond, "semillas": list(semillas), "medias": m, "pasa": pasa}
    _guardar(f"{PREFIJO}_piloto_{cond}", out)
    print(json.dumps(out, indent=1))
    return out


def veredicto_vel(prefijo=PREFIJO):
    """Velocidad de aprendizaje en W4 (criterios_necesidad_vel.json): cada candidato presente (rd, tf,
    rdtf) contra vm con veredicto_par y la regla 8 leída según el texto (vida con McNemar; anticipación
    solo con el IC)."""
    crit = json.loads(CRITERIOS.read_text())
    M = crit["margenes"]
    res = {}
    for cand in ("rd", "tf", "rdtf"):
        if any(_hecho(f"{prefijo}_{cand}_s{s_}") is None for s_ in crit["semillas_medicion"]):
            continue
        nombre = f"{prefijo}_veredicto_{cand}"
        out = veredicto_par(cand, "vm", prefijo, nombre=nombre,
                            extra={k: crit["diseno"][k] for k in ("repaso", "tercer_factor", "eta_modos", "eps_modos")})
        C = out["comparaciones"]
        texto = {"vida": out["no_inferioridad"]["vida"],
                 "anticipacion": bool(C[f"anticipacion_{cand}-vm"]["ic95"][0] > -M["anticipacion"]),
                 "balance": bool(C[f"balance_{cand}-vm"]["ic95"][0] > -M["balance"]),
                 "estabilidad": out["no_inferioridad"]["estabilidad"]}
        r8 = {"no_empeora_la_vida": texto["vida"], "no_empeora_la_anticipacion": texto["anticipacion"]}
        r8["cumple_w4"] = bool(all(r8.values()))
        R = [_hecho(f"{prefijo}_{cand}_s{s_}") for s_ in crit["semillas_medicion"]]
        extra_e = {k: float(np.mean([r.get(k, 0.0) for r in R])) for k in ("energia_repaso_por_paso", "energia_tf_por_paso")}
        extra_e["repasadas_por_paso"] = float(np.mean([r.get("repasadas", 0) / max(r["vida"], 1) for r in R]))
        out.update({"no_inferioridad_segun_el_texto": texto, "regla_8_w4": r8, "energia_de_la_pieza": extra_e})
        _guardar(nombre, out)
        res[cand] = {"regla_8_w4": r8, "texto": texto, "ganancia": out["ganancia"]}
    print(json.dumps(res, indent=1))
    return res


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


def _reap(R, tipo=None) -> dict:
    """Mediana de Kaplan-Meier del reaprendizaje en una lista de vidas (como resumen_reaprendizaje)."""
    F = [f for r in R for f in r["reaprendizaje"] if f["caida"] is not None
         and (tipo is None or f.get("tipo") == tipo)]
    tiempos = [f["pasos"] if f["pasos"] is not None else f["hasta"] - f["t0"] for f in F]
    eventos = [f["pasos"] is not None for f in F]
    rec = [f["pasos"] for f in F if f["pasos"] is not None]
    return {"cambios": len(F), "recuperados": int(sum(eventos)),
            "mediana_km_pasos": mediana_km(tiempos, eventos) if F else None,
            "mediana_pasos_recuperados": float(np.median(rec)) if rec else None,
            "acierto_previo_medio": float(np.mean([f["previo"] for f in F])) if F else None,
            "acierto_caida_medio": float(np.mean([f["caida"] for f in F])) if F else None}


def _leer(carpeta: pathlib.Path, nombre: str):
    f = carpeta / (nombre + ".json")
    return json.loads(f.read_text()) if f.exists() else None


def veredicto_lo(prefijo=PREFIJO):
    """Prueba formal de la salida en log-odds en W4 (criterios_necesidad_lo.json), con el principio
    de prioridad: (1) aprendizaje, anticipación de lo contra pc con IC 95 % > 0; (2) velocidad,
    mediana de Kaplan-Meier de la recuperación tras reglas nuevas de lo menor que el umbral; (3) vida
    no inferior, IC de lo − 0.9 pc > 0 y McNemar no significativo a favor de pc; (4) estabilidad, el
    95 % de las vidas estables. Descriptivo: energía, estaciones que vuelven, la etapa 4 con c y d_lo,
    y W2 (semillas de 6.2.9) contra la mediana vieja."""
    crit = json.loads(CRITERIOS.read_text())
    semillas = crit["semillas_medicion"]
    M = crit["margenes"]
    R = {c: [_hecho(f"{prefijo}_{c}_s{s_}") for s_ in semillas] for c in ("lo", "pc")}
    faltan = {c: sum(r is None for r in v) for c, v in R.items() if any(r is None for r in v)}
    if faltan:
        print("faltan vidas:", faltan)
        return None
    lo, pc = R["lo"], R["pc"]
    C = {"anticipacion_lo-pc": comparar(lo, pc, "pred_real_acierto"),
         "vida_lo-0.9pc": comparar(lo, pc, factor=1 - M["vida"]), "vida_lo-pc": comparar(lo, pc),
         "balance_lo-pc": comparar(lo, pc, "balance_por_paso"),
         "energia_aprender_lo-pc": comparar(lo, pc, "energia_aprender_por_paso")}
    for tp in ("vuelve", "nueva"):
        par = [(x, y) for x, y in zip(lo, pc) if (x.get("acierto_por_tipo") or {}).get(tp) is not None
               and (y.get("acierto_por_tipo") or {}).get(tp) is not None]
        if len(par) > 2:
            C[f"anticipacion_{tp}_lo-pc"] = comparar([{**x, "t": x["acierto_por_tipo"][tp]} for x, _ in par],
                                                     [{**y, "t": y["acierto_por_tipo"][tp]} for _, y in par], "t")
    for y in ("c", "d_lo"):
        R_y = [_hecho(f"{prefijo}_{y}_s{s_}") for s_ in semillas]
        if all(r is not None for r in R_y):
            C[f"vida_lo-{y}"] = comparar(lo, R_y)
            C[f"anticipacion_lo-{y}"] = comparar(lo, R_y, "pred_real_acierto")
            C[f"balance_lo-{y}"] = comparar(lo, R_y, "balance_por_paso")
    reap = {c: {tp: _reap(R[c], tp) for tp in ("vuelve", "nueva")} for c in ("lo", "pc")}
    est = {c: [estabilidad(r) for r in R[c]] for c in ("lo", "pc")}
    frac_est = {c: float(np.mean([e is not None and e["estable"] for e in v])) for c, v in est.items()}
    umbral = crit["criterios"]["velocidad"]["umbral_pasos"]
    m_lo = reap["lo"]["nueva"]["mediana_km_pasos"]
    c1 = bool(C["anticipacion_lo-pc"]["ic95"][0] > 0)
    c2 = bool(m_lo is not None and m_lo < umbral)
    c3 = no_inferior(C["vida_lo-0.9pc"], 0.0)
    c4 = bool(frac_est["lo"] >= crit["criterios"]["estabilidad"]["fraccion_minima"])
    out = {"semillas": [semillas[0], semillas[-1], len(semillas)], "eta_logodds": crit["diseno"]["eta_logodds"],
           "tabla": tabla(semillas, prefijo, ("lo", "pc", "c", "d_lo")), "comparaciones": C,
           "reaprendizaje_por_tipo": reap, "fraccion_estable": frac_est,
           "saturadas_ultima_media": {c: float(np.nanmean([e["saturadas_ultima"] for e in v if e and
                                                           e["saturadas_ultima"] is not None])) for c, v in est.items()},
           "criterios": {"1_aprendizaje": c1, "2_velocidad": c2, "3_vida_no_inferior": c3, "4_estabilidad": c4},
           "etapa_4_con_lo": (bool(gana(C["vida_lo-c"]) and gana(C["vida_lo-d_lo"]))
                              if "vida_lo-c" in C and "vida_lo-d_lo" in C else None),
           "pasa_al_default": bool(c1 and c2 and c3 and c4)}
    w2 = crit.get("w2_descriptivo")
    if w2:
        car = RAIZ / w2["carpeta"]
        s2 = list(range(w2["semillas"][0], w2["semillas"][1] + 1))
        L2 = [_leer(car, f"n6_lo_{crit['diseno']['eta_logodds']:g}_s{s_}") for s_ in s2]
        viejo = RAIZ / "results" / "mundo" / "necesidad_6"
        P2 = [_leer(viejo, f"n6_pc_s{s_}") for s_ in s2]
        B2 = [_leer(viejo, f"n6_b_s{s_}") for s_ in s2]
        if all(r is not None for r in L2 + P2 + B2):
            out["w2"] = {"lo": _reap(L2), "pc": _reap(P2), "b": _reap(B2),
                         "vida_lo-pc": comparar(L2, P2), "anticipacion_lo-pc": comparar(L2, P2, "pred_real_acierto"),
                         "tabla_lo": {"vida_media": float(np.mean([r["vida"] for r in L2])),
                                      "anticipacion": float(np.mean([r["pred_real_acierto"] for r in L2]))},
                         "mediana_vieja_b": w2["mediana_vieja_b"], "mediana_vieja_pc": w2["mediana_vieja_pc"]}
    _guardar(f"{prefijo}_veredicto", out)
    print(json.dumps({k: out[k] for k in ("criterios", "pasa_al_default", "fraccion_estable", "etapa_4_con_lo")},
                     indent=1))
    return out


# ------------------------------------------------------------------ etapa 5, octava prueba: sueño en W4 (séptima en sus criterios)
def _olvido(R, margen: float, fraccion_km: float, pref: str, semillas) -> dict:
    """La regla de olvido de validar_w5: la diferencia pareada por vida entre la caída al volver una
    estación y la caída con reglas nuevas tiene IC 95 % con límite superior < margen, y la mediana de
    Kaplan-Meier del reaprendizaje al volver es al menos fraccion_km de la de reglas nuevas."""
    from scipy import stats

    def caida(r, tp):
        v = [f["caida"] for f in r["reaprendizaje"] if f.get("tipo") == tp and f["caida"] is not None]
        return float(np.mean(v)) if v else None
    par = [(caida(r, "vuelve"), caida(r, "nueva")) for r in R]
    par = [(a, b) for a, b in par if a is not None and b is not None]
    dlt = [a - b for a, b in par]
    n = len(dlt)
    m_ = float(np.mean(dlt)) if n else float("nan")
    h = float(stats.t.ppf(0.975, n - 1) * np.std(dlt, ddof=1) / np.sqrt(n)) if n > 1 else float("inf")
    km = {tp: _reap(R, tp) for tp in ("vuelve", "nueva")}
    kv, kn = km["vuelve"]["mediana_km_pasos"], km["nueva"]["mediana_km_pasos"]
    olvida = bool(n > 1 and m_ + h < margen and kv is not None and kn is not None and kv >= fraccion_km * kn)
    return {"vidas_con_los_dos_tipos": n, "caida_vuelve_menos_nueva": m_, "ic95": [m_ - h, m_ + h],
            "caida_vuelve": float(np.mean([a for a, _ in par])) if par else None,
            "caida_nueva": float(np.mean([b for _, b in par])) if par else None,
            "km": km, "olvida": olvida}


def validar_olvido_su():
    """Control de validez de W4 para el sueño (regla 6 de 2.5; criterios_necesidad_su.json): con el
    default (lo), ¿olvida W4 al volver una estación? Si olvida, la prueba del sueño es válida."""
    crit = json.loads(CRITERIOS.read_text())
    V = crit["validez"]
    semillas = V["semillas"]
    d = diseno()
    correr(["lo"], semillas)
    R = [_hecho(f"{PREFIJO}_lo_s{s_}") for s_ in semillas]
    out = {"semillas": [semillas[0], semillas[-1], len(semillas)],
           "vida_lo": float(np.mean([r["vida"] for r in R])),
           "anticipacion_lo": float(np.mean([r["pred_real_acierto"] for r in R])),
           **_olvido(R, V["margen_caida"], V["fraccion_km"], PREFIJO, semillas)}
    out["prueba_valida"] = out["olvida"]
    _guardar(f"{PREFIJO}_validez", out)
    print(json.dumps({k: v for k, v in out.items() if k != "km"}, indent=1, default=float))
    print({tp: (x["mediana_km_pasos"], x["cambios"], x["acierto_previo_medio"], x["acierto_caida_medio"])
           for tp, x in out["km"].items()})
    return out


def calibrar_su():
    """Repasos por unidad de presión del sueño en el mundo, en las semillas piloto de la calibración:
    mayor vida media; empate dentro del 2 % de la vida de lo en las mismas semillas, menos repasos."""
    crit = json.loads(CRITERIOS.read_text())
    K = crit["calibracion"]
    sem = K["semillas"]
    correr(["lo"] + [f"su_{v:g}" for v in K["grilla"]], sem)
    vlo = float(np.mean([_hecho(f"{PREFIJO}_lo_s{s_}")["vida"] for s_ in sem]))
    filas = []
    for v in K["grilla"]:
        R = [_hecho(f"{PREFIJO}_su_{v:g}_s{s_}") for s_ in sem]
        filas.append({"repasos_por_unidad": v, "vida": float(np.mean([r["vida"] for r in R])),
                      "anticipacion": float(np.mean([r["pred_real_acierto"] for r in R])),
                      "fraccion_dormido": float(np.mean([r["fraccion_dormido"] for r in R])),
                      "repasos_por_evento": float(np.mean([r["repasos_por_evento"] for r in R])),
                      "energia_sueno_por_paso": float(np.mean([r["energia_sueno"] / max(r["vida"], 1) for r in R]))})
    mejor = max(f["vida"] for f in filas)
    elegido = min((f for f in filas if f["vida"] >= mejor - 0.02 * vlo), key=lambda f: f["repasos_por_unidad"])
    out = {"semillas": [sem[0], sem[-1], len(sem)], "vida_lo": vlo, "filas": filas,
           "elegido": elegido["repasos_por_unidad"]}
    _guardar(f"{PREFIJO}_calibracion", out)
    print(json.dumps(out, indent=1, default=float))
    return out


def veredicto_su(prefijo=PREFIJO):
    """Sueño en W4 contra el default (lo), con los márgenes de necesidad 4: (1) vida no inferior,
    IC de su - 0.9 lo > 0 y McNemar no significativo a favor de lo; (2) anticipación no inferior,
    IC de su - lo > -0.03; (3) estabilidad, el 95 % de las vidas estables. Si el control de validez
    no pasó, el resultado es descriptivo."""
    crit = json.loads(CRITERIOS.read_text())
    semillas = crit["semillas_medicion"]
    M = crit["margenes"]
    R = {c: [_hecho(f"{prefijo}_{c}_s{s_}") for s_ in semillas] for c in ("su", "lo")}
    faltan = {c: sum(r is None for r in v) for c, v in R.items() if any(r is None for r in v)}
    if faltan:
        print("faltan vidas:", faltan)
        return None
    su, lo = R["su"], R["lo"]
    C = {"vida_su-0.9lo": comparar(su, lo, factor=1 - M["vida"]), "vida_su-lo": comparar(su, lo),
         "anticipacion_su-lo": comparar(su, lo, "pred_real_acierto"),
         "balance_su-lo": comparar(su, lo, "balance_por_paso"),
         "energia_aprender_su-lo": comparar(su, lo, "energia_aprender_por_paso")}
    for tp in ("vuelve", "nueva"):
        par = [(x, y) for x, y in zip(su, lo) if (x.get("acierto_por_tipo") or {}).get(tp) is not None
               and (y.get("acierto_por_tipo") or {}).get(tp) is not None]
        if len(par) > 2:
            C[f"anticipacion_{tp}_su-lo"] = comparar([{**x, "t": x["acierto_por_tipo"][tp]} for x, _ in par],
                                                     [{**y, "t": y["acierto_por_tipo"][tp]} for _, y in par], "t")
    reap = {c: {tp: _reap(R[c], tp) for tp in ("vuelve", "nueva")} for c in ("su", "lo")}
    est = {c: [estabilidad(r) for r in R[c]] for c in ("su", "lo")}
    frac_est = {c: float(np.mean([e is not None and e["estable"] for e in v])) for c, v in est.items()}
    c1 = no_inferior(C["vida_su-0.9lo"], 0.0)
    c2 = bool(C["anticipacion_su-lo"]["ic95"][0] > -M["anticipacion"])
    c3 = bool(frac_est["su"] >= crit["estabilidad_fraccion_minima"])
    val = _hecho(f"{prefijo}_validez")
    valida = bool(val and val["prueba_valida"])
    sueno = {k: float(np.mean([r[k] for r in su])) for k in
             ("suenos", "repasos", "pasos_dormido", "fraccion_dormido", "repasos_por_evento", "energia_sueno",
              "asambleas", "contextos_abiertos")}
    sueno["energia_sueno_por_paso"] = float(np.mean([r["energia_sueno"] / max(r["vida"], 1) for r in su]))
    out = {"semillas": [semillas[0], semillas[-1], len(semillas)], "sueno": crit["diseno"]["sueno"],
           "tabla": tabla(semillas, prefijo, ("su", "lo")), "comparaciones": C, "reaprendizaje_por_tipo": reap,
           "fraccion_estable": frac_est, "costo_del_sueno": sueno,
           "criterios": {"1_vida_no_inferior": c1, "2_anticipacion_no_inferior": c2, "3_estabilidad": c3},
           "prueba_valida": valida,
           "pasa_al_default": bool(valida and c1 and c2 and c3)}
    _guardar(f"{prefijo}_veredicto", out)
    print(json.dumps({k: out[k] for k in ("criterios", "prueba_valida", "pasa_al_default", "fraccion_estable",
                                          "costo_del_sueno")}, indent=1, default=float))
    return out
def veredicto_se(prefijo=PREFIJO):
    """Etapa 5, décima prueba (criterios_necesidad_se.json): los criterios de veredicto_sn con el
    candidato se, y la causa de la pérdida de vida de la regla 8 de 2.5, con el libro de energía."""
    out = veredicto_sn(prefijo, cand="se")
    if out is None:
        return None
    crit = json.loads(CRITERIOS.read_text())
    semillas = crit["semillas_medicion"]
    se = [_hecho(f"{prefijo}_se_s{s_}") for s_ in semillas]
    vm = [_hecho(f"{prefijo}_vm_s{s_}") for s_ in semillas]
    for r in se + vm:
        F = r["flujos"]
        r["_gasto_por_paso"] = F["gasto"] / max(r["vida"], 1)
        r["_penalidad_por_paso"] = F["penalidad"] / max(r["vida"], 1)
        r["_ingreso_por_paso"] = F["ingreso"] / max(r["vida"], 1)
        r["_e_sueno_sonda_por_paso"] = (r.get("energia_sueno", 0.0) + r.get("energia_sonda", 0.0)) / max(r["vida"], 1)
    L = {k: comparar(se, vm, k) for k in ("_gasto_por_paso", "_penalidad_por_paso", "_ingreso_por_paso",
                                          "_e_sueno_sonda_por_paso")}
    c1, c2 = out["criterios"]["1_vida_no_inferior"], out["criterios"]["2_anticipacion_no_inferior"]
    causa = None if c1 else ("vive menos porque aprende peor" if not c2 else "vive menos por energía")
    out["libro_de_energia"] = L
    out["causas_de_muerte"] = {c: dict(zip(*np.unique([r["causa"] for r in R if r["murio"]], return_counts=True)))
                               for c, R in (("se", se), ("vm", vm))}
    out["causa_de_la_perdida_de_vida"] = causa
    _guardar(f"{prefijo}_veredicto", out)
    print(json.dumps({"causa_de_la_perdida_de_vida": causa,
                      "libro": {k: [v["media"], v["ic95"]] for k, v in L.items()}}, indent=1, default=float))
    return out


def veredicto_sn(prefijo=PREFIJO, cand="sn"):
    """Etapa 5, novena prueba (criterios_necesidad_sn.json), parte del mundo, por la regla 8 de 2.5:
    el sueño por necesidad no empeora W4 contra el default vigente (vm). (1) Vida no inferior: IC 95 %
    de sn - 0.9 vm > 0 y McNemar no significativo a favor de vm; (2) anticipación no inferior: IC de
    sn - vm > -0.03. Descriptivo: cuánto duerme, sondas, fidelidad, balance, energía y estabilidad."""
    crit = json.loads(CRITERIOS.read_text())
    semillas = crit["semillas_medicion"]
    M = crit["margenes"]
    R = {c: [_hecho(f"{prefijo}_{c}_s{s_}") for s_ in semillas] for c in (cand, "vm")}
    faltan = {c: sum(r is None for r in v) for c, v in R.items() if any(r is None for r in v)}
    if faltan:
        print("faltan vidas:", faltan)
        return None
    sn, vm = R[cand], R["vm"]
    C = {f"vida_{cand}-0.9vm": comparar(sn, vm, factor=1 - M["vida"]), f"vida_{cand}-vm": comparar(sn, vm),
         f"anticipacion_{cand}-vm": comparar(sn, vm, "pred_real_acierto"),
         f"balance_{cand}-vm": comparar(sn, vm, "balance_por_paso"),
         f"energia_aprender_{cand}-vm": comparar(sn, vm, "energia_aprender_por_paso")}
    for tp in ("vuelve", "nueva"):
        par = [(x, y) for x, y in zip(sn, vm) if (x.get("acierto_por_tipo") or {}).get(tp) is not None
               and (y.get("acierto_por_tipo") or {}).get(tp) is not None]
        if len(par) > 2:
            C[f"anticipacion_{tp}_{cand}-vm"] = comparar([{**x, "t": x["acierto_por_tipo"][tp]} for x, _ in par],
                                                     [{**y, "t": y["acierto_por_tipo"][tp]} for _, y in par], "t")
    reap = {c: {tp: _reap(R[c], tp) for tp in ("vuelve", "nueva")} for c in (cand, "vm")}
    est = {c: [estabilidad(r) for r in R[c]] for c in (cand, "vm")}
    frac_est = {c: float(np.mean([e is not None and e["estable"] for e in v])) for c, v in est.items()}
    c1 = no_inferior(C[f"vida_{cand}-0.9vm"], 0.0)
    c2 = bool(C[f"anticipacion_{cand}-vm"]["ic95"][0] > -M["anticipacion"])
    su = [r["sueno_resumen"] for r in sn]
    sueno = {k: float(np.mean([r[k] for r in sn])) for k in
             ("suenos", "repasos", "pasos_dormido", "fraccion_dormido", "sondas", "alarmas", "energia_sueno",
              "energia_sonda", "asambleas", "contextos_abiertos")}
    sueno["energia_sueno_por_paso"] = float(np.mean([r["energia_sueno"] / max(r["vida"], 1) for r in sn]))
    sueno["energia_sonda_por_paso"] = float(np.mean([r["energia_sonda"] / max(r["vida"], 1) for r in sn]))
    sueno["vidas_que_duermen"] = int(sum(r["suenos"] > 0 for r in sn))
    sueno["vidas_fieles_al_final"] = int(sum(bool(x["fiel"]) for x in su))
    b = [x["brecha_fidelidad"] for x in su if x["brecha_fidelidad"] is not None]
    sueno["brecha_fidelidad"] = [float(np.mean(b)), float(np.percentile(b, 10)), float(np.percentile(b, 90))] if b else None
    sueno["habituaciones"] = float(np.mean([x["habituaciones"] for x in su]))
    sueno["cambio_sinaptico_por_muestra"] = float(np.mean([x["cambio_sinaptico_por_muestra"] for x in su]))
    out = {"semillas": [semillas[0], semillas[-1], len(semillas)], "sueno": crit["diseno"]["sueno"],
           "tabla": tabla(semillas, prefijo, (cand, "vm")), "comparaciones": C, "reaprendizaje_por_tipo": reap,
           "fraccion_estable": frac_est, "costo_del_sueno": sueno,
           "criterios": {"1_vida_no_inferior": c1, "2_anticipacion_no_inferior": c2},
           "w4_no_empeora": bool(c1 and c2)}
    _guardar(f"{prefijo}_veredicto", out)
    print(json.dumps({k: out[k] for k in ("criterios", "w4_no_empeora", "fraccion_estable", "costo_del_sueno")},
                     indent=1, default=float))
    return out


# ------------------------------------------------------------------ auditoría del balance (README)
def _balance_reconstruido(r: dict, costo_error: float) -> dict:
    """El balance de una vida guardada antes del libro de energía, reconstruido con lo que guarda el
    JSON. La penalidad se estima como apuestas erradas x costo_error (una cota superior: el mundo
    cobra min(costo, E)); el daño de las amenazas no está en el JSON. «neto_E» sale del contenido
    final: (E_final - E0 - subsidio) / vida, con E_final 0 si murió y la última E guardada si no; ese
    incluye el daño, el recorte al techo y lo que se pierde al morir."""
    T = max(r["vida"], 1)
    n, ok = r["apuestas"]["real"]
    pen = (n - ok) * costo_error
    E_f = 0.0 if r["murio"] else r["serie_E_cada_100"][-1]
    s = r.get("serie_E_cada_100") or []
    Nc = 4000
    post = None
    if len(s) >= Nc // 100 and r["vida"] > Nc:
        post = (E_f - s[Nc // 100 - 1]) / (r["vida"] - Nc)
    return {"viejo": r["balance_por_paso"] if r.get("balance_def") != "neto" else r["balance_sin_penalidad_por_paso"],
            "con_penalidad": (r["ingreso_apuestas"] - r["energia_total"] - pen) / T,
            "penalidad": pen / T, "neto_E": (E_f - 0.6 - r["racion"]) / T, "destete_E": post,
            "spk_percibir": r.get("spk_percibir", 0.0) * 1e-6 / T,
            "aprender": r["energia_aprender_por_paso"], "ingreso": r["ingreso_apuestas"] / T,
            "_dE": E_f - 0.6 - r["racion"] - (r["ingreso_apuestas"] - r["energia_total"] - pen),
            "_T": T}


AUDITORIA = {   # carpeta, prefijo, semillas, costo de la apuesta errada, condiciones y pares
    "W2, necesidad 6": ("necesidad_6", "n6", (610, 881), 0.0, ("pc", "b", "c", "d_pc"),
                        (("pc", "c"), ("pc", "d_pc"), ("pc", "b"))),
    "W4, 6.10": ("necesidad_e5d", "ne5d", (1154, 1425), 0.04, ("pc", "hl", "d_pc", "c"),
                 (("pc", "c"), ("pc", "d_pc"), ("hl", "pc"))),
    "W4, 6.12": ("necesidad_lo", "nlo", (1426, 1697), 0.04, ("lo", "pc", "d_lo", "c"),
                 (("lo", "pc"), ("lo", "c"), ("lo", "d_lo"))),
    "W4, 6.14": ("necesidad_vm", "nvm", (1970, 2241), 0.04, ("vm", "lo"), (("vm", "lo"),)),
}


def auditar_balance(pilotos=("lo", "pc"), semillas_piloto=tuple(range(100, 120))):
    """README, auditoría del balance. Para cada prueba medida con el balance anterior: la media de
    las tasas por vida y la tasa global (suma de energía sobre suma de pasos), sin y con la penalidad,
    el neto que dice el contenido final y la descomposición de las diferencias pareadas. Con las
    vidas piloto del diagnóstico de saturación (libro exacto), el error de la reconstrucción."""
    from scipy import stats
    out = {"pruebas": {}}

    def ic(x):
        x = np.asarray(x, float)
        m = float(x.mean())
        h = float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
        return {"media": m, "ic95": [m - h, m + h]}
    for nombre, (car, pref, (a, b), costo, conds, pares) in AUDITORIA.items():
        car_ = RAIZ / "results" / "mundo" / car
        R = {c: [_leer(car_, f"{pref}_{c}_s{s_}") for s_ in range(a, b + 1)] for c in conds}
        if any(r is None for v in R.values() for r in v):
            continue
        B = {c: [_balance_reconstruido(r, costo) for r in v] for c, v in R.items()}
        filas = {}
        for c, v in B.items():
            T = np.array([x["_T"] for x in v], float)
            vivos = np.array([not r["murio"] for r in R[c]])
            fila = {"n": len(v), "mueren": int((~vivos).sum()), "vida_media": float(T.mean())}
            for k in ("viejo", "con_penalidad", "penalidad", "neto_E"):
                x = np.array([y[k] for y in v], float)
                fila[k] = {"media_por_vida": float(x.mean()), "global": float((x * T).sum() / T.sum())}
            dd = [y["destete_E"] for y in v if y["destete_E"] is not None]
            Tp = [y["_T"] - 4000 for y in v if y["destete_E"] is not None]
            fila["destete_E"] = {"media_por_vida": float(np.mean(dd)) if dd else None,
                                 "global": float(np.dot(dd, Tp) / np.sum(Tp)) if dd else None, "n": len(dd)}
            fila["viejo_muertos"] = float(np.mean([y["viejo"] for y, m_ in zip(v, ~vivos) if m_])) if (~vivos).any() else None
            fila["residuo_por_paso"] = float(np.mean([y["_dE"] / y["_T"] for y in v]))
            filas[c] = fila
        comps = {}
        for x, y in pares:
            comps[f"{x}-{y}"] = {k: ic([p[k] - q[k] for p, q in zip(B[x], B[y])])
                                 for k in ("viejo", "con_penalidad", "neto_E", "ingreso", "spk_percibir",
                                           "aprender", "penalidad")}
        out["pruebas"][nombre] = {"carpeta": car, "semillas": [a, b], "costo_error_apuesta": costo,
                                  "condiciones": filas, "comparaciones": comps}
    # vidas piloto con el libro exacto (diagnóstico de saturación): reconstrucción contra libro
    P = {c: [_hecho(f"{PREFIJO}_sat_{c}_s{s_}") for s_ in semillas_piloto] for c in pilotos}
    if all(r is not None for v in P.values() for r in v):
        ex = {}
        for c, v in P.items():
            T = np.array([r["vida"] for r in v], float)
            F = {k: np.array([r["flujos"][k] for r in v]) for k in v[0]["flujos"]}
            rec = np.array([_balance_reconstruido(r, 0.04)["con_penalidad"] for r in v])
            neto = np.array([r["balance_por_paso"] for r in v])
            dest = [(r["balance_destete_por_paso"], r["pasos_destete"]) for r in v if r["balance_destete_por_paso"] is not None]
            destn = [(r["balance_neto_destete_por_paso"], r["pasos_destete"]) for r in v if r["balance_neto_destete_por_paso"] is not None]
            ex[c] = {"n": len(v), "mueren": int(sum(r["murio"] for r in v)), "vida_media": float(T.mean()),
                     "flujos_por_paso_global": {k: float(F[k].sum() / T.sum()) for k in F},
                     "balance_sin_penalidad": {"media_por_vida": float(np.mean([r["balance_sin_penalidad_por_paso"] for r in v]))},
                     "balance_neto": {"media_por_vida": float(neto.mean()), "global": float((neto * T).sum() / T.sum())},
                     "balance_total": {"media_por_vida": float(np.mean([r["balance_total_por_paso"] for r in v]))},
                     "balance_total_destete": {"media_por_vida": float(np.mean([x for x, _ in dest])),
                                               "global": float(sum(x * n for x, n in dest) / sum(n for _, n in dest))},
                     "balance_neto_destete": {"media_por_vida": float(np.mean([x for x, _ in destn])),
                                              "global": float(sum(x * n for x, n in destn) / sum(n for _, n in destn))},
                     "reconstruccion_menos_libro_por_paso": float(np.mean(rec - neto)),
                     "reconstruccion_menos_libro_max_abs": float(np.max(np.abs(rec - neto)))}
        out["pilotos_libro_exacto"] = ex
    _guardar("auditoria_balance", out)
    return out


def diag_saturacion(cond: str, semilla: int, d: dict | None = None) -> dict:
    """README, saturación de las ocultas (8.1): una vida con el libro de energía y, por ventana de
    VENTANA_ACTIVIDAD pasos, (1) la norma RMS de la señal que baja a cada oculta en los eventos de
    aprendizaje, u_l = Y_l d_{l+1}, y la de la salida d_L; (2) entre las ocultas saturadas o apagadas
    (media de la ventana > 0.95 o < 0.01), la fracción congelada (no cambia de estado, h > 0.5 o
    h <= 0.5, en toda la ventana), la que conmuta con la entrada (cambia de estado al menos una vez)
    y la que nunca sale de la banda saturada. No cambia la regla ni la vida."""
    d = d or diseno()
    st = {"ventanas": []}
    acc = {}

    def nuevo(n):
        return {"suma": np.zeros(n), "mn": np.full(n, np.inf), "mx": np.full(n, -np.inf),
                "estado0": None, "cambia": np.zeros(n, bool), "n": 0,
                "rms_u": {}, "rms_d": {}, "rms_dL": [], "clip": {}}

    def instalar(red):
        orig = red.deltas
        sizes = red.sizes

        def deltas(e, target, mode=None):
            dd = orig(e, target, mode)
            a = acc["v"]
            a["rms_dL"].append(float(np.sqrt(np.mean(dd[red.L].astype(np.float64) ** 2))))
            for l in range(red.L - 1, 0, -1):
                u = red.Y[l].astype(np.float64) @ dd[l + 1].astype(np.float64)
                a["rms_u"].setdefault(l, []).append(float(np.sqrt(np.mean(u ** 2))))
                a["rms_d"].setdefault(l, []).append(float(np.sqrt(np.mean(dd[l].astype(np.float64) ** 2))))
                p = red.pb + red.amp * red.gain * (1 - e[l].astype(np.float64)) * u
                a["clip"].setdefault(l, []).append(float(np.mean((p <= 0.0) | (p >= 1.0))))
            return dd
        red.deltas = deltas
        acc["sizes"] = sizes

    def obs(t, ag, m):
        red = ag.red
        if not isinstance(red, CerebroTasas):
            return
        if "v" not in acc:
            acc["v"] = nuevo(len(red.h))
            instalar(red.red)
        a = acc["v"]
        h = red.h
        a["suma"] += h
        np.minimum(a["mn"], h, out=a["mn"])
        np.maximum(a["mx"], h, out=a["mx"])
        est = h > 0.5
        if a["estado0"] is None:
            a["estado0"] = est.copy()
        else:
            a["cambia"] |= est != a["estado0"]
        a["n"] += 1
        if t % VENTANA_ACTIVIDAD == 0:
            hm = a["suma"] / a["n"]
            alto, bajo = hm > 0.95, hm < 0.01
            sat = alto | bajo
            banda = (alto & (a["mn"] > 0.95)) | (bajo & (a["mx"] < 0.01))
            n1 = acc["sizes"][1]
            w = {"t": t, "saturadas": float(sat.mean()), "n_saturadas": int(sat.sum()),
                 "saturadas_capa": [float(sat[:n1].mean()), float(sat[n1:].mean())],
                 "altas": int(alto.sum()), "bajas": int(bajo.sum()),
                 "congeladas": int((sat & ~a["cambia"]).sum()), "conmutan": int((sat & a["cambia"]).sum()),
                 "en_banda": int(banda.sum()),
                 "no_saturadas_conmutan": float((~sat & a["cambia"]).mean()),
                 "eventos": len(a["rms_dL"]),
                 "rms_salida": float(np.mean(a["rms_dL"])) if a["rms_dL"] else None,
                 "rms_u": {str(l): float(np.mean(v)) for l, v in a["rms_u"].items()},
                 "rms_d": {str(l): float(np.mean(v)) for l, v in a["rms_d"].items()},
                 "recorte_p": {str(l): float(np.mean(v)) for l, v in a["clip"].items()}}
            st["ventanas"].append(w)
            acc["v"] = nuevo(len(h))
    r = vida(cond, semilla, d, observador=obs)
    r["saturacion"] = st
    return r


def resumen_saturacion(conds=("lo", "pc"), semillas=tuple(range(100, 120))):
    """Resumen del diagnóstico de saturación por condición y por ventana (media entre vidas vivas
    en esa ventana) y pareado por vida en la última ventana común."""
    out = {}
    for c in conds:
        R = [_hecho(f"{PREFIJO}_sat_{c}_s{s_}") for s_ in semillas]
        R = [r for r in R if r is not None]
        por_t = {}
        for r in R:
            for w in r["saturacion"]["ventanas"]:
                por_t.setdefault(w["t"], []).append(w)
        filas = []
        for t in sorted(por_t):
            W = por_t[t]
            ns = sum(w["n_saturadas"] for w in W)
            filas.append({"t": t, "vidas": len(W), "saturadas": float(np.mean([w["saturadas"] for w in W])),
                          "saturadas_capa1": float(np.mean([w["saturadas_capa"][0] for w in W])),
                          "saturadas_capa2": float(np.mean([w["saturadas_capa"][1] for w in W])),
                          "fraccion_congeladas": (sum(w["congeladas"] for w in W) / ns) if ns else None,
                          "fraccion_conmutan": (sum(w["conmutan"] for w in W) / ns) if ns else None,
                          "fraccion_en_banda": (sum(w["en_banda"] for w in W) / ns) if ns else None,
                          "fraccion_altas": (sum(w["altas"] for w in W) / ns) if ns else None,
                          "eventos": float(np.mean([w["eventos"] for w in W])),
                          "rms_salida": float(np.nanmean([w["rms_salida"] or np.nan for w in W])),
                          "rms_u_capa2": float(np.nanmean([w["rms_u"].get("2", np.nan) for w in W])),
                          "rms_u_capa1": float(np.nanmean([w["rms_u"].get("1", np.nan) for w in W])),
                          "rms_d_capa2": float(np.nanmean([w["rms_d"].get("2", np.nan) for w in W])),
                          "rms_d_capa1": float(np.nanmean([w["rms_d"].get("1", np.nan) for w in W])),
                          "recorte_p_capa2": float(np.nanmean([w["recorte_p"].get("2", np.nan) for w in W])),
                          "recorte_p_capa1": float(np.nanmean([w["recorte_p"].get("1", np.nan) for w in W]))})
        out[c] = {"n": len(R), "vida_media": float(np.mean([r["vida"] for r in R])) if R else None,
                  "anticipacion": float(np.mean([r["pred_real_acierto"] for r in R])) if R else None,
                  "por_ventana": filas}
    _guardar(f"{PREFIJO}_saturacion_resumen", out)
    return out


# ------------------------------------------------------------------ etapa 4 con la salida en log-odds
def veredicto_e5f(prefijo=PREFIJO):
    """Chequeo del criterio 3 de la etapa 4 con la salida en log-odds en W4
    (criterios_necesidad_e5f.json): lo contra lo_siempre, energía de aprender menor, vida y
    anticipación no inferiores y estabilidad; balance con la fórmula auditada (descriptivo)."""
    crit = json.loads(CRITERIOS.read_text())
    semillas = crit["semillas_medicion"]
    M = crit["margenes"]
    E4 = crit["estabilidad"]
    gp, ct = crit["principal"], crit["control"]
    R = {c: [_hecho(f"{prefijo}_{c}_s{s_}") for s_ in semillas] for c in (gp, ct)}
    faltan = {c: sum(r is None for r in v) for c, v in R.items() if any(r is None for r in v)}
    if faltan:
        print("faltan vidas:", faltan)
        return None
    A, B = R[gp], R[ct]
    C = {"energia_aprender": comparar(A, B, "energia_aprender_por_paso"),
         "vida_0.9": comparar(A, B, factor=1 - M["vida"]), "vida": comparar(A, B),
         "anticipacion": comparar(A, B, "pred_real_acierto"),
         "balance_neto": comparar(A, B, "balance_por_paso"),
         "balance_sin_penalidad": comparar(A, B, "balance_sin_penalidad_por_paso"),
         "balance_total": comparar(A, B, "balance_total_por_paso")}
    par = [(x, y) for x, y in zip(A, B) if x["balance_destete_por_paso"] is not None
           and y["balance_destete_por_paso"] is not None]
    C["balance_destete"] = comparar([x for x, _ in par], [y for _, y in par], "balance_destete_por_paso")
    for k in range(3):
        pr = [(x, y) for x, y in zip(A, B) if not (np.isnan(x["pred_real_acierto_tercios"][k])
                                                   or np.isnan(y["pred_real_acierto_tercios"][k]))]
        C[f"anticipacion_tercio{k + 1}"] = comparar([{**x, "t": x["pred_real_acierto_tercios"][k]} for x, _ in pr],
                                                    [{**y, "t": y["pred_real_acierto_tercios"][k]} for _, y in pr], "t")
    for tp in ("vuelve", "nueva"):
        pr = [(x, y) for x, y in zip(A, B) if (x.get("acierto_por_tipo") or {}).get(tp) is not None
              and (y.get("acierto_por_tipo") or {}).get(tp) is not None]
        if len(pr) > 2:
            C[f"anticipacion_{tp}"] = comparar([{**x, "t": x["acierto_por_tipo"][tp]} for x, _ in pr],
                                               [{**y, "t": y["acierto_por_tipo"][tp]} for _, y in pr], "t")
    est = {c: [estabilidad(r, tuple(E4["banda"]), E4["saturadas_max"]) for r in R[c]] for c in (gp, ct)}
    frac = {c: float(np.mean([e is not None and e["estable"] for e in v])) for c, v in est.items()}
    c1 = bool(C["energia_aprender"]["ic95"][1] < 0)
    c2 = no_inferior(C["vida_0.9"], 0.0)
    c3 = no_inferior(C["anticipacion"], M["anticipacion"])
    c4 = bool(frac[gp] >= E4["fraccion_vidas"])

    def glob(L, k, T="vida"):
        x = [(r[k], r[T] if T == "vida" else r[T]) for r in L if r[k] is not None]
        return float(sum(a * n for a, n in x) / sum(n for _, n in x))
    desc = {}
    for c, L in R.items():
        desc[c] = {"vida_media": float(np.mean([r["vida"] for r in L])),
                   "llegan": int(sum(not r["murio"] for r in L)),
                   "anticipacion": float(np.mean([r["pred_real_acierto"] for r in L])),
                   "energia_aprender_por_paso": float(np.mean([r["energia_aprender_por_paso"] for r in L])),
                   "compuerta_media": float(np.mean([r["compuerta_media"] for r in L])),
                   "necesidad_media": float(np.mean([r["necesidad_media"] for r in L])),
                   "modo_aprender_media": float(np.mean([r["modo_aprender_media"] for r in L])),
                   "eventos_por_paso": float(np.mean([r["eventos"] / max(r["vida"], 1) for r in L])),
                   "spk_percibir_por_paso": float(np.mean([r["spk_percibir"] / max(r["vida"], 1) for r in L])),
                   "balance_neto": {"media_por_vida": float(np.mean([r["balance_por_paso"] for r in L])),
                                    "global": glob(L, "balance_por_paso")},
                   "balance_sin_penalidad_media": float(np.mean([r["balance_sin_penalidad_por_paso"] for r in L])),
                   "balance_destete": {"media_por_vida": float(np.mean([r["balance_destete_por_paso"] for r in L
                                                                        if r["balance_destete_por_paso"] is not None])),
                                       "global": glob(L, "balance_destete_por_paso", "pasos_destete")},
                   "flujos_por_paso_global": {k: float(sum(r["flujos"][k] for r in L) / sum(r["vida"] for r in L))
                                              for k in L[0]["flujos"]},
                   "saturadas_ultima_media": float(np.nanmean([e["saturadas_ultima"] for e in est[c] if e and
                                                               e["saturadas_ultima"] is not None])),
                   "fraccion_estable": frac[c]}
    reap = {c: {tp: _reap(R[c], tp) for tp in ("vuelve", "nueva")} for c in (gp, ct)}
    out = {"semillas": [semillas[0], semillas[-1], len(semillas)], "tabla": desc, "comparaciones": C,
           "reaprendizaje_por_tipo": reap,
           "ahorro_energia_aprender": 1 - desc[gp]["energia_aprender_por_paso"] / desc[ct]["energia_aprender_por_paso"],
           "criterios": {"1_menos_energia": c1, "2_vida_no_inferior": c2, "3_anticipacion_no_inferior": c3,
                         "4_estabilidad": c4},
           "criterio_3_etapa_4_se_sostiene": bool(c1 and c2 and c3 and c4)}
    _guardar(f"{prefijo}_veredicto", out)
    print(json.dumps({k: out[k] for k in ("criterios", "criterio_3_etapa_4_se_sostiene", "ahorro_energia_aprender")},
                     indent=1))
    return out


def validar_w3(semillas=tuple(range(100, 120))):
    """Etapa 5, tercera prueba: validez de W3 (criterios_etapa5_3.json, mundo_w3). Se prueban los
    candidatos en orden y se fija el primero en que el aprendiz con una tabla por estación (e_ctx)
    vive claramente más que el de una sola tabla (e)."""
    c3 = json.loads((RAIZ / "results" / "externo" / "criterios_etapa5_3.json").read_text())
    n6 = json.loads((RAIZ / "results" / "mundo" / "criterios_necesidad_6.json").read_text())
    regla = c3["mundo_w3"]["validacion"]
    ctl = c3.get("enmienda_2", {}).get("control")       # el control con la velocidad y el costo del cerebro
    pref = f"{PREFIJO}v2" if ctl else f"{PREFIJO}v"
    out = {"candidatos": [], "control": ctl}
    elegido = None
    for cand in c3["mundo_w3"]["candidatos"]:
        d = json.loads(json.dumps(n6["diseno"]))
        d["mundo"] = dict(cand["mundo"])
        if ctl:
            d["mundo"]["basal"] = ctl["basal"]
            d["eta_tabla_control"] = ctl["eta_pred"]
        R = {}
        for cond in ("e", "e_ctx"):
            R[cond] = []
            for s_ in semillas:
                nom = f"{pref}_{cand['nombre']}_{cond}_s{s_}"
                r = _hecho(nom)
                if r is None:
                    r = vida(cond, s_, d)
                    _guardar(nom, r)
                R[cond].append(r)
        cmp_ = comparar(R["e_ctx"], R["e"])
        vida_e = float(np.mean([r["vida"] for r in R["e"]]))
        pasa = bool(cmp_["ic95"][0] > 0 and cmp_["media"] >= 0.10 * vida_e)
        fila = {"nombre": cand["nombre"], "mundo": cand["mundo"], "vida_e": vida_e,
                "vida_e_ctx": float(np.mean([r["vida"] for r in R["e_ctx"]])),
                "anticipacion_e": float(np.mean([r["pred_real_acierto"] for r in R["e"]])),
                "anticipacion_e_ctx": float(np.mean([r["pred_real_acierto"] for r in R["e_ctx"]])),
                "cambios_por_vida": float(np.mean([len(r["cambios_t"]) for r in R["e"]])),
                "e_ctx_menos_e": cmp_, "pasa": pasa}
        out["candidatos"].append(fila)
        print(json.dumps({k: v for k, v in fila.items() if k != "mundo"}, default=float), flush=True)
        if pasa:
            elegido = cand
            break
    out["elegido"] = elegido["nombre"] if elegido else None
    _guardar(f"{PREFIJO}_validez_w3", out)
    return out


def validar_w4(criterios="criterios_etapa5_4.json", ajuste=None):
    """Etapa 5, cuarta prueba: validación de W4 antes de cualquier vida del cerebro. Dosis y
    respuesta con oráculos de acierto controlado y memoria con la velocidad y el costo del cerebro
    (criterios_etapa5_4.json, mundo_w4.validacion)."""
    c4 = json.loads((RAIZ / "results" / "externo" / criterios).read_text())
    W = c4["mundo_w4"]
    V = W["validacion"]
    semillas = V["semillas"] if ajuste is None else ajuste["semillas"]
    mundo = dict(W["mundo"], **({} if ajuste is None else ajuste.get("mundo", {})))
    n6 = json.loads((RAIZ / "results" / "mundo" / "criterios_necesidad_6.json").read_text())
    d = json.loads(json.dumps(n6["diseno"]))
    d["mundo"] = dict(mundo, basal=1.84e-3)
    d["eta_tabla_control"] = 0.02
    pref = f"{PREFIJO}v" + ("" if ajuste is None else ajuste["nombre"])
    niveles = V["dosis_y_respuesta"]["niveles"]
    conds = [f"or_{a:g}" for a in niveles] + ["e", "e_ctx"]
    R = {}
    for c in conds:
        R[c] = []
        for s_ in semillas:
            nom = f"{pref}_{c}_s{s_}"
            r = _hecho(nom)
            if r is None:
                r = vida(c, s_, d)
                _guardar(nom, r)
                print(nom, r["vida"], "pred %.3f" % r["pred_real_acierto"], "cpu %.0f" % r["cpu_s"], flush=True)
            R[c].append(r)
    out = {"semillas": [semillas[0], semillas[-1], len(semillas)], "mundo": mundo, "niveles": {}, "vecinos": {}}
    for a in niveles:
        c = f"or_{a:g}"
        out["niveles"][c] = {"vida": float(np.mean([r["vida"] for r in R[c]])),
                             "anticipacion": float(np.mean([r["pred_real_acierto"] for r in R[c]])),
                             "llegan": int(sum(not r["murio"] for r in R[c]))}
    medias = [out["niveles"][f"or_{a:g}"]["vida"] for a in niveles]
    monotona = all(x < y for x, y in zip(medias, medias[1:]))
    vec_ok = True
    for a, b_ in zip(niveles, niveles[1:]):
        cm = comparar(R[f"or_{b_:g}"], R[f"or_{a:g}"])
        out["vecinos"][f"or_{b_:g}-or_{a:g}"] = cm
        vec_ok = vec_ok and cm["ic95"][0] > 0
    cm = comparar(R["e_ctx"], R["e"])
    ve = float(np.mean([r["vida"] for r in R["e"]]))
    mem_ok = bool(cm["ic95"][0] > 0 and cm["media"] >= 0.10 * ve)
    out["memoria"] = {"vida_e": ve, "vida_e_ctx": float(np.mean([r["vida"] for r in R["e_ctx"]])),
                      "anticipacion_e": float(np.mean([r["pred_real_acierto"] for r in R["e"]])),
                      "anticipacion_e_ctx": float(np.mean([r["pred_real_acierto"] for r in R["e_ctx"]])),
                      "e_ctx_menos_e": cm}
    out["dosis_monotona"] = bool(monotona)
    out["vecinos_ic_positivo"] = bool(vec_ok)
    out["memoria_paga"] = mem_ok
    out["pasa"] = bool(monotona and vec_ok and mem_ok)
    _guardar(f"{pref}_validez_w4", out)
    print(json.dumps({k: out[k] for k in ("niveles", "dosis_monotona", "vecinos_ic_positivo", "memoria_paga", "pasa")},
                     indent=1, default=float))
    return out


def validar_w5(criterios="criterios_etapa5_5.json", ajuste=None):
    """Etapa 5, quinta prueba: validación de W5 antes de medir la proyección. (1) Que el default
    olvide: al volver una estación, su caída y su reaprendizaje se parecen a los de reglas nuevas.
    (2) Que recordar pague: la tabla que recuerda vive claramente más que la que olvida, con la
    velocidad y el costo del cerebro."""
    c5 = json.loads((RAIZ / "results" / "externo" / criterios).read_text())
    W = c5["mundo_w5"]
    V = W["validacion"]
    semillas = V["semillas"] if ajuste is None else ajuste["semillas"]
    n6 = json.loads((RAIZ / "results" / "mundo" / "criterios_necesidad_6.json").read_text())
    base = json.loads(json.dumps(n6["diseno"]))
    base["mundo"] = dict(W["mundo"], **({} if ajuste is None else ajuste.get("mundo", {})))
    pref = f"{PREFIJO}v" + ("" if ajuste is None else ajuste["nombre"])
    ctl = json.loads(json.dumps(base))
    ctl["mundo"]["basal"] = V["control"]["basal"]
    ctl["eta_tabla_control"] = V["control"]["eta_pred"]
    R = {}
    for c, d in (("pc", base), ("e", ctl), ("e_olv", ctl)):
        R[c] = []
        for s_ in semillas:
            nom = f"{pref}_{c}_s{s_}"
            r = _hecho(nom)
            if r is None:
                r = vida(c, s_, d)
                _guardar(nom, r)
                print(nom, r["vida"], "pred %.3f" % r["pred_real_acierto"], "cpu %.0f" % r["cpu_s"], flush=True)
            R[c].append(r)
    # (1) el default olvida: caída media por vida en cambios que vuelven y en cambios nuevos
    def caida(r, tp):
        v = [f["caida"] for f in r["reaprendizaje"] if f.get("tipo") == tp and f["caida"] is not None]
        return float(np.mean(v)) if v else None
    par = [(caida(r, "vuelve"), caida(r, "nueva")) for r in R["pc"]]
    par = [(a, b) for a, b in par if a is not None and b is not None]
    dlt = [a - b for a, b in par]
    from scipy import stats
    n = len(dlt)
    m_ = float(np.mean(dlt)) if n else float("nan")
    h = float(stats.t.ppf(0.975, n - 1) * np.std(dlt, ddof=1) / np.sqrt(n)) if n > 1 else float("inf")
    km = {tp: resumen_reaprendizaje("pc", semillas, pref, tp) for tp in ("vuelve", "nueva")}
    kv, kn = km["vuelve"]["mediana_km_pasos"], km["nueva"]["mediana_km_pasos"]
    olvida = bool(n > 1 and m_ + h < V["olvido"]["margen_caida"] and kv is not None and kn is not None
                  and kv >= V["olvido"]["fraccion_km"] * kn)
    # (2) recordar paga
    cm = comparar(R["e"], R["e_olv"])
    ve = float(np.mean([r["vida"] for r in R["e_olv"]]))
    paga = bool(cm["ic95"][0] > 0 and cm["media"] >= 0.10 * ve)
    out = {"semillas": [semillas[0], semillas[-1], len(semillas)], "mundo": base["mundo"],
           "olvido": {"vidas_con_los_dos_tipos": n, "caida_vuelve_menos_nueva": m_, "ic95": [m_ - h, m_ + h],
                      "caida_vuelve": float(np.mean([a for a, _ in par])) if par else None,
                      "caida_nueva": float(np.mean([b for _, b in par])) if par else None,
                      "km": km, "pasa": olvida},
           "memoria": {"vida_e": float(np.mean([r["vida"] for r in R["e"]])), "vida_e_olv": ve,
                       "anticipacion_e": float(np.mean([r["pred_real_acierto"] for r in R["e"]])),
                       "anticipacion_e_olv": float(np.mean([r["pred_real_acierto"] for r in R["e_olv"]])),
                       "e_menos_e_olv": cm, "pasa": paga},
           "vida_pc": float(np.mean([r["vida"] for r in R["pc"]])),
           "pasa": bool(olvida and paga)}
    _guardar(f"{pref}_validez_w5", out)
    print(json.dumps({"olvido": {k: v for k, v in out["olvido"].items() if k != "km"},
                      "km": {tp: (x["mediana_km_pasos"], x["cambios"]) for tp, x in km.items()},
                      "memoria": {k: v for k, v in out["memoria"].items() if k != "e_menos_e_olv"},
                      "e_menos_e_olv": [cm["media"], cm["ic95"]], "pasa": out["pasa"]}, indent=1, default=float))
    return out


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


def calibrar_compuerta(parametro: str, valores, cond: str, base: dict | None = None,
                       semillas=(100, 101, 102, 103, 104)):
    """Necesidad 3: elige el parámetro de una compuerta en las semillas piloto. Regla preinscrita:
    mayor vida media; dentro del 2 % de la mejor, mayor anticipación; después, menos energía de
    aprender por paso."""
    filas = []
    for v in valores:
        d = json.loads(json.dumps(base or diseno()))
        d[parametro] = v
        R = []
        for s_ in semillas:
            nom = f"{PREFIJO}p_{cond}_{parametro}{v:g}_s{s_}"
            r = _hecho(nom)
            if r is None:
                r = vida(cond, s_, d)
                _guardar(nom, r)
                print(nom, "vida", r["vida"], "anticipa %.2f" % r["pred_real_acierto"], flush=True)
            R.append(r)
        filas.append({"valor": v, "vida": float(np.mean([r["vida"] for r in R])),
                      "anticipacion": float(np.mean([r["pred_real_acierto"] for r in R])),
                      "energia_aprender": float(np.mean([r["energia_aprender_por_paso"] for r in R]))})
    mejor = max(f["vida"] for f in filas)
    cand = [f for f in filas if f["vida"] >= 0.98 * mejor]
    cand.sort(key=lambda f: (-f["anticipacion"], f["energia_aprender"]))
    return {"elegido": cand[0]["valor"], "filas": filas}


def calibrar_n5(valores, semillas=tuple(range(100, 120)), parametro="theta", cond="g3"):
    """Necesidad 5: elige el umbral de g3 en las semillas piloto, con b en las mismas semillas.
    Regla preinscrita (principio de prioridad, aprender primero): entre los valores cuya
    anticipación media no queda más de 0.015 (la mitad del margen) debajo de la de b y cuya vida
    media es al menos el 95 % de la de b, el de menor energía de aprender por paso; si ninguno
    cumple, el de mayor anticipación media."""
    d0 = diseno()
    Rb = []
    for s_ in semillas:
        nom = f"{PREFIJO}p_b_s{s_}"
        r = _hecho(nom)
        if r is None:
            r = vida("b", s_, d0)
            _guardar(nom, r)
            print(nom, "vida", r["vida"], "anticipa %.2f" % r["pred_real_acierto"], flush=True)
        Rb.append(r)
    fb = {"vida": float(np.mean([r["vida"] for r in Rb])),
          "anticipacion": float(np.mean([r["pred_real_acierto"] for r in Rb])),
          "energia_aprender": float(np.mean([r["energia_aprender_por_paso"] for r in Rb]))}
    filas = []
    for v in valores:
        d = json.loads(json.dumps(d0))
        d[parametro] = v
        R = []
        for s_ in semillas:
            nom = f"{PREFIJO}p_{cond}_{parametro}{v:g}_s{s_}"
            r = _hecho(nom)
            if r is None:
                r = vida(cond, s_, d)
                _guardar(nom, r)
                print(nom, "vida", r["vida"], "anticipa %.2f" % r["pred_real_acierto"], flush=True)
            R.append(r)
        filas.append({"valor": v, "vida": float(np.mean([r["vida"] for r in R])),
                      "anticipacion": float(np.mean([r["pred_real_acierto"] for r in R])),
                      "energia_aprender": float(np.mean([r["energia_aprender_por_paso"] for r in R])),
                      "compuerta": float(np.mean([r["compuerta_media"] for r in R])),
                      "modo_aprender": float(np.mean([r["modo_aprender_media"] for r in R]))})
    ok = [f for f in filas if f["anticipacion"] >= fb["anticipacion"] - 0.015 and f["vida"] >= 0.95 * fb["vida"]]
    elegido = (min(ok, key=lambda f: f["energia_aprender"]) if ok
               else max(filas, key=lambda f: f["anticipacion"]))["valor"]
    return {"elegido": elegido, "b": fb, "filas": filas, "cumplen": [f["valor"] for f in ok]}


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


def potencia(objetivo=0.8, n_max=80):
    """Número de semillas de necesidad 2 (preinscrito): la menor n con potencia >= objetivo para que
    el IC 95 % (t pareada) de la diferencia de vida a - d quede > 0, suponiendo el efecto y el desvío
    de las diferencias pareadas medidos en necesidad 1 (t no central). Se informa también a - c y
    a - b, y la potencia por remuestreo de las 10 diferencias observadas."""
    from scipy import stats
    d1 = RAIZ / "results" / "mundo" / "necesidad_1"
    R = {c: [json.loads((d1 / f"n1_{c}_s{s}.json").read_text())["vida"] for s in range(10)] for c in "abcd"}
    out = {}
    rng = np.random.default_rng(0)
    for x, y in (("a", "d"), ("a", "c"), ("a", "b")):
        dif = np.array(R[x], float) - np.array(R[y], float)
        delta, sd = float(dif.mean()), float(dif.std(ddof=1))
        filas = {}
        for n in range(10, n_max + 1):
            t = stats.t.ppf(0.975, n - 1)
            pw = float(stats.nct.sf(t, n - 1, delta * np.sqrt(n) / sd))
            muestras = rng.choice(dif, size=(4000, n))
            lo = muestras.mean(1) - stats.t.ppf(0.975, n - 1) * muestras.std(1, ddof=1) / np.sqrt(n)
            filas[n] = (pw, float((lo > 0).mean()))
        n_ok = next((n for n, (pw, _) in filas.items() if pw >= objetivo), None)
        out[f"{x}-{y}"] = {"delta": delta, "desvio": sd, "n_minimo_t_no_central": n_ok,
                           "potencia_en": {n: {"t_no_central": round(v[0], 3), "remuestreo": round(v[1], 3)}
                                           for n, v in filas.items() if n in (10, 20, 30, 32, 35, 40, 50, 60)}}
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


def main(argv):
    cmd = argv[0]
    if cmd == "vida":
        r = vida(argv[1], int(argv[2]))
        print(json.dumps({k: v for k, v in r.items() if k != "serie_E_cada_100"}, indent=1, default=float))
    elif cmd == "correr":
        correr(argv[1].split(","), _semillas(argv[2]), *(argv[3:4] or []))
    elif cmd == "resumen":
        print(json.dumps(tabla(_semillas(argv[1]), *(argv[2:3] or [])), indent=1))
    elif cmd == "veredicto":
        veredicto(*(argv[1:2] or []))
    elif cmd == "reaprender":
        # reaprender <cond,cond> <semillas>
        out = {c: resumen_reaprendizaje(c, _semillas(argv[2])) for c in argv[1].split(",")}
        _guardar(f"{PREFIJO}_reaprendizaje", out)
        print(json.dumps(out, indent=1))
    elif cmd == "potencia":
        print(json.dumps(potencia_n4() if EXP == "4" else potencia(), indent=1))
    elif cmd == "calibrar":
        # calibrar <parametro> <v1,v2,...> <condición>
        valores = [float(x) for x in argv[2].split(",")]
        r = (calibrar_n5(valores, parametro=argv[1], cond=argv[3]) if EXP == "5"
             else calibrar_compuerta(argv[1], valores, argv[3]))
        _guardar(f"{PREFIJO}_calibracion_{argv[1]}", r)
        print(json.dumps(r, indent=1))
    elif cmd == "calibrar_e5b":
        r = calibrar_e5b([float(x) for x in argv[1].split(",")])
        _guardar(f"{PREFIJO}_calibracion_tau", r)
        print(json.dumps(r, indent=1))
    elif cmd == "veredicto_e5b":
        veredicto_e5b()
    elif cmd == "calibrar_lo":
        r = calibrar_lo([float(x) for x in argv[1].split(",")])
        _guardar(f"{PREFIJO}_calibracion_eta", r)
        print(json.dumps(r, indent=1))
    elif cmd == "veredicto_lo":
        veredicto_lo()
    elif cmd == "validar_olvido_su":
        validar_olvido_su()
    elif cmd == "calibrar_su":
        calibrar_su()
    elif cmd == "veredicto_su":
        veredicto_su()
    elif cmd == "veredicto_sn":
        veredicto_sn()
    elif cmd == "veredicto_se":
        veredicto_se()
    elif cmd == "auditar_balance":
        r = auditar_balance()
        print(json.dumps(r, indent=1, default=float)[:20000])
    elif cmd == "saturacion":
        # saturacion <cond,cond> <semillas>: diagnóstico de saturación con el libro de energía
        d = diseno()
        for s_ in _semillas(argv[2]):
            for c in argv[1].split(","):
                nombre = f"{PREFIJO}_sat_{c}_s{s_}"
                if _hecho(nombre) is None:
                    r = diag_saturacion(c, s_, d)
                    _guardar(nombre, r)
                    print(nombre, "vida", r["vida"], "cpu %.0f s" % r["cpu_s"], flush=True)
    elif cmd == "resumen_saturacion":
        print(json.dumps(resumen_saturacion(), indent=1))
    elif cmd == "veredicto_e5f":
        veredicto_e5f()
    elif cmd == "calibrar_vm":
        r = calibrar_cond("vm", [float(x) for x in argv[1].split(",")])
        _guardar(f"{PREFIJO}_calibracion_eta", r)
        print(json.dumps(r, indent=1))
    elif cmd == "calibrar_ra":
        # calibrar_ra <k1,k2,...> <eta1,eta2,...>
        r = calibrar_ra([int(x) for x in argv[1].split(",")], [float(x) for x in argv[2].split(",")])
        _guardar(f"{PREFIJO}_calibracion", r)
        print(json.dumps(r, indent=1))
    elif cmd == "veredicto_ra":
        veredicto_ra()
    elif cmd == "piloto_rg":
        piloto_rg(argv[1].split(","))
    elif cmd == "veredicto_rg":
        veredicto_rg()
    elif cmd == "piloto_vel":
        piloto_vel(argv[1])
    elif cmd == "veredicto_vel":
        veredicto_vel()
    elif cmd == "veredicto_vm":
        veredicto_vm(balance=argv[1] if len(argv) > 1 else "libro")
    elif cmd == "validar_w3":
        validar_w3()
    elif cmd == "validar_w4":
        validar_w4()
    elif cmd == "validar_w5":
        validar_w5()
    elif cmd == "validar":
        print(json.dumps(validar(argv[1]), indent=1, default=float))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
