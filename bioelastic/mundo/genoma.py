"""Genoma: los impulsos y las reglas que se heredan. Nunca contiene pesos sinápticos.

Cada gen tiene un nombre, un valor por defecto (el "instinto de partida" que usan las fases 1 a 3),
un rango y una escala de mutación. El vector completo tiene <= 64 entradas.

Lo que se hereda:
  * recursos deseados: puntos de equilibrio y exponentes del impulso (Keramati y Gutkin 2014);
  * pesos de las señales internas: progreso de aprendizaje, amenaza innata, contacto social;
  * preparación (Garcia y Koelling 1966; Dunlap y Stephens 2014, PNAS): cuánto aprende cada modalidad
    sobre cada consecuencia, y con qué demora tolera el apareamiento;
  * reflejos: umbral y fuerza de huida (Evans 2018), sesgos innatos de aproximación e ingesta;
  * plasticidad: coeficientes de las reglas locales (Najarro y Risi 2020);
  * estado emocional: constantes de tiempo y ganancias;
  * reproducción: umbral de energía.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# (nombre, defecto, mínimo, máximo, escala de mutación relativa al rango)
_GENES = [
    # recursos deseados
    ("E_eq", 0.70, 0.30, 0.95, 0.05),        # punto de equilibrio de energía (E_max = 1)
    ("imp_n", 4.0, 1.0, 6.0, 0.05),          # exponente n del impulso
    ("imp_m", 3.0, 1.0, 6.0, 0.05),          # exponente m del impulso
    ("M_eq", 0.6, 0.1, 1.0, 0.05),           # ocupación de memoria tolerada sin déficit
    ("w_memoria", 1.0, 0.0, 4.0, 0.05),      # peso de la memoria llena en el impulso
    ("w_corrupcion", 1.5, 0.0, 4.0, 0.05),   # peso de la corrupción de datos en el impulso
    ("g_recompensa", 20.0, 1.0, 60.0, 0.05), # ganancia de la reducción del impulso
    # señales internas
    ("w_lp", 2.0, 0.0, 4.0, 0.05),           # progreso de aprendizaje
    ("w_amenaza", 1.0, 0.0, 4.0, 0.05),      # aversión innata a la expansión visual
    ("w_social", 0.05, -0.5, 0.5, 0.05),     # coincidir con congéneres en una fuente
    ("w_cultura", 0.1, 0.0, 1.0, 0.05),      # transmisión social de preferencia (acuse del otro)
    ("s_r", 1.0, 0.0, 4.0, 0.05),            # relevancia: |r|
    ("s_amenaza", 1.0, 0.0, 4.0, 0.05),      # relevancia: amenaza
    ("s_novedad", 0.5, 0.0, 4.0, 0.05),      # relevancia: novedad
    ("s_umbral", 2.5, 0.5, 6.0, 0.05),       # umbral (en desvíos sobre lo habitual) de relevancia para PRP
    # preparación: filas = firma del acuse ("gusto"), señal exteroceptiva, contexto;
    # columnas = malestar (corrupción tardía), dolor (pérdida inmediata), nutriente (pago)
    ("prep_gusto_malestar", 1.0, 0.0, 1.5, 0.05),
    ("prep_gusto_dolor", 0.05, 0.0, 1.5, 0.05),
    ("prep_gusto_nutriente", 1.0, 0.0, 1.5, 0.05),
    ("prep_senal_malestar", 0.05, 0.0, 1.5, 0.05),
    ("prep_senal_dolor", 1.0, 0.0, 1.5, 0.05),
    ("prep_senal_nutriente", 0.1, 0.0, 1.5, 0.05),
    ("prep_ctx_malestar", 0.05, 0.0, 1.5, 0.05),
    ("prep_ctx_dolor", 0.25, 0.0, 1.5, 0.05),
    ("prep_ctx_nutriente", 0.05, 0.0, 1.5, 0.05),
    ("tau_malestar", 40.0, 2.0, 120.0, 0.05),  # demora tolerada firma -> malestar (pasos)
    ("tau_dolor", 3.0, 1.0, 30.0, 0.05),       # demora tolerada señal -> dolor
    # reflejos innatos
    ("huida_umbral", 0.12, 0.01, 1.0, 0.05),  # umbral del integrador de expansión (Evans 2018)
    ("huida_fuga", 0.80, 0.30, 0.99, 0.05),   # factor de retención del integrador
    ("huida_fuerza", 4.0, 0.0, 10.0, 0.05),   # sesgo de acción de huida
    ("innato_aprox", 3.0, 0.0, 6.0, 0.05),    # ir a fuentes con pago a la vista, por déficit
    ("innato_inercia", 1.5, 0.0, 5.0, 0.05),  # seguir en la fuente atendida (la atención tiene inercia)
    ("innato_ingesta", 2.0, 0.0, 6.0, 0.05),  # apostar en fuente pagante, por déficit y valor de la firma
    ("innato_rechazo", 4.0, 0.0, 10.0, 0.05), # no apostar ante firma que predice malestar
    ("innato_paralisis", 3.0, 0.0, 10.0, 0.05),  # esperar ante señal que predice dolor
    ("innato_guardar", 1.0, 0.0, 5.0, 0.05),  # guardar lo que la memoria no tiene, en fuente pagante
    ("innato_reorg", 2.0, 0.0, 10.0, 0.05),   # reorganizar cuando la memoria pasa su equilibrio
    ("Khat_innato", 0.08, -0.1, 0.2, 0.05),   # valor innato de "una fuente acusó recibo"
    # plasticidad
    ("eta_actor", 0.02, 0.0, 0.2, 0.05),
    ("eta_critico", 0.02, 0.0, 0.2, 0.05),
    ("eta_oculta", 0.002, 0.0, 0.05, 0.05),
    ("hebb", 0.001, 0.0, 0.02, 0.05),          # término hebbiano (Oja) de la capa oculta
    ("eta_insula", 0.5, 0.0, 1.5, 0.05),       # valor aprendido de cada firma (Livneh 2020)
    ("eta_pavlov", 0.5, 0.0, 1.5, 0.05),       # adquisición miedo/asco
    ("eta_extincion", 0.15, 0.0, 1.0, 0.05),   # extinción
    ("ext_contexto", 0.5, 0.0, 1.0, 0.05),     # parte de la extinción que es inhibición nueva ligada al contexto
    ("eta_pred", 0.15, 0.0, 1.0, 0.05),        # modelo del mundo (curiosidad)
    ("lam", 0.85, 0.0, 0.99, 0.05),            # traza de elegibilidad
    ("gamma", 0.97, 0.5, 0.995, 0.02),         # descuento
    ("g_relevancia", 4.0, 0.0, 20.0, 0.05),    # ganancia de plasticidad por relevancia (un ensayo)
    # estado emocional
    ("tau_valencia", 300.0, 20.0, 3000.0, 0.05),
    ("tau_activacion", 80.0, 5.0, 1000.0, 0.05),
    ("k_temp_valencia", 1.0, 0.0, 4.0, 0.05),
    ("k_temp_activacion", 0.5, 0.0, 4.0, 0.05),
    ("k_plast_activacion", 1.0, 0.0, 4.0, 0.05),
    ("temperatura", 0.5, 0.05, 3.0, 0.05),
    # reproducción
    ("umbral_repro", 0.90, 0.55, 0.99, 0.03),
]

NOMBRES = [g[0] for g in _GENES]
DEFECTO = np.array([g[1] for g in _GENES], dtype=np.float64)
MINIMO = np.array([g[2] for g in _GENES], dtype=np.float64)
MAXIMO = np.array([g[3] for g in _GENES], dtype=np.float64)
ESCALA = np.array([g[4] for g in _GENES], dtype=np.float64) * (MAXIMO - MINIMO)
N_GENES = len(_GENES)
_IDX = {n: i for i, n in enumerate(NOMBRES)}

# genes de plasticidad: los que el control de Baldwin congela y los que se miden en la U invertida
PLASTICIDAD = ["eta_actor", "eta_critico", "eta_oculta", "hebb", "eta_insula", "eta_pavlov",
               "eta_extincion", "eta_pred"]

assert N_GENES <= 64, N_GENES
IDX_PLAST = np.array([_IDX[p] for p in PLASTICIDAD])
PISO_PLAST = 1e-3 * DEFECTO[IDX_PLAST]


def plasticidad_log(g) -> float:
    """Rasgo compuesto de plasticidad: media de log(gen / valor inicial) de los genes de plasticidad."""
    v = np.maximum(np.asarray(g.v)[IDX_PLAST], PISO_PLAST)
    return float(np.mean(np.log(v / DEFECTO[IDX_PLAST])))


@dataclass(frozen=True)
class Genoma:
    """Vector inmutable de genes. Se lee por nombre: g.E_eq, g['eta_actor']."""
    v: tuple

    @staticmethod
    def defecto() -> "Genoma":
        return Genoma(tuple(float(x) for x in DEFECTO))

    @staticmethod
    def desde(vec) -> "Genoma":
        vec = np.clip(np.asarray(vec, dtype=np.float64), MINIMO, MAXIMO)
        return Genoma(tuple(float(x) for x in vec))

    def con(self, **cambios) -> "Genoma":
        vec = np.array(self.v)
        for k, val in cambios.items():
            vec[_IDX[k]] = val
        return Genoma.desde(vec)

    def __getattr__(self, k):
        if k.startswith("_") or k == "v":
            raise AttributeError(k)
        try:
            return self.v[_IDX[k]]
        except KeyError:
            raise AttributeError(k) from None

    def __getitem__(self, k):
        return self.v[_IDX[k]]

    def vector(self) -> np.ndarray:
        return np.array(self.v, dtype=np.float64)

    def mutar(self, rng: np.random.Generator, tasa: float = 1.0, sigma_log_plast: float = 0.0) -> "Genoma":
        """Mutación (la hace el mundo, no el agente). Gaussiana proporcional al rango de cada gen.
        Con sigma_log_plast > 0, los genes de plasticidad mutan en escala logarítmica:
        x' = x * exp(N(0, sigma)), con piso 1e-3 del valor inicial. Con la mutación aditiva, los
        genes cuyo valor inicial está cerca del piso (paso ~100 % del valor) derivaban hacia arriba
        por el borde en 0 y la deriva tapaba cualquier selección (fase 4 reducida, semilla 0)."""
        vec = self.vector() + rng.normal(0.0, 1.0, N_GENES) * ESCALA * tasa
        if sigma_log_plast > 0:
            v0 = self.vector()[IDX_PLAST]
            v0 = np.maximum(v0, PISO_PLAST)
            vec[IDX_PLAST] = np.clip(v0 * np.exp(rng.normal(0.0, sigma_log_plast * tasa, len(IDX_PLAST))),
                                     PISO_PLAST, MAXIMO[IDX_PLAST])
        return Genoma.desde(vec)

    def valores(self) -> "Valores":
        return Valores(self)

    def prep(self) -> np.ndarray:
        """Matriz de preparación 3x3: modalidad (gusto, señal, contexto) x consecuencia
        (malestar, dolor, nutriente)."""
        return np.array([[self.prep_gusto_malestar, self.prep_gusto_dolor, self.prep_gusto_nutriente],
                         [self.prep_senal_malestar, self.prep_senal_dolor, self.prep_senal_nutriente],
                         [self.prep_ctx_malestar, self.prep_ctx_dolor, self.prep_ctx_nutriente]])


class Valores:
    """Copia de lectura rápida del genoma (atributos planos) para el circuito del agente."""

    def __init__(self, g: Genoma):
        self.__dict__.update(zip(NOMBRES, g.v))
        self._genoma = g

    def prep(self) -> np.ndarray:
        return self._genoma.prep()

    def con(self, **cambios) -> "Valores":
        return Valores(self._genoma.con(**cambios))
