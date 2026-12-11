"""Mundo digital y recursos vitales: la red fabrica su recompensa a partir de variables que no puede
escribir (energía de cómputo, memoria, corrupción), en un mundo de fuentes de datos."""
from .agente import Agente
from .genoma import Genoma
from .mundo import ConfigMundo, ConductaInvalida, Mundo, Observacion, Salida, config
from .vitales import EscrituraProhibida, Interocepcion, Vitales

__all__ = ["Agente", "Vitales", "EscrituraProhibida", "Interocepcion", "Genoma", "ConfigMundo",
           "ConductaInvalida", "Mundo", "Observacion", "Salida", "config"]
