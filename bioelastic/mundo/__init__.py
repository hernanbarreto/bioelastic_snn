"""Mundo y cuerpo: el aprendiz fabrica su recompensa a partir de un cuerpo que no puede escribir."""
from .agente import Agente
from .cuerpo import Cuerpo, EscrituraProhibida, Interocepcion
from .genoma import Genoma
from .mundo import ACCIONES, ConfigMundo, ConductaInvalida, Mundo, Observacion, Salida, config

__all__ = ["Agente", "Cuerpo", "EscrituraProhibida", "Interocepcion", "Genoma", "ACCIONES", "ConfigMundo",
           "ConductaInvalida", "Mundo", "Observacion", "Salida", "config"]
