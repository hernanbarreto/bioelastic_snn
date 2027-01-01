"""La red vigente sin las piezas que no se combinan con lo que una prueba mira."""
SIN_RAMAS = {"suficiencia": None, "ramas": 0}                       # no guarda ni recuerda: duerme, y cada pieza se puede prender suelta
SIN_EXPLORAR = {**SIN_RAMAS, "explorar": 0.0, "silencio": False, "sustento": False}
QUIETA = {**SIN_EXPLORAR, "retro": None}                            # y la vuelta del error, fija
