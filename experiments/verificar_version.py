"""El código da las vidas con que se midió la versión, y con examen=False las de la 0.7.0: las corre de nuevo y las compara enteras. No muestra ninguna medida.

    BIOELASTIC_NUCLEO=1 python experiments/verificar_version.py medidas mundo:cuántas ...      medidas: la carpeta de las vidas con que se compara
Las que todavía no estén medidas se saltean. No se comparan los tiempos ni con qué commit se corrió.
"""
import json
import sys
import tempfile
from pathlib import Path

import exp_candidato as E


def sin_tiempos(d) -> dict:
    return {k: v for k, v in json.loads(json.dumps(d, default=float)).items() if "segundo" not in k and k not in ("codigo", "_commit")}


def vida(m: str, c: str, s: int):
    if m != "elegir":
        return E.M.vida(m, c, s)
    with tempfile.TemporaryDirectory() as T:
        E.M.correr(m, [s], [c], Path(T))
        return E.M.datos(m, c, [s], Path(T))[s]


if __name__ == "__main__":
    de, mal = Path(sys.argv[1]), 0
    for x in sys.argv[2:]:
        m, n = x.split(":")
        for c in E.B.values():
            R = dict(list(E.M.datos(m, c, E.semillas(m), de).items())[:int(n)])
            k = sum(repr(sin_tiempos(vida(m, c, s))) == repr(sin_tiempos(r)) for s, r in R.items())          # como texto: nan es igual a nan
            mal += len(R) - k
            print(m, c, "iguales", k, "de", len(R), flush=True)
    raise SystemExit(mal > 0)
