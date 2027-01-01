"""El código da las vidas con que se midió la versión, y con examen=False las de la 0.7.0: las corre de nuevo y las compara enteras. No muestra ninguna medida.

    BIOELASTIC_NUCLEO=1 python experiments/verificar_version.py medidas mundo:cuántas ...      medidas: la carpeta de results/candidato con que se compara
Las que todavía no estén medidas se saltean. No se comparan los tiempos ni con qué commit se corrió.
"""
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

import exp_candidato as E


def sin_tiempos(d) -> dict:
    return {k: v for k, v in d.items() if "segundo" not in k and k not in ("codigo", "_commit")}


def vida(m: str, b: str, s: int) -> dict:
    with tempfile.TemporaryDirectory() as T, contextlib.redirect_stdout(io.StringIO()):
        if m in E.SUELTOS:
            return json.loads(json.dumps(E.suelta(m, b, s), default=float))
        E.C.correr(m, [s], [E.B[b]], Path(T))
        return json.loads((Path(T) / m / E.B[b] / f"s{s}.json").read_text())


if __name__ == "__main__":
    de, mal = Path(sys.argv[1]), 0
    E.con_examen()
    for x in sys.argv[2:]:
        m, n = x.split(":")
        for b, c in E.B.items():
            S = [s for s in E.semillas(m) if (de / m / c / f"s{s}.json").exists()][:int(n)]
            k = sum(sin_tiempos(vida(m, b, s)) == sin_tiempos(json.loads((de / m / c / f"s{s}.json").read_text())) for s in S)
            mal += len(S) - k
            print(m, b, "iguales", k, "de", len(S), flush=True)
    raise SystemExit(mal > 0)
