"""¿Dónde cambia algo la pieza nueva? Compara vida por vida QMSAVCD con las de QMSAVC de la conjunta (o las corre si no están). No muestra ninguna medida."""
import json
import sys
from pathlib import Path

A = sys.argv[1:]
sys.argv = ["x", "nada", ""]
import diag_cuerpo as C  # noqa: E402,I001
import diag_memoria as D  # noqa: E402

V = C.V
D.brazo = D.J.brazo = V.A.brazo = V.A.J.brazo = lambda b: dict(V.X.CONDICIONES[b])
O = V.X.RAIZ.parent / "cuerpo3" / "results" / "examen_mapa"
q = lambda r: {k: v for k, v in json.loads(json.dumps(r, default=float)).items() if k != "primera"}  # noqa: E731
for x in A:
    m, a, b = x.split(":")
    n = 0
    for s in range(int(a), int(b)):
        f = O / m / "cu_QMSAVC" / f"s{s}.json"
        n += q(D.vida(m, "cu_QMSAVCD", s)) == q(json.loads(Path(f).read_text()) if f.exists() else D.vida(m, "cu_QMSAVC", s))
    print(m, "iguales", n, "de", int(b) - int(a), flush=True)
