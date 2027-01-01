"""¿Dónde da el candidato las mismas vidas que QMSAVC, ya medido en la conjunta? Vida por vida; no muestra ninguna medida."""
import json
import sys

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
    S = range(int(a), int(b))
    print(m, "iguales", sum(q(D.vida(m, "cu_ZL", s)) == q(json.loads((O / m / "cu_QMSAVC" / f"s{s}.json").read_text())) for s in S), "de", len(S), flush=True)
