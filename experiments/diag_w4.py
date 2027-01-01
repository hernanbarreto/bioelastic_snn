"""W4 del candidato en vidas de base ya leídas: diseño, solo para descartar un daño grande antes de gastar semillas nuevas. Guarda en results/w4_diseno/."""
import json
import sys

A = sys.argv[1:3]
sys.argv = ["x", "nada", ""]
import diag_cuerpo as C  # noqa: E402,I001
import diag_memoria as D  # noqa: E402
import numpy as np  # noqa: E402

V = C.V
D.brazo = D.J.brazo = V.A.brazo = V.A.J.brazo = lambda b: dict(V.X.CONDICIONES[b])
O, B, S = V.X.RAIZ / "results" / "w4_diseno", V.X.RAIZ.parent / "memoria07b" / "results" / "examen_sabe" / "w4" / "base", range(int(A[0]), int(A[1]))
R = {}
for s in S:
    f = O / f"s{s}.json"
    if not f.exists():
        D.J.N.XF._guardar(f, D.vida("w4", "cu_ZL", s))
    R[s] = (json.loads((B / f"s{s}.json").read_text()), json.loads(f.read_text()))
for k in ("vida", "anticipacion", "reglas_nuevas", "gasto", "muere", "muere_temprano"):
    x = np.array([[r[k] for r in R[s]] for s in S], float)
    d = (x[:, 1] - x[:, 0])[np.isfinite(x).all(1)]
    print(f"{k:16s} {np.nanmean(x[:, 0]):.5g} a {np.nanmean(x[:, 1]):.5g}  {d.mean():+.4g} ± {2.25 * d.std(ddof=1) / len(d) ** 0.5:.2g}", f"({int(x[:, 0].sum())} y {int(x[:, 1].sum())})" if k.startswith("muere") else "")
