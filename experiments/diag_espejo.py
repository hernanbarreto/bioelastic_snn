"""Diagnóstico: por qué se pierde Atrapar en la familia del espejo. No cambia la red: repite las 100 vidas publicadas (128300 a 128399) y examina cada
rama sola en Atrapar, al guardarla y al cerrar cada fase.

    BIOELASTIC_NUCLEO=1 python experiments/diag_espejo.py correr 128300 128400 [azar]
"""
import json
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
os.environ["BIOELASTIC_SOLAS"] = "1"
import con_nucleo  # noqa: E402

con_nucleo.preparar_entorno()

import exp_conjunta as J  # noqa: E402

PUBLICADAS = J.N.RAIZ / "results" / "version06" / "familia_espejo" / "v06"


def correr(a: int, b: int, azar: bool = False) -> None:
    SAL = J.N.RAIZ / "results" / ("espejo_azar" if azar else "espejo")
    J.X.CONDICIONES["_d"] = J.X.con_cuerpo({"pulso": 0.2, "pulso_por": "rama_nec"} if azar else {}, "familia_espejo")
    for s in range(a, b):
        f = SAL / f"s{s}.json"
        if not f.exists():
            r = J.X.vivir_motor("familia_espejo", "_d", s, J.guiones("familia_espejo"))
            v = json.loads((PUBLICADAS / f"s{s}.json").read_text())
            igual = r["sabe_final"] == v["sabe_final"] and [list(x) for x in r["ramas"]] == v["ramas"]
            J.N.XF._guardar(f, {"igual": igual, "traza": r["traza"], "sabe_final": r["sabe_final"],
                                "fases": [{k: x[k] for k in ("nombre", "t0", "t1", "domina", "sabe", "solas")} for x in r["fases"]]})
            print(s, "igual" if igual else "DISTINTA", flush=True)


if __name__ == "__main__":
    correr(int(sys.argv[2]), int(sys.argv[3]), "azar" in sys.argv)
