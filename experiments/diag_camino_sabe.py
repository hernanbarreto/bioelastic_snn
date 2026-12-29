"""Diseño: el examen y el descanso en el camino (exp_camino.py), sobre hr_todo. BIOELASTIC_NUCLEO=1 python experiments/diag_camino_sabe.py correr|leer desde hasta"""
import sys
from pathlib import Path

import exp_camino as C  # noqa: I001  primero: prepara el entorno del núcleo antes de NumPy

T = C.X.CONDICIONES["hr_todo"]
E = {"evidencia": True, "examina": True, "llena": True}
C.X.CONDICIONES.update(sabe_base=T, sabe_EL={**T, "suficiencia": E}, sabe_QEL={**T, "suficiencia": E, "reparte_sabe": True},
                       sabe_QELD={**T, "suficiencia": {**E, "descansa": True}, "reparte_sabe": True})
B = ["sabe_base", "sabe_EL", "sabe_QEL", "sabe_QELD"]
S, SAL = range(int(sys.argv[2]), int(sys.argv[3])), Path(C.X.RAIZ) / "results" / "camino_sabe"
if sys.argv[1] == "correr":
    C.correr(S, B, SAL)
C.leer(S, B, SAL)
