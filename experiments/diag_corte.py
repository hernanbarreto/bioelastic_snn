"""Diagnóstico, sin tocar la red: al volver a Atrapar con la red viva, ¿la rama que lo sabe queda afuera por el corte de parecido? Vidas ya leídas.

    BIOELASTIC_NUCLEO=1 python experiments/diag_corte.py hr|hr_todo 128300 128400
"""
import json
import os
import sys
from pathlib import Path

os.environ["BIOELASTIC_SOLAS"] = "1"
import exp_version07 as V  # noqa: E402,I001
import numpy as np  # noqa: E402

b, S = sys.argv[1], range(int(sys.argv[2]), int(sys.argv[3]))
SAL = Path(V.X.RAIZ) / "results" / "corte"
A, R = "atrapar mudo", []
for s in S:
    f = SAL / b / f"s{s}.json"
    if not f.exists():
        r = V.X.vivir_motor(V.VUELVE, b, s, V.criterios(V.VUELVE))
        q = r["fases"]
        V.EN._guardar(f, {"t": [x["t0"] for x in q], "vuelve": [int(x) for x in q[3]["intentos"][:40]], "solas": q[2]["solas"], "miradas": r["miradas"], "traza": [e for e in r["traza"] if e["fase"] == 3]})
    R.append(json.loads(f.read_text()))
n = {k: 0 for k in ("hay una rama que lo sabe", "no buscó", "la probó", "quedó afuera por el corte", "la abierta ya lo sabía")}
v = {k: [] for k in n}
falta = []
for r in R:
    sabe = {q["rama"] for q in r["solas"]["ramas"] if q["acierto"][A] >= 0.8}
    m = [x for x in r["miradas"] if x[1] in sabe and x[0] >= r["t"][3] - 4000]
    k = "no hay" if not sabe else "la abierta ya lo sabía" if r["solas"]["viva"][A] >= 0.8 else "no buscó" if not m else "la probó" if any(x[4] or x[2] >= x[3] >= 0 for x in m) else "quedó afuera por el corte"
    n["hay una rama que lo sabe"] += bool(sabe)
    if k in n:
        n[k] += 1
        v[k].append(np.mean(r["vuelve"]))
    if k.startswith("quedó"):
        falta.append((round(max(x[2] for x in m), 3), round(m[0][3], 3)))
print(b, len(R), "vidas:", {k: (x, round(float(np.mean(v[k])), 3) if v[k] else None) for k, x in n.items()}, "(vidas, primeros 40 al volver)")
print("   afuera, parecido y corte:", falta[:20])
