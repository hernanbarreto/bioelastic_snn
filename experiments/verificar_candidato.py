"""La integración con examen='todo' tiene que dar las vidas del candidato (rama agent/cand), vida por vida. No muestra ninguna medida.

    BIOELASTIC_NUCLEO=1 python experiments/verificar_candidato.py otro_arbol mundo:desde:cuántas ...      otro_arbol: dónde está agent/cand; las vidas que no estén guardadas se corren allá
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

CORRE = '''
import contextlib, io, json, sys, tempfile
from pathlib import Path
A, red = json.loads(sys.argv[1]), sys.argv[2]
sys.argv = ["x", "nada", ""]
sys.path.insert(0, "experiments")
import diag_cuerpo as C, diag_memoria as D
V, T = C.V, Path(tempfile.mkdtemp())
V.X.CONDICIONES["entera"] = {"examen": "todo"} if red == "todo" else dict(V.X.CONDICIONES["cu_ZL"]) if red == "cand" else {}
V.X.CONDICIONES["entera"] = V.X.CONDICIONES["cu_base"] if red == "base" else V.X.CONDICIONES["entera"]
D.brazo = D.J.brazo = V.A.brazo = V.A.J.brazo = lambda b: dict(V.X.CONDICIONES[b])
S = {}
for m, a, n in A:
    for s in range(a, a + n):
        if m in ("w4", "buscar", "esquivar"):
            r = D.vida(m, "entera", s)
        else:
            with contextlib.redirect_stdout(io.StringIO()):
                C.correr(m, [s], ["entera"], T)
            f = T / m / ("entera.jsonl" if m == "elegir" else f"entera/s{s}.json")
            r = json.loads(f.read_text().splitlines()[-1])
        S[f"{m} {s}"] = {k: v for k, v in json.loads(json.dumps(r, default=float)).items() if "segundo" not in k and k != "codigo"}
Path(sys.argv[3] if len(sys.argv) > 3 else SAL).write_text(json.dumps(S))
'''

if __name__ == "__main__":
    otro, mundos = Path(sys.argv[1]), [(m, int(a), int(n)) for m, a, n in (x.split(":") for x in sys.argv[2:])]
    yo, mal = Path(__file__).resolve().parents[1], 0
    for m in mundos:
        R = []
        for raiz, red in ((yo, "todo"), (otro, "cand")):
            f = Path(tempfile.mkstemp(suffix=".json")[1])
            subprocess.run([sys.executable, "-c", f"SAL = {str(f)!r}\n" + CORRE, json.dumps([m]), red], cwd=raiz, check=True, env={**os.environ, "BIOELASTIC_NUCLEO": "1"})
            R.append(json.loads(f.read_text()))
        k = sum(R[0][x] == R[1][x] for x in R[1])
        mal += len(R[1]) - k
        print(m[0], "iguales", k, "de", len(R[1]), flush=True)
    raise SystemExit(mal > 0)
