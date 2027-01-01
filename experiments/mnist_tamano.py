"""¿Hay una tarea pública que una red de 32 no pueda y una de 512 sí? MNIST permutado, 10 tareas de 5 000 imágenes, una pasada, lotes de 10 (experiments/tamano_criterios.json, enmienda 3).
Ahí no hay actos ni energía: es la corteza con su sueño, no la red completa. Retoma por archivo."""
import json
import os
from pathlib import Path

os.environ.setdefault("BIOELASTIC_NUCLEO", "1")
import exp_externo as X  # noqa: E402
from examen import criterios, externo_aprendiz  # noqa: E402

SAL = Path(__file__).resolve().parents[1] / "results" / "tamano" / "pmnist10"
SAL.mkdir(parents=True, exist_ok=True)
ap, hp = externo_aprendiz({"cerebro": {}}, "pmnist_hlop", criterios())
for s in (1, 2):
    for n in (32, 128, 512):
        f = SAL / f"{n}_s{s}.json"
        if not f.exists():
            X.BANCOS["tamano"] = {**X.BANCOS["pmnist_hlop"], "n_tareas": 10, "med": (0, 10), "cal": (0, 1), "lote": 10, "por_tarea": 5000, "ocultas": (n, n)}
            r = X.correr("tamano", ap, hp, s)
            f.write_text(json.dumps({"ocultas": n, "semilla": s, "final": r["A"], "recien_aprendida": r["A_diag"], "en_linea": r["en_linea"], "por_tarea": r["acc"][-1]}))
        r = json.loads(f.read_text())
        print(n, s, {k: round(r[k], 3) for k in ("final", "recien_aprendida", "en_linea")}, flush=True)
