"""Los bancos de imágenes no tienen actos ni energía: con examen='todo' el aprendiz tiene que ser el mismo, con las mismas predicciones."""
import json
import os

os.environ.update(OPENBLAS_CORETYPE="Haswell", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", BIOELASTIC_NUCLEO="1")
import exp_externo as XE  # noqa: E402,I001
from examen import criterios, externo_aprendiz  # noqa: E402

from bioelastic.mundo import cerebro  # noqa: E402

for b in ("smnist_mir", "pmnist_hlop"):
    pide = []
    for va in (False, "todo"):
        cerebro.CON_EXAMEN = va
        pide.append(json.dumps([str(x) for x in externo_aprendiz({"cerebro": {}}, b, criterios())], sort_keys=True))
    print(b, "pide el mismo aprendiz con los mismos parámetros" if pide[0] == pide[1] else "DISTINTO", flush=True)
b, R = "smnist_mir", []
for va in (False, "todo"):
    cerebro.CON_EXAMEN = va
    R.append([json.dumps(XE.correr(b, *externo_aprendiz({"cerebro": {}}, b, criterios()), s), sort_keys=True, default=float) for s in (0, 1)])
q = [[{k: v for k, v in json.loads(x).items() if "seg" not in k and "tiempo" not in k} for x in r] for r in R]
print(b, "corridas iguales", sum(x == y for x, y in zip(*q)), "de 2")
