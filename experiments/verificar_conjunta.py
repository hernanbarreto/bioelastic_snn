"""Lo que se publica es lo que se midió: repite con este código vidas ya guardadas de la confirmación (README 6.43) y exige las mismas medidas.

    python experiments/verificar_conjunta.py [vidas por mundo] [results/conjunta/escalon1]

La red de la 0.6.0 se pide sin argumentos y la de la 0.5.0 con DEFECTO_050, que es como se usan; las que tienen una sola pieza, escritas enteras.
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import con_nucleo  # noqa: E402

con_nucleo.preparar_entorno()

import exp_conjunta as J  # noqa: E402

from bioelastic.mundo.cerebro import DEFECTO_050  # noqa: E402

n, R = int(sys.argv[1]) if len(sys.argv) > 1 else 3, pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else J.N.RAIZ / "results" / "conjunta" / "escalon1"
escrita, COMO = J.brazo, {"v05": dict(DEFECTO_050), "hr": {}}
J.brazo = lambda b: dict(COMO[b]) if b in COMO else escrita(b)
iguales = distintas = 0
E = J.C["escalones"]["escalon_1"]
for m, (a, _) in {"w4": E["w4"]["semillas"], **E["si_pasa"]["mundos"]}.items():
    for b in E["brazos"] if m == "w4" else E["si_pasa"]["brazos"]:
        for s in range(a, a + (n if b in COMO else 1)):
            f = R / m / b / f"s{s}.json"
            if not f.exists():
                print(m, b, s, "sin medir", flush=True)
                continue
            x, y = json.loads(f.read_text()), json.loads(json.dumps(J.vida(m, b, s)))      # se comparan como texto: nan es igual a nan
            d = {k: (x.get(k), y.get(k)) for k in {*x, *y} if repr(x.get(k)) != repr(y.get(k))}
            iguales, distintas = iguales + (not d), distintas + bool(d)
            if d:
                print(m, b, s, "DISTINTA", d, flush=True)
    print(m, "iguales hasta acá", iguales, "distintas", distintas, flush=True)
sys.exit(distintas > 0)
