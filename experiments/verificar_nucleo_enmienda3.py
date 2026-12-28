"""El núcleo contra la referencia, bit a bit, en los mundos que suma la enmienda 3 (README 6.38): una vida de la calle por condición, con topes
de 8 000 pasos por desafío, y 20 000 pasos en los juegos. La de información se comparó además entera. Semilla 90100, que ninguna medición usa.

    python experiments/verificar_nucleo_enmienda3.py [reducida]
"""
import json
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import con_nucleo  # noqa: E402

con_nucleo.preparar_entorno()

import exp_necesaria as N  # noqa: E402
from verificar_nucleo_necesaria import diferencias  # noqa: E402
from bioelastic.mundo.pong import base_anterior  # noqa: E402

base_anterior("0.3.0")      # medido contra ese default (README 6.37)

CASOS = [("calle", c, None) for c in ("informacion", "modo", "energia")] + [(m, "no_sensorial", 20_000) for m in ("montana", "acrobot")]
if sys.argv[1:] == ["reducida"]:
    CASOS = [("calle", "reducida", None)] + [(m, "reducida", 20_000) for m in ("montana", "acrobot", "carro", "w4", "pong")]
f = N.SALIDA / "verificacion_enmienda3.json"
out = json.loads(f.read_text()) if f.exists() else {}
for m, c, pasos in [x for x in CASOS if out.get(f"{x[0]}:{x[1]}") != []]:
    r = []
    for motor in ("0", "1"):
        os.environ["BIOELASTIC_NUCLEO"] = motor
        if m == "calle":
            import exp_desafios as XD
            K = XD.criterios()
            for x in K["desafios"].values():
                x.update(tope=8000, quedarse=1000)
            K["guiones"]["calle"]["examen"] = 1000
            XD.CONDICIONES[f"nec_{c}"] = N.cerebro(c)
            v = XD.vivir_motor("calle", f"nec_{c}", 90100, K)
        else:
            v = N.vida(m, c, 90100, pasos)
        r.append(json.loads(json.dumps(v, default=float)))
    d = [x for x in diferencias(*r) if "pasos_por_segundo" not in x]
    out[f"{m}:{c}"] = d
    N.XF._guardar(f, out)
    print(m, c, "igual" if not d else d[:6], r[0].get("motor"), r[1].get("motor"), round(r[0].get("segundos", 0)), round(r[1].get("segundos", 0), 1), flush=True)
N.XF._guardar(f, out)
