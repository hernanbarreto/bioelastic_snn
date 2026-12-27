"""Breakout: el núcleo contra la referencia en vidas de 20 000 pasos, default y pieza, con semillas que ninguna medición usa."""
import json
import os

import con_nucleo

con_nucleo.preparar_entorno()

import medir_silencio as M  # noqa: E402
from verificar_nucleo import diferencias, ida  # noqa: E402

out = {}
for cond in ("default", M.FORMA):
    M.P.preparar(cond)
    for s in (90100, 90101, 90102):
        r = []
        for motor in ("0", "1"):
            os.environ["BIOELASTIC_NUCLEO"] = motor
            r.append(ida(M.C.vida_juego("breakout", cond, s, 20_000)))
        assert "motor" not in r[0] and r[1]["motor"] == "nucleo"
        out[f"{cond}_s{s}"] = d = diferencias(*r)
        print(cond, s, "igual" if not d else d[:6], "episodios", len(r[0]["ep"]["fin"]), f"cpu {r[0]['cpu_s']:.1f} {r[1]['cpu_s']:.2f}", flush=True)
M.C._guardar(M.P.SALIDA / "verificacion_breakout.json", out)
