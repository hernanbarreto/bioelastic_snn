"""Vuelve a simular (determinista) la vida de MountainCar de la primera semilla de medición que llega a la
cima con curiosidad, y graba la primera llegada y el final, con el default en la misma semilla y pasos."""
import json, pathlib, sys
R = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(R), str(R / "experiments")]
import exp_curiosidad as C
C.registrar_versiones()
M = C.SALIDA / "montana"
s = next(s for s in range(4000, 4020) if C.metricas("montana", json.loads((M / f"medicion/cu/s{s}.json").read_text()))["alguna_cima"])
t = int(C.metricas("montana", json.loads((M / f"medicion/cu/s{s}.json").read_text()))["primer_exito"])
P, v = 100000, [(max(0, t - 230), t + 40), (100000 - 450, 100000)]
for c in ("default", "cu"):
    r = C.vida_juego("montana", c, s, P, 0, v)
    viejo = json.loads((M / f"medicion/{c}/s{s}.json").read_text())
    assert r["ep"] == viejo["ep"] and r["E_final"] == viejo["E_final"], "la repetición no es idéntica"
    for i, n in enumerate(("primera_llegada", "final")):
        C._guardar(M / f"videos/registros/{n}_{c}_s{s}.json", {"juego": "montana", "version": c, "semilla": s,
                   "tipo_semilla": "medición", "pasos": P, "codigo": r["codigo"], "grabacion": [r["grabacion"][i]],
                   "cfg": dict(C.JUEGOS["montana"][1]().__dict__), "escalones": [],
                   "etapas": [("Primera llegada a la cima", "Final de la vida")[i]]})
    print(c, s, t, "idéntica", flush=True)
