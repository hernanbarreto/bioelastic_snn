"""Vuelve a simular (determinista) la primera vida piloto de MountainCar con el valor de lo desconocido, w 30, y
graba la primera llegada a la cima y el final, con el default en la misma semilla y los mismos pasos."""
import json, pathlib, sys
R = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(R), str(R / "experiments")]
import exp_progreso as P
C, M, s, T = P.C, P.SALIDA / "montana", 210, 100000
viejo = {c: json.loads((M / f"calibracion/{c}/s{s}.json").read_text()) for c in ("default", "des_30")}
t = int(C.metricas("montana", viejo["des_30"])["primer_exito"])
for c in viejo:
    P.preparar(c)
    r = C.vida_juego("montana", c, s, T, 0, [(max(0, t - 230), t + 40), (T - 450, T)])
    assert r["ep"] == viejo[c]["ep"] and r["E_final"] == viejo[c]["E_final"], "la repetición no es idéntica"
    for i, n in enumerate(("primera_llegada", "final")):
        C._guardar(M / f"videos/registros/{n}_{c}_s{s}.json", {"juego": "montana", "version": c, "semilla": s,
                   "tipo_semilla": "calibración", "pasos": T, "codigo": r["codigo"], "grabacion": [r["grabacion"][i]],
                   "cfg": dict(C.JUEGOS["montana"][1]().__dict__), "escalones": [],
                   "etapas": [("Primera llegada a la cima", "Final de la vida")[i]]})
    print(c, s, t, "idéntica", flush=True)
