"""¿Explora la pieza del silencio de la vida cuando la red está satisfecha? (README 2.5, regla 10)

El control programado domina el juego y la red solo mira: percibe, gasta y calcula su sesgo de explorar, que no llega al mundo. Lo que se
mide es N S, la necesidad de explorar por el silencio, y el tamaño del sesgo frente a la temperatura, desde el paso 4 000.

    python experiments/diag_silencio_satisfecho.py [pasos]
"""
import json
import pathlib
import sys

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from bioelastic.mundo import desafios as D  # noqa: E402
from bioelastic.mundo.pong import VERSIONES, base_anterior  # noqa: E402

VERSIONES.setdefault("sil", dict(explorar=1000.0, silencio=True))
VERSIONES.setdefault("sil_suf", dict(explorar=1000.0, silencio=True, suficiencia=True))


def medir(juego: dict, version: str, pasos: int, semilla: int = 10000) -> dict:
    m = D.MundoDesafios([dict(juego, pasos=pasos)], semilla)
    ag = D.agente(semilla, version)
    o, ns, sg = m.observar(), [], []
    for t in range(pasos):
        ag.paso(o)
        r = ag.red
        if t >= 4000:
            S = r.balance ** 2 / r.potencia if r.potencia > 0 else 0.0
            ns.append(0.0 if r.sabe else float(np.clip(-r.tau * r.balance / r.g.E_eq, 0, 1)) * S)
            sg.append(float(np.ptp(r.sesgo_exp)) / ag.emo.temperatura())
        o = m.paso(m.control(), ag.spikes, ag.sinapsis)
    I = [x for _, x in m.fases[0]["intentos"]]
    return {"juego": juego, "version": version, "acierto": float(np.mean(I)), "E_final": o.E, "NS_media": float(np.mean(ns)),
            "NS_max": float(np.max(ns)), "pasos_con_NS_mayor_0.1": float(np.mean(np.array(ns) > 0.1)),
            "sesgo_sobre_T_media": float(np.mean(sg)), "sesgo_sobre_T_mayor_1": float(np.mean(np.array(sg) > 1)),
            "reposo": float(ag.red.cuenta.get("pasos_sabe", 0)) / pasos}


if __name__ == "__main__":
    base_anterior()         # medición cerrada: su «default» es el de entonces, sin sueño (README 6.26)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 12000
    out = []
    for j in ({"juego": "montana"}, {"juego": "pong"}, {"juego": "carro"}, {"juego": "atrapar"}):
        for v in ("sil", "sil_suf"):
            out.append(medir(j, v, n))
            print({k: round(x, 3) if isinstance(x, float) else x for k, x in out[-1].items()}, flush=True)
    d = RAIZ / "results" / "desafios"
    d.mkdir(parents=True, exist_ok=True)
    (d / "silencio_satisfecho.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
