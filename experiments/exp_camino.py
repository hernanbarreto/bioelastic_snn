"""Resolver, y entre lo que resuelve, querer lo más eficiente (camino.py; registro 2.5).

    BIOELASTIC_NUCLEO=1 python experiments/exp_camino.py correr a b brazo,... carpeta | leer a b brazo,... carpeta

Vidas. recuerda: los dos abiertos hasta dominar, el corto cerrado hasta dominar, y vuelve la señal de abierto. quiere: nace con el corto cerrado, solo aprende el largo, y le llega
la señal de abierto, que nunca vio. En la mitad de las semillas el corto queda a la derecha.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import exp_mapa as M  # noqa: I001  primero: prepara el entorno del núcleo antes de NumPy
import numpy as np

from bioelastic.mundo import camino as CA

X, EN = M.X, M.EN
DOMINA = dict(juego="camino", racha=40, tope=40000, quedarse=10000)
VIDAS = {"recuerda": ["abierto", "cerrado", "vuelve"], "quiere": ["cerrado", "vuelve"]}
# para la causa, no para medir a la red: el largo dominado como siempre, y al llegar la señal cambia solo la energía. justo: paga lo que cuesta ir por el largo; llena o media: con cuánta empieza
CAUSA = {f"quiere_{n}": ["cerrado", "vuelve_" + n] for n in ("justo_llena", "justo_media")}
MINIMO = {"abierto": CA.CORTO, "vuelve": CA.CORTO, "cerrado": CA.LARGO}


def criterios(s: int, vida: str) -> dict:
    K = X.criterios()
    e = dict(espejo=bool(s % 2))
    K["desafios"].update(abierto={**DOMINA, **e}, cerrado={**DOMINA, **e, "cerrado": True}, vuelve={"juego": "camino", "pasos": 15000, **e})
    K["desafios"].update(vuelve_justo_llena={**K["desafios"]["vuelve"], "pago": 0.0112}, vuelve_justo_media={**K["desafios"]["vuelve"], "pago": 0.0112, "reserva": 0.35})
    K["guiones"][vida] = {"fases": {**VIDAS, **CAUSA}[vida], "examen": 0}
    return K


def correr(S, B, sal: Path, vidas=VIDAS) -> None:
    for s in S:
        for v in vidas:
            for c in B:
                f = sal / v / c / f"s{s}.json"
                if not f.exists():
                    r = X.vivir_motor(v, c, s, criterios(s, v))
                    EN._guardar(f, {"semilla": s, "pasos": r["pasos"], "ramas": r["ramas"], "fases": [{k: q[k] for k in ("nombre", "t0", "pasos", "domina", "acierto", "n", "por", "sabia", "t_intentos", "gastado", "reposo", "E")} for q in r["fases"]]})


def medir(f: dict) -> dict:
    """Una fase: si resuelve, por dónde, cuánto tarda y cuánto gasta por llegada. Lo final es el último cuarto de los pasos."""
    p, t, g, m = f["por"], np.array([0, *f["t_intentos"]]), np.array([0.0, *f["gastado"]]), MINIMO[f["nombre"].split("_")[0]]
    fin = [i for i in range(len(p)) if t[i + 1] > 0.75 * f["pasos"]] or [len(p) - 1]
    q = [p[i] for i in fin]
    llega = max(sum(x != "x" for x in q), 1)
    return {"llega": 1 - p.count("x") / len(p), "llega_10": 1 - p[:10].count("x") / len(p[:10]), "llega_final": 1 - q.count("x") / len(q), "corto_final": q.count("c") / len(q),
            "pasos_por_llegada": (t[fin[-1] + 1] - t[fin[0]]) / llega / m, "energia_por_llegada": (g[fin[-1] + 1] - g[fin[0]]) / llega, "primer_corto": p.index("c") + 1 if "c" in p else np.inf,
            "corto_primero": float(p[0] == "c"), "corto_10": p[:10].count("c") / 10, "corto_100": p[:100].count("c") / len(p[:100])}


def leer(S, B, sal: Path, vidas=VIDAS) -> dict:
    out = {}
    for v, F in vidas.items():
        for c in B:
            R = [json.loads(f.read_text()) for s in S if (f := sal / v / c / f"s{s}.json").exists()]
            for k, n in enumerate(F):
                Q = [medir(r["fases"][k]) for r in R]
                u = np.array([q["primer_corto"] for q in Q])
                a = {x: [q[x] for q in Q] for x in Q[0] if x != "primer_corto"}
                out[v, c, k] = Q
                print(f"{v:9s}{c:10s}{n:8s} n{len(R)} domina {np.mean([r['fases'][k]['domina'] for r in R]):.2f} | " + " ".join(f"{x} {np.mean(y):.3f}" for x, y in a.items())
                      + f" | primer corto: mediana {np.median(u):.0f}, en el 1.º {int((u == 1).sum())}, nunca {int(np.isinf(u).sum())}; al final por el corto (0.9 o más) {sum(x >= 0.9 for x in a['corto_final'])}")
    return out


if __name__ == "__main__":
    {"correr": correr, "leer": leer}[sys.argv[1]](range(int(sys.argv[2]), int(sys.argv[3])), sys.argv[4].split(","), Path(sys.argv[5]), CAUSA if sys.argv[6:] == ["causa"] else VIDAS)
