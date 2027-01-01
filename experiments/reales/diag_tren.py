"""Por qué la red no aprende a parar el tren: la misma vida cambiando una sola cosa. Semillas del piloto; no mide ni confirma.

    python experiments/reales/diag_tren.py TAREA PASOS A-B [caso,...]
"""
import os
import sys
from dataclasses import replace
from pathlib import Path

os.environ.update(OPENBLAS_CORETYPE="Haswell", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", BIOELASTIC_NUCLEO="1")
sys.path[:0] = [str(Path(__file__).resolve().parents[2])]
import numpy as np  # noqa: E402

from bioelastic.mundo import nucleo  # noqa: E402
from bioelastic.mundo import tren as T  # noqa: E402

# caso: lo que cambia en el mundo y lo que cambia en la red
CASOS = {"red": ({}, {}),
         "energia_gratis": (dict(kwh=0.0), {}),                                      # traccionar no cuesta: no hay un golpe en cada paso
         "invierte": ({}, dict(invierte=True)),                                      # solo en agent/invierte08
         "sin_nervios": ({}, dict(genes={"k_temp_valencia": 0.0})),                  # el azar no sube cuando le va mal
         "sacudir_gratis": (dict(sacude=0.0), {}),                                   # el pago de antes
         "seco": (dict(lluvia=(0.0, 1.0)), {})}


def una(caso: str, tarea: str, s: int, pasos: int) -> None:
    w, c = CASOS[caso]
    r = nucleo.vidas([nucleo.pedido_tren(s, pasos, replace(T.ConfigTren(tarea=tarea), **w), cerebro=c or None, registrar=True)])[0]
    V, E = T.del_nucleo(r), np.array([e[2] for e in r["episodios"]])
    d = np.array_split(np.arange(len(V)), 10)
    f = T.medir(V, int(0.8 * pasos))
    if tarea == "tramo":
        W = [v for v in V if v["entero"]]
        print("     viajes enteros, último quinto:", {k: round(x, 2) if isinstance(x, float) else x for k, x in T.medir(W, int(0.8 * pasos)).items()})
    A = np.array([x[0] for x in r["registro"]][int(0.8 * pasos):])
    print(f"{tarea} {caso:15s} {s} en la marca, por décimos {[round(float(np.mean([V[i]['paro'] and abs(V[i]['error']) <= T.MARCA for i in k])), 2) for k in d]}\n     llega {[round(float(np.mean([V[i]['paro'] for i in k])), 2) for k in d]}"
          f"  paga al final {E[-len(E) // 5:].mean():+.3f}  error {f.get('error_cm_mediana', float('nan')):.0f} cm  sacude {f.get('sacude', float('nan')):.2f}  kWh {f.get('kwh', float('nan')):.1f}  E {r['E_final']:.0f}  actos {np.bincount(A, minlength=3) / len(A)}  fallos {r['suficiencia']['fallos']}  gastos {(r.get('invierte') or {}).get('gastos')}", flush=True)


if __name__ == "__main__":
    a, b = map(int, sys.argv[3].split("-"))
    for caso in sys.argv[4].split(",") if len(sys.argv) > 4 else CASOS:
        for s in range(a, b):
            una(caso, sys.argv[1], s, int(sys.argv[2]))
