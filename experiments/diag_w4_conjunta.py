"""Diagnóstico: qué pieza hace morir a la red con todo en W4 (conjunta_criterios.json, enmienda 3).   python experiments/diag_w4_conjunta.py brazo,brazo [desde] [vidas]"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import con_nucleo  # noqa: E402

con_nucleo.preparar_entorno()

import exp_conjunta as J  # noqa: E402
import numpy as np  # noqa: E402

T, C = {"logro": {"contra": 2.0, "en_juego": 1000.0}}, {"logro": {"contra": 2.0, "bastante": 3.0}}
VARIANTES = {"tiempo": T, "bastante": C, "tiempo_bastante": {"logro": {"contra": 2.0, "en_juego": 1000.0, "bastante": 3.0}},
             **{f"{n}_{q}": {**k, "pulso_por": f"rama_{q}"} for n, k in (("tiempo", T), ("bastante", C)) for q in ("evi", "nec", "dos")}}
SAL = J.N.RAIZ / "results" / "conjunta" / "diag_w4"


def vida(b: str, s: int) -> dict:
    f = SAL / b / f"s{s}.json"
    if not f.exists():
        r = J.N.vida_w4(J.X.con_cuerpo({**J.brazo("todo"), **VARIANTES[b]} if b in VARIANTES else J.brazo(b), "w4"), s)
        J.N.XF._guardar(f, r)
    return json.loads(f.read_text())


if __name__ == "__main__":
    a, n = int(sys.argv[2]) if len(sys.argv) > 2 else 78500, int(sys.argv[3]) if len(sys.argv) > 3 else 100
    for b in sys.argv[1].split(","):
        V = [vida(b, s) for s in range(a, a + n)]
        v, c = np.array([x["vida"] for x in V]), {}
        for x in V:
            c[str(x["causa"])] = c.get(str(x["causa"]), 0) + 1
        print(f"{b:16s} vida {v.mean():.0f}  mueren {sum(x['murio'] for x in V)} de {n}, antes de 10 000 {(v < 10_000).sum()}  causas {c}  anticipa {np.mean([x['pred_real_acierto'] for x in V]):.4f}  "
              f"balance {np.mean([x['balance_por_paso'] for x in V]):.2e}", flush=True)
