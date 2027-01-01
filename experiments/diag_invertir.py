"""Distinguir un gasto que vuelve de una pérdida (cerebro.py, invierte y rastro_sigue), sobre el candidato cu_ZL. Diseño: no confirma nada.

    python experiments/diag_invertir.py luz MUNDO[,..] BRAZO[,..] A-B      # reloj, NSW, QLD, VIC, SA; paga en el momento (caja)

Brazos: base (cu_ZL); cobros y neto (invierte); rastro (una consecuencia no corta el camino); cobros_rastro, neto_rastro; margen (cu_ZL cobrando la ganancia
al vender: el techo de lo que puede dar distinguir); premio y fallos (la caja, y solo el premio, o solo la cuenta de fallos, el soltar y el horizonte, ven
el margen: el techo de arreglar una sola parte); _susp (el gasto que vuelve se siente recién contra lo que se cobre)
"""
import json
import os
import sys
from pathlib import Path

os.environ.update(OPENBLAS_CORETYPE="Haswell", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", BIOELASTIC_NUCLEO="1")
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent / "reales")]
import diag_cuerpo as C  # noqa: E402,I001
import diag_luz as L  # noqa: E402
import exp_luz as X  # noqa: E402
import numpy as np  # noqa: E402
from bioelastic.mundo import bateria as B  # noqa: E402
from bioelastic.mundo import nucleo  # noqa: E402

K = C.V.X.CONDICIONES
PIEZAS = {"base": {}, "cobros": {"invierte": "cobros"}, "neto": {"invierte": "neto"}, "rastro": {"rastro_sigue": True},
          "cobros_rastro": {"invierte": "cobros", "rastro_sigue": True}, "neto_rastro": {"invierte": "neto", "rastro_sigue": True}, "margen": {}, "premio": {}, "fallos": {},
          "neto_susp": {"invierte": "neto", "suspende": True}, "cobros_susp": {"invierte": "cobros", "suspende": True}, "siempre": {"invierte": "siempre", "suspende": True}, "acto": {"invierte": "acto"}, "acto_susp": {"invierte": "acto", "suspende": True},
          "cobros_susp_rastro": {"invierte": "cobros", "suspende": True, "rastro_sigue": True}}
K.update({f"inv_{k}": {**K["cu_ZL"], **v} for k, v in PIEZAS.items()})
SAL = Path(C.V.X.RAIZ) / "results" / "invertir"


def una(mundo: str, brazo: str, s: int) -> dict:
    q = "reloj" if mundo == "reloj" else "real"
    cuenta = brazo if brazo in ("margen", "premio", "fallos") else "caja"
    r = nucleo.vidas([nucleo.pedido_bateria(L.mundo(q, mundo, cuenta), s, cerebro=dict(K[f"inv_{brazo}"]), registrar=True)])[0]
    m = B.repetir(L.mundo(q, mundo, cuenta), r["actos"])
    o = B.plan(m.c.precio[m.i0:], m.cfg.rinde)[0] / (m.t / B.DIA)
    a = X.adentro(m, r)
    return {"mundo": mundo, "brazo": brazo, "semilla": s, **X.medir(m), "optimo": o, "E_final": r["E_final"], "adentro": a, "invierte": r.get("invierte"),
            "horizonte": r.get("invierte", {}).get("gamma") if r.get("invierte") else None, "soltar": r["cuenta"]["soltar"]}


def luz(mundos: list[str], brazos: list[str], S) -> None:
    for m in mundos:
        for b in brazos:
            V = []
            for s in S:
                f = SAL / "luz" / m / b / f"s{s}.json"
                if not f.exists():
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.write_text(json.dumps(una(m, b, s)))
                V.append(json.loads(f.read_text()))
            i = [v["invierte"] or {} for v in V]
            print(f"{m:5s} {b:14s} segunda mitad {np.round([v['por_dia_mitades'][1] for v in V], 1)} vida {np.mean([v['por_dia'] for v in V]):6.1f} óptimo {V[0]['optimo']:.0f} ciclos {np.mean([v['ciclos_por_dia'] for v in V]):.2f}"
                  f" vacía {np.mean([v['vacia'] for v in V]):.2f} E {np.mean([v['E_final'] for v in V]):.0f} reposo {np.mean([v['adentro']['reposo'] for v in V]):.2f} soltar {np.mean([v['soltar'] for v in V]):.0f}"
                  f" juzga {[q.get('juzga') for q in i]} vuelven {[q.get('vuelven') for q in i]} repasos {[q.get('repasos_camino') for q in i]} gamma {[q.get('gamma') and round(q['gamma'], 3) for q in i]}", flush=True)


if __name__ == "__main__":
    a, b = map(int, sys.argv[4].split("-"))
    luz(sys.argv[2].split(","), sys.argv[3].split(","), range(a, b))
