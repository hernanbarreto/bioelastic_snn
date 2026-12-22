"""Criterio 3 de la etapa 4 con el default vigente en W4 (README 6.23; criterios_necesidad_e4vm.json).

vm, el default (período crítico, g3, salida en log-odds, tasa 0.3 y velocidad por modo 0.3), contra
vm_siempre, el mismo cerebro sin compuerta, en 272 semillas nuevas. Los cuatro criterios de 6.17:
energía de aprender menor, vida y anticipación no inferiores (márgenes de necesidad 4) y estabilidad.
Las vidas las corre exp_necesidad.py:

    NECESIDAD=e4vm python experiments/exp_necesidad.py correr vm,vm_siempre 4400-4671
    NECESIDAD=e4vm python experiments/exp_etapa4_vm.py
"""
from __future__ import annotations

import json
import os
import pathlib
import sys

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "experiments"))
os.environ.setdefault("NECESIDAD", "e4vm")

import exp_necesidad as XN  # noqa: E402


def veredicto(prefijo: str | None = None) -> dict | None:
    prefijo = prefijo or XN.PREFIJO
    crit = json.loads(XN.CRITERIOS.read_text())
    semillas = crit["semillas_medicion"]
    M, E4 = crit["margenes"], crit["estabilidad"]
    gp, ct = crit["principal"], crit["control"]
    R = {c: [XN._hecho(f"{prefijo}_{c}_s{s}") for s in semillas] for c in (gp, ct)}
    faltan = {c: sum(r is None for r in v) for c, v in R.items() if any(r is None for r in v)}
    if faltan:
        print("faltan vidas:", faltan)
        return None
    A, B = R[gp], R[ct]
    C = {"energia_aprender": XN.comparar(A, B, "energia_aprender_por_paso"),
         "vida_0.9": XN.comparar(A, B, factor=1 - M["vida"]), "vida": XN.comparar(A, B),
         "anticipacion": XN.comparar(A, B, "pred_real_acierto"),
         "balance_neto": XN.comparar(A, B, "balance_por_paso")}
    for k in range(3):
        pr = [(x, y) for x, y in zip(A, B) if not (np.isnan(x["pred_real_acierto_tercios"][k])
                                                   or np.isnan(y["pred_real_acierto_tercios"][k]))]
        C[f"anticipacion_tercio{k + 1}"] = XN.comparar([{**x, "t": x["pred_real_acierto_tercios"][k]} for x, _ in pr],
                                                       [{**y, "t": y["pred_real_acierto_tercios"][k]} for _, y in pr], "t")
    est = {c: [XN.estabilidad(r, tuple(E4["banda"]), E4["saturadas_max"]) for r in R[c]] for c in (gp, ct)}
    frac = {c: float(np.mean([e is not None and e["estable"] for e in v])) for c, v in est.items()}
    c1 = bool(C["energia_aprender"]["ic95"][1] < 0)
    c2 = XN.no_inferior(C["vida_0.9"], 0.0)
    c3 = XN.no_inferior(C["anticipacion"], M["anticipacion"])
    c4 = bool(frac[gp] >= E4["fraccion_vidas"])
    desc = {c: {"vida_media": float(np.mean([r["vida"] for r in L])),
                "llegan": int(sum(not r["murio"] for r in L)),
                "anticipacion": float(np.mean([r["pred_real_acierto"] for r in L])),
                "energia_aprender_por_paso": float(np.mean([r["energia_aprender_por_paso"] for r in L])),
                "compuerta_media": float(np.mean([r["compuerta_media"] for r in L])),
                "balance_neto_media": float(np.mean([r["balance_por_paso"] for r in L])),
                "fraccion_estable": frac[c]} for c, L in R.items()}
    out = {"semillas": [semillas[0], semillas[-1], len(semillas)], "tabla": desc, "comparaciones": C,
           "ahorro_energia_aprender": 1 - desc[gp]["energia_aprender_por_paso"] / desc[ct]["energia_aprender_por_paso"],
           "criterios": {"1_menos_energia": c1, "2_vida_no_inferior": c2, "3_anticipacion_no_inferior": c3,
                         "4_estabilidad": c4},
           "criterio_3_etapa_4_se_sostiene": bool(c1 and c2 and c3 and c4)}
    XN._guardar(f"{prefijo}_veredicto", out)
    print(json.dumps({k: out[k] for k in ("criterios", "criterio_3_etapa_4_se_sostiene", "ahorro_energia_aprender",
                                          "tabla")}, indent=1, default=float))
    return out


if __name__ == "__main__":
    veredicto()
