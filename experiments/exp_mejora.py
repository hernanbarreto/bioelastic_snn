"""Seguir mejorando lo que sabe: ¿reemplaza a la red vigente? (experiments/mejora_criterios.json; bioelastic/mundo/ramas.py y practica.py).

    python experiments/exp_mejora.py correr [mundo]      # lo que falta, por semilla; retoma. Con BIOELASTIC_NUCLEO=1
    python experiments/exp_mejora.py leer
"""
from __future__ import annotations

import sys

import exp_desafios as X
import exp_ver as V

V.CRIT = X.RAIZ / "experiments" / "mejora_criterios.json"
V.SALIDA = X.RAIZ / "results" / "mejora"
FORMA = "suf_ram_ver_dir"
PERDIDAS = {"secuencia": ("visitas_bajo", "dominar_alto"), "quietud_carro": ("acierto",), "pong": ("nivel", "tasa_final")}


def refutaciones(o: dict, c: str = FORMA) -> dict[str, bool]:
    """que_la_refuta, tal como está escrito en los criterios."""
    e = lambda b, m, k: o[f"{c} contra {b}"][m][k]["estado"]  # noqa: E731
    ganado = [("secuencia", "carro_tras_los_nuevos"), ("secuencia", "energia_de_aprender_en_visitas"),
              *(("calle", k) for k in ("dominar_el_cruce", "primeros_40_al_volver", "volver_a_dominar"))]
    r = o[f"{c} contra suf_ram_ver"]["resumen"]
    return {"pierde_lo_ganado": any(e("duerme", *x) != "gana" for x in ganado),
            "no_arregla": any(e("duerme", m, k) == "daña" for m, K in PERDIDAS.items() for k in K),
            "la_practica_sobra": not r["gana"] or bool(r["daña"])}


V.FORMAS, V.refutaciones = (FORMA,), refutaciones

if __name__ == "__main__":
    {"correr": V.correr, "leer": V.leer}[sys.argv[1]](*sys.argv[2:])
