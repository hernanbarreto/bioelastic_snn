"""Confirmación de W4 con el núcleo en Rust, aparte de la medición preinscrita (README 6.35).

    PIEZA=sil FORMA=sus python experiments/confirmar_sustento_w4.py verificar   # tres vidas largas de cada brazo, contra la referencia
    PIEZA=sil FORMA=sus python experiments/confirmar_sustento_w4.py             # 272 pares, los dos brazos corridos de nuevo

Las 136 semillas de la medición y las 136 de la ampliación, con los dos brazos nuevos: las vidas de W4 guardadas se corrieron con otro orden de
sumas del BLAS y no se parean con estas. La lectura es la misma de sustento_medicion.json. Vidas en results/progreso/w4_nucleo/.
"""
import json
import os
import sys

import con_nucleo

con_nucleo.preparar_entorno()

import medir_silencio as M  # noqa: E402

N = M.C._necesidad()
N.SALIDA = M.P.SALIDA / "w4_nucleo"
SEM = [*range(*M.SEM["w4"]["primera"]), *range(*M.SEM["w4"]["ampliacion"])]


def correr(semillas) -> None:
    M.P.w4(["base", "sus"], semillas, sueno=M.SUENO_DEFECTO)


def verificar() -> None:
    from verificar_nucleo import diferencias
    casa, out = N.SALIDA, {}
    for motor in ("0", "1"):
        os.environ["BIOELASTIC_NUCLEO"] = motor
        N.SALIDA = casa / f"verificar_{motor}"
        correr(SEM[:3])
    for c in ("base", "sus"):
        for s in SEM[:3]:
            a, b = (json.loads((casa / f"verificar_{k}" / f"{N.PREFIJO}_{c}_s{s}.json").read_text()) for k in "01")
            # el núcleo no emite estos dos campos, que solo describen el sueño
            out[f"{c}_s{s}"] = [x for x in diferencias(a, b) if "/cambio_sinaptico_" not in x]
            print(c, s, "igual" if not out[f"{c}_s{s}"] else out[f"{c}_s{s}"][:6], f"cpu {a['cpu_s']:.1f} {b['cpu_s']:.2f}", flush=True)
    M.C._guardar(casa / "verificacion.json", out)


def informe() -> None:
    out = {}
    for nombre, conf in (("primera", SEM[:136]), ("total", SEM)):
        todas = M.vidas
        M.vidas = lambda mundo, cond, _s=set(conf): {s: v for s, v in todas(mundo, cond).items() if s in _s}
        try:
            out[nombre] = M.analizar("w4")
        finally:
            M.vidas = todas
        print(nombre, json.dumps(out[nombre], ensure_ascii=False, indent=1))
    M.C._guardar(M.P.SALIDA / "confirmacion_sustento_w4.json", out)


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior("0.3.0")      # medido contra ese default (README 6.37)
    if sys.argv[1:] == ["verificar"]:
        verificar()
    else:
        correr(SEM)
        informe()
