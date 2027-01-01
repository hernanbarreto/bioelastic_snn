"""Los mundos propios de las piezas del escalón siguiente, que mundos.py no tiene. Importarlo los agrega a mundos.SUELTOS.

    espejo   Atrapar, se invierten los controles y vuelven: lo de cambio_espejo, y las caídas con el juego ya dominado (duda y grupo)
    viento   Atrapar con un viento que corre la paleta a la izquierda un paso de cada dos: hay que ir a la derecha muchas más veces (cuna)
    tras     cuánto más tarda en dominar un juego después de haber vivido otro que recién nacida (curiosa)
"""
from __future__ import annotations

import math

import mundos as M  # noqa: I001  primero: prepara el entorno del núcleo antes de NumPy
import numpy as np

from bioelastic.mundo import nucleo

X = M.X
JUEGOS = ("atrapar", "bajo", "carro", "montana")        # Acrobot no está en las vidas de varios juegos
NUEVO = {"atrapar": {"juego": "atrapar", "racha": 40, "tope": 40_000}}


def espejo(c: str, s: int) -> dict:
    K = X.criterios()
    at = {"juego": "atrapar", "racha": 40, "tope": 40_000, "quedarse": 10_000}
    K["desafios"].update(propio=at, cambiado={**at, "tope": 20_000, **M.CAMBIO["espejo"]})
    K["guiones"]["cambio"] = {"fases": ["propio", "cambiado", "propio"], "examen": 4000, "examen_anota": True}
    r, out, todas = X.vivir_motor("cambio", c, s, K), {}, 0
    for n, f in zip(("primera", "cambio", "volver"), r["fases"]):
        i = f["intentos"]
        d = i.find("1" * 40)
        fin = i[d + 40:] if d >= 0 else ""
        k = sum(fin[j:j + 40].count("1") < 34 for j in range(0, len(fin) - 39, 40))
        todas += k
        out.update({f"{n}_40": i[:40].count("1") / 40, f"{n}_caidas": k})
    return {"caidas": float(todas), **out, **{"sabe_" + k: v["acierto"] for k, v in r["sabe_final"].items()}}


def viento(c: str, s: int) -> dict:
    from bioelastic.mundo.atrapar import ConfigAtrapar
    T, racha, examen = M.JUEGOS["atrapar"]
    r = nucleo.vida("atrapar", s, T, cerebro=M.cerebro(c, "atrapar"), cfg=ConfigAtrapar(viento=2), examen=examen)
    d = M.dominio(M.aciertos("atrapar", r, r["cfg"]), [e[1] for e in r["episodios"]], T, racha)
    return {**d, "sabe": float(np.mean(M.aciertos("atrapar", r["examen"]["mejor"], r["cfg"]) or [0.0]))}


def pares(s: int) -> list[tuple[str, str]]:
    """Cuatro de los doce pares (antes, después): cada juego una vez en cada lugar, y en tres semillas seguidas están los doce."""
    return [(JUEGOS[i], JUEGOS[(i + 1 + s % 3) % 4]) for i in range(4)]


def tras(c: str, s: int) -> dict:
    K = X.criterios()
    K["desafios"].update(NUEVO)
    guiones = {**{b: [b] for b in JUEGOS}, **{f"{a}>{b}": [a, b] for a, b in pares(s)}}
    dom = {}
    for n, g in guiones.items():
        K["guiones"][n] = {"fases": [dict(de=x, quedarse=5000 if k < len(g) - 1 else 0) for k, x in enumerate(g)], "examen": 0}
        dom[n] = float(X.hasta_dominar(X.vivir_motor(n, c, s, K)["fases"][-1], K))
    veces = [math.log(dom[f"{a}>{b}"] / dom[b]) for a, b in pares(s)]
    return {"estorba": float(np.mean(veces)), "nueva": float(np.mean([math.log(dom[b]) for b in JUEGOS])), "despues": float(np.mean([math.log(dom[f"{a}>{b}"]) for a, b in pares(s)]))}


M.SUELTOS.update(espejo=espejo, viento=viento, tras=tras)
M.MENOS |= {"caidas", "primera_caidas", "cambio_caidas", "volver_caidas", "estorba", "nueva", "despues"}
M.PROPORCION |= {"primera_40"}
