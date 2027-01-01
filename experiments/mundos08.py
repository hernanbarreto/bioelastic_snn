"""Los mundos de la confirmación de la 0.8.0: los de exp_version07.py, cuatro guiones donde el cuerpo cambia o los juegos vuelven con la red viva, y los sueltos.

    correr(mundo, semillas, condiciones, carpeta) y medidas(mundo, vidas): los de guion.    vida(mundo, condición, semilla): w4, buscar y esquivar.
Una condición son los argumentos del cerebro, por nombre, en CONDICIONES.
"""
from __future__ import annotations

import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
os.environ.update(BIOELASTIC_CON_MAPA="1", BIOELASTIC_SOLAS="1")
import con_nucleo  # noqa: E402

con_nucleo.preparar_entorno()

import exp_conjunta as J  # noqa: E402,I001
import exp_version07 as V  # noqa: E402
import numpy as np  # noqa: E402

from bioelastic.mundo.cerebro import DEFECTO_070  # noqa: E402

CONDICIONES = V.X.CONDICIONES
CONDICIONES.update({"0.7.0": dict(DEFECTO_070), "0.8.0": {}})
brazo = lambda b: dict(CONDICIONES[b])  # noqa: E731
J.brazo = V.A.brazo = V.A.J.brazo = brazo
VIVA = "familia_espejo_viva"                             # la familia del espejo, y al final vuelven Atrapar y Pong con la red viva
ALTERNA = "alterna"                                    # dos cuerpos que se turnan: Atrapar derecho e invertido, tres veces cada uno
_correr, _medidas = V.correr, V.medidas


def viva() -> dict:
    K = V.criterios(V.VUELVE)
    K["guiones"][VIVA] = {**K["guiones"][V.VUELVE], "fases": [*K["guiones"][V.VUELVE]["fases"], "pong' mudo"]}
    return K


QUEDA = "queda"                                        # el cuerpo queda invertido de verdad: Atrapar, y desde ahí todo invertido: Atrapar, Pong en líneas nuevas, y vuelven los dos


def queda() -> dict:
    K = V.criterios(V.VUELVE)
    D = K["desafios"]
    D["pong invertido"] = {**D["pong' mudo"], "actos": [2, 1, 0]}
    K["guiones"][QUEDA] = {**K["guiones"][V.VUELVE], "fases": ["atrapar mudo", "atrapar espejo mudo", "pong invertido", "atrapar espejo mudo", "pong invertido"]}
    return K


def guion() -> dict:
    K = V.X.criterios()
    at = {"juego": "atrapar", "racha": 40, "tope": 40000, "quedarse": 5000}
    K["desafios"].update(derecho=at, invertido={**at, "actos": [2, 1, 0]})
    K["guiones"][ALTERNA] = {"fases": ["derecho", "invertido"] * 3, "examen": 4000}
    return K


def vuelven() -> dict:
    """La familia del espejo, y al final vuelven los tres con la red viva."""
    K = V.criterios(V.VUELVE)
    K["guiones"][VUELVEN] = {**K["guiones"][V.VUELVE], "fases": ["atrapar mudo", "atrapar espejo mudo", "pong' mudo", "atrapar espejo mudo", "atrapar mudo", "pong' mudo"]}
    return K


VUELVEN = "familia_espejo_vuelven"
PROPIOS = {ALTERNA: guion, VIVA: viva, QUEDA: queda, VUELVEN: vuelven}


def correr(m, S, B, sal) -> None:
    if m not in PROPIOS:
        return _correr(m, S, B, sal)
    V.X.SALIDA = sal
    V.X.correr(m, B, S, PROPIOS[m]())


def medidas(m, R) -> dict:
    if m not in PROPIOS:
        return _medidas(m, R)
    if m in (VIVA, QUEDA, VUELVEN):                                         # examen_: la copia congelada al cerrar Pong; final_: la copia congelada al terminar la vida
        q = lambda k, a: lambda r: float(np.mean([int(x) for x in r["fases"][k]["intentos"][:a]]))  # noqa: E731
        F, f = PROPIOS[m]()["guiones"][m]["fases"], {}
        for k, g in enumerate(F):
            for a in (10, 40):
                f[f"{k} {g}: primeros {a}"] = q(k, a)
        f["pasos en dominar Pong"] = lambda r: float(V.X.hasta_dominar(r["fases"][2], PROPIOS[m]()))
        # justo: el mismo examen, con los actos que ese juego de verdad tiene. Separa «no lo sabe» de «empieza con el mapa equivocado»
        for g in dict.fromkeys(F):
            i = int("espejo" in g or "invertido" in g)
            f[f"examen al cerrar Pong, {g}"] = lambda r, g=g: r["fases"][2]["sabe"][g]["acierto"] if g in r["fases"][2]["sabe"] else np.nan
            f[f"   justo, {g}"] = lambda r, g=g, i=i: r["fases"][2]["con_mapa"][g][i] if g in r["fases"][2]["con_mapa"] else np.nan
            f[f"examen final, {g}"] = lambda r, g=g: r["sabe_final"][g]["acierto"]
            f[f"   final justo, {g}"] = lambda r, g=g, i=i: r["con_mapa"][g][i]
        f["ramas"] = lambda r: r["ramas_guardadas"]["total"]
        return {k: ({s: float(g(r)) for s, r in R.items()}, 1, k not in ("pasos en dominar Pong", "ramas")) for k, g in f.items()}
    n = lambda r, k, a: float(np.mean([int(x) for x in r["fases"][k]["intentos"][:a]]))  # noqa: E731
    f = {"primera_40": lambda r: n(r, 0, 40), "cambio_40": lambda r: n(r, 1, 40), "vuelve_10": lambda r: np.mean([n(r, k, 10) for k in range(2, 6)]),
         "vuelve_40": lambda r: np.mean([n(r, k, 40) for k in range(2, 6)]), "final_derecho": lambda r: r["sabe_final"]["derecho"]["acierto"],
         "final_invertido": lambda r: r["sabe_final"]["invertido"]["acierto"], "ramas": lambda r: r["ramas_guardadas"]["total"], "avisos": lambda r: sum(x[1] == "actos" for x in r["ramas"])}
    return {k: ({s: float(g(r)) for s, r in R.items()}, 1, k not in ("ramas", "avisos")) for k, g in f.items()}


def vida_suelta(m: str, b: str, s: int) -> dict:
    import bancos060 as BC
    from bioelastic.mundo import nucleo
    if m == "esquivar":
        k = J.X.con_cuerpo(brazo(b), "atrapar")
    else:                                   # dos ejes: los actos que se oponen los dice el cuerpo de buscar, no el de los otros juegos
        from bioelastic.mundo.buscar import Interfaz
        k = {**brazo(b), "marco_ejes": tuple(Interfaz.OPUESTOS), "marco": 3.0}
    if m == "esquivar":
        r = nucleo.vidas_desafios([nucleo.pedido_desafios([BC.ESQUIVAR], 1, {"esquivar": BC.ESQUIVAR}, s, k)])[0]["fases"][0]
        ok = [int(x) for x in r["intentos"]]
        q = {**BC.final(ok, [9 * (i + 1) for i in range(len(ok))], 50_000), "pasos": float(r["t_racha"].get("40", 50_000))}
    else:
        E = nucleo.vida("buscar", s, 50_000, cerebro=k)["episodios"]
        ok = [int(e[2] > 0) for e in E]
        i = next((i for i in range(99, len(ok)) if sum(ok[i - 99:i + 1]) >= 80), None)
        q = {**BC.final(ok, [e[1] for e in E], 50_000), "pasos": float(50_000 if i is None else E[i][1])}
    return {x: float(v) for x, v in q.items()}


def vida(m: str, b: str, s: int) -> dict:
    return vida_suelta(m, b, s) if m in ("buscar", "esquivar") else J.vida(m, b, s)
