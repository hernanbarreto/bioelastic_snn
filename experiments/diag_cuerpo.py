"""Diseño: qué hace cada acto es del cuerpo de ahora (ramas.cuerpo) y una sola vista no deshace un cambio (ramas.repetido), sobre version07.

    BIOELASTIC_NUCLEO=1 python experiments/diag_cuerpo.py verificar | correr|leer mundo desde hasta brazo,...
Brazos: base (hr_todo), C cuerpo, R repetido, CR los dos. Mundos: los de exp_version07.
"""
import json
import os
import sys
from pathlib import Path

os.environ["BIOELASTIC_CON_MAPA"] = "1"
import exp_version07 as V  # noqa: E402,I001
import numpy as np  # noqa: E402

T = V.X.CONDICIONES["hr_todo"]
con = lambda **k: dict(T, ramas=dict(T["ramas"], **k))  # noqa: E731
V.X.CONDICIONES.update(cu_base=T, cu_C=con(cuerpo=True), cu_R=con(repetido=True), cu_CR=con(cuerpo=True, repetido=True), cu_O=con(origen=True), cu_M=con(mapas=True), cu_S=con(termina=True), cu_MS=con(mapas=True, termina=True), cu_OS=con(origen=True, termina=True), cu_CS=con(cuerpo=True, termina=True), cu_MR=con(mapas=True, repetido=True), cu_OR=con(origen=True, repetido=True))
# Las piezas del examen (QELD: examina, llena, descansa y repartir cuando no aprende) solas y con las del mapa
SABE = dict(suficiencia={"evidencia": True, "examina": True, "llena": True, "descansa": True}, reparte_sabe=True)
V.X.CONDICIONES.update({f"cu_Q{k}": {**V.X.CONDICIONES[f"cu_{b}"], **SABE} for k, b in (("", "base"), ("M", "M"), ("S", "S"), ("MS", "MS"))})
# y además se examina antes: aunque todavía mejore, y sin esperar los 10 fallos del bloque
V.X.CONDICIONES["cu_QMSA"] = {**V.X.CONDICIONES["cu_QMS"], "suficiencia": {**SABE["suficiencia"], "mejorando": True, "ya": True}}
# y si no conoce nada de lo que ve, prueba las guardadas que alguna vez lo vieron
con_v = lambda b: {**V.X.CONDICIONES[b], "ramas": dict(V.X.CONDICIONES[b]["ramas"], vieron=True)}  # noqa: E731
V.X.CONDICIONES.update(cu_QMSAV=con_v("cu_QMSA"), cu_QMSV=con_v("cu_QMS"))
# y si junta sin fallar lo que pide la vara de siempre mientras se examina, también aprobó
V.X.CONDICIONES["cu_QMSAVC"] = {**V.X.CONDICIONES["cu_QMSAV"], "suficiencia": {**V.X.CONDICIONES["cu_QMSAV"]["suficiencia"], "cierra": True}}
# y se examina también en deuda, si falla menos que antes
V.X.CONDICIONES["cu_QMSAVCP"] = {**V.X.CONDICIONES["cu_QMSAVC"], "suficiencia": {**V.X.CONDICIONES["cu_QMSAVC"]["suficiencia"], "pobre": True}}
# y si va a aprender algo que no conoce, deja de darse por sabida
con_d = lambda b: {**V.X.CONDICIONES[b], "ramas": dict(V.X.CONDICIONES[b]["ramas"], despierta=True)}  # noqa: E731
V.X.CONDICIONES.update(cu_QMSAVCD=con_d("cu_QMSAVC"), cu_D=con_d("cu_base"))
# y la rama nueva no hereda las sospechas de mapa de la que copia
V.X.CONDICIONES["cu_QMSAVCDN"] = {**V.X.CONDICIONES["cu_QMSAVCD"], "ramas": dict(V.X.CONDICIONES["cu_QMSAVCD"]["ramas"], sin_dudas=True)}
for _k in ("mide", "calla"):
    V.X.CONDICIONES[f"cu_DN_{_k}"] = {**V.X.CONDICIONES["cu_QMSAVCDN"], "ramas": dict(V.X.CONDICIONES["cu_QMSAVCDN"]["ramas"], **{_k: True})}
# los candidatos: mide sola; con despierta; y con despierta y sin termina
con_r = lambda b, **k: {**V.X.CONDICIONES[b], "ramas": dict(V.X.CONDICIONES[b]["ramas"], **k)}  # noqa: E731
V.X.CONDICIONES.update(cu_V1=con_r("cu_QMSAVC", mide=True), cu_V2=con_r("cu_QMSAVCD", mide=True), cu_V3=con_r("cu_QMSAVCD", mide=True, termina=False))
# mide, solo si lo que ve no es lo normal de ninguna guardada
V.X.CONDICIONES.update(cu_W2=con_r("cu_V2", mira=True), cu_W3=con_r("cu_V3", mira=True))
# y si todavía mejora, el examen se aprueba solo con la vara de siempre
con_s = lambda b, **k: {**V.X.CONDICIONES[b], "suficiencia": dict(V.X.CONDICIONES[b]["suficiencia"], **k)}  # noqa: E731
V.X.CONDICIONES.update(cu_X2=con_s("cu_W2", vara=True), cu_X3=con_s("cu_W3", vara=True), cu_X2m=con_s("cu_W2", vara=True, ya=False))
V.X.CONDICIONES["cu_Z"] = V.X.CONDICIONES["cu_X2"]
V.X.CONDICIONES.update(cu_ZL=con_r("cu_Z", limpia=True), cu_ZRL=con_r("cu_Z", repetido=True, limpia=True))      # lo que ningún acto explica no tapa un cambio verdadero
# el candidato es ZL. Sin cada una de sus piezas:
V.X.CONDICIONES.update(
    cu_nove=con_r("cu_ZL", vieron=False), cu_node=con_r("cu_ZL", despierta=False), cu_nomi=con_r("cu_ZL", mide=False, mira=False), cu_noma=con_r("cu_ZL", mapas=False), cu_note=con_r("cu_ZL", termina=False),
    cu_noci=con_s("cu_ZL", cierra=False), cu_nods=con_s("cu_ZL", descansa=False), cu_noll=con_s("cu_ZL", llena=False), cu_nova=con_s("cu_ZL", vara=False), cu_nome=con_s("cu_ZL", mejorando=False),
    cu_noya=con_s("cu_ZL", ya=False), cu_nore={**V.X.CONDICIONES["cu_ZL"], "reparte_sabe": False})
V.X.CONDICIONES.update(cu_ZR=con_r("cu_Z", repetido=True), cu_ZRm=con_r("cu_Z", repetido=True, mide=False, mira=False), cu_ZRt=con_r("cu_Z", repetido=True, termina=False))      # una sola vista no deshace un cambio
V.X.CONDICIONES["cu_ZLe"] = con_s("cu_ZL", corta=True)        # el examen termina al abrir una guardada (suficiencia.py, corta)
con_g = lambda b: {**V.X.CONDICIONES[b], "sueno": {**V.X.CONDICIONES[b]["sueno"], "solo_aprende": True}}  # noqa: E731
V.X.CONDICIONES.update(cu_ZLg=con_g("cu_ZL"), cu_ZLeg=con_g("cu_ZLe"))        # lo que ya sabe no se repasa (cerebro.py, solo_aprende)
V.X.CONDICIONES.update(cu_ZLc=con_r("cu_ZL", curiosa=True), cu_ZLegc=con_r("cu_ZLeg", curiosa=True))        # lo que no se ve como nada guardado es todo desconocido (ramas.py, curiosa)
V.X.CONDICIONES.update(cu_ZLi=con_r("cu_ZL", insiste=True))        # la que se examina no se queda en una copia que no sabe nada (ramas.py, insiste)
VIVA = "familia_espejo_viva"                             # la familia del espejo, y al final vuelven Atrapar y Pong con la red viva
SAL = Path(V.X.RAIZ) / "results" / "cuerpo"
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


def verificar() -> None:
    from verificar_nucleo_necesaria import diferencias
    for m in ("cambio_espejo", V.VUELVE):
        K = V.criterios(V.VUELVE)
        for x in K["desafios"].values():
            if "tope" in x:
                x.update(tope=9000, quedarse=3000)
        if m == "cambio_espejo":
            continue
        K["guiones"][m]["examen"] = 500
        for b in ("cu_ZL", "cu_ZRL"):
            r = []
            for motor in "01":
                os.environ["BIOELASTIC_NUCLEO"] = motor
                v = json.loads(json.dumps(V.X.vivir_motor(m, b, 90101, K), default=float))
                for q in (v, *v["fases"]):
                    q.pop("con_mapa", None)
                r.append(v)
            d = [x for x in diferencias(*r) if "pasos_por_segundo" not in x]
            print(m, b, "igual" if not d else d[:4], [e[1] for e in r[0]["ramas"]][:16], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "verificar":
        verificar()
    else:
        m, S, B = sys.argv[2], range(int(sys.argv[3]), int(sys.argv[4])), [f"cu_{b}" for b in sys.argv[5].split(",")]
        if sys.argv[1] == "correr":
            correr(m, S, B, SAL)
        R = {b: V.datos(m, b, S, SAL) if m not in PROPIOS else {s: json.loads((SAL / m / b / f"s{s}.json").read_text()) for s in S} for b in B}
        Q = {b: medidas(m, R[b]) for b in B}
        print(f"\n== {m}, {len(S)} vidas por brazo")
        for k in Q[B[0]]:
            y = np.array([Q[B[0]][k][0][s] for s in S], float)
            f = []
            for b in B:
                x = np.array([Q[b][k][0][s] for s in S], float)
                d = x - y
                e = 2.28 * np.nanstd(d, ddof=1) / len(S) ** 0.5
                f.append(f"{b[3:]} {np.nanmean(x):.4g}" + ("" if b == B[0] else f" ({np.nanmean(d):+.3g} ± {e:.2g}{'*' if abs(np.nanmean(d)) > e else ''})"))
            print(f"   {k:52s}", "  ".join(f))
