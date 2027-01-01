"""Los mundos donde se mide una versión: qué se vive en cada uno, con qué semilla y qué se mide. Los guiones, en mundos.json.

    correr(mundo, semillas, condiciones, carpeta)      una vida por archivo, en <carpeta>/<mundo>/<condición>/s<semilla>.json; retoma
    datos(mundo, condición, semillas, carpeta)         las guardadas
    medidas(mundo, vidas)                              {medida: (valor por semilla, signo, si es una proporción)}

Una condición son los argumentos del cerebro, por nombre, en CONDICIONES: «0.8.0» es el default, sin argumentos; «0.7.0», con DEFECTO_070.

w4          supervivencia, 30 000 pasos                       carro, montana, montana_lenta, acrobot, atrapar, pong      un juego toda la vida
secuencia   cinco desafíos y cuatro rondas de visitas         calle       Pong, una regla cambiada en una zona, y la de antes
familia     Atrapar, CartPole y Pong en líneas nuevas, con un símbolo común; familia_muda, sin él
familia_espejo_viva      Atrapar, su espejo, Pong, y vuelven Atrapar y Pong con la red viva; familia_espejo_vuelven, los tres
alterna     Atrapar con los mandos derechos e invertidos, tres veces cada uno; queda, el cuerpo queda invertido
cambio_X    Atrapar, lo mismo con los actos cambiados, y como antes; pong_X, en Pong
quietud     un desafío dominado y mucho tiempo igual          elegir      Atrapar y Esquivar piden lo contrario, y llega un tercero
buscar      un blanco en dos dimensiones                      esquivar, sesion (Pong, 20 minutos) y breakout
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import replace
from pathlib import Path

ENTORNO = {"OPENBLAS_CORETYPE": "Haswell", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
if "numpy" in sys.modules and any(os.environ.get(k) != v for k, v in ENTORNO.items()):
    raise RuntimeError("mundos.py va antes de importar NumPy: el núcleo repite la referencia solo en ese entorno")
# con_mapa: además examina a la copia con los actos que cada juego de verdad tiene. solas: cada rama guardada, sola
os.environ.update(ENTORNO, BIOELASTIC_CON_MAPA="1", BIOELASTIC_SOLAS="1")
os.environ.setdefault("BIOELASTIC_NUCLEO", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import examen as EX  # noqa: E402
import exp_desafios as X  # noqa: E402
import numpy as np  # noqa: E402

from bioelastic.mundo import nucleo  # noqa: E402
from bioelastic.mundo.cerebro import DEFECTO_070  # noqa: E402

P_SPK, P_SYN = 1.0e-6, 4.0e-8
CONDICIONES = X.CONDICIONES
CONDICIONES.update({"0.7.0": dict(DEFECTO_070), "0.8.0": {}})
FIRMA: dict = {}                                    # lo que se agrega a cada vida guardada
VIVA, VUELVEN, QUEDA, ALTERNA = "familia_espejo_viva", "familia_espejo_vuelven", "queda", "alterna"
# los pasos de la vida, la racha con que se domina y cuánto juega al final la copia congelada
JUEGOS = {"carro": (50_000, 10, 10_000), "montana": (100_000, 10, 4_000), "acrobot": (200_000, 10, 5_000), "atrapar": (50_000, 40, 2_000), "pong": (150_000, 60, 8_000)}
CAMBIO = {"espejo": {"actos": [2, 1, 0]}, "par": {"actos": [1, 0, 2]}, "ciclo": {"actos": [1, 2, 0]}, "doble": {"doble": True}}
ESQUIVAR = {"juego": "atrapar", "esquiva": True, "racha": 40, "pasos": 50_000, "nombre": "esquivar"}
# lo que conviene que baje, y lo que es una proporción, en las medidas de los mundos que guardan medidas y no la vida entera
MENOS = {"domina", "domina_cambio", "volver", "gasto", "falla_despues", "fallos", "muere", "muere_temprano", "muere_al_destete"}
PROPORCION = {"sostiene", "llega", "sabe", "sabe_azar", "acierto_final", "cambio_40", "cambio_final", "volver_40"}


def guardar(f: Path, d: dict) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    f.with_suffix(".tmp").write_text(json.dumps({**d, **FIRMA}, ensure_ascii=False, default=float))
    f.with_suffix(".tmp").replace(f)


def cerebro(c: str, m: str) -> dict:
    return X.con_cuerpo(CONDICIONES[c], m)


# ---------------------------------------------------------------------- un juego toda la vida
def dominio(aciertos, t, T: int, racha: int) -> dict:
    """aciertos: 1 o 0 por intento, en orden; t: el paso en que terminó cada uno."""
    a, t = np.asarray(aciertos, int), np.asarray(t, float)
    c, k = 0, None
    for i, x in enumerate(a):
        c = c + 1 if x else 0
        if c == racha:
            k = i
            break
    fin = a[t > 0.8 * T]
    return {"domina": float(T if k is None else t[k]), "llega": float(k is not None), "falla_despues": float(1 - a[k + 1:].mean()) if k is not None and k + 1 < len(a) else 1.0,
            "sostiene": float(k is not None and len(fin) > 0 and bool(fin.all())), "acierto_final": float(fin.mean()) if len(fin) else 0.0}


def aciertos(m: str, r: dict, cfg: dict) -> list[bool]:
    """Los intentos de un tramo, en orden."""
    if m == "pong":
        return [e[1] == 1 for e in r["eventos"]]
    ok = {"carro": lambda e: not e[4] and e[3] >= cfg["limite"], "montana": lambda e: e[4], "acrobot": lambda e: e[4], "atrapar": lambda e: e[2] > 0}[m]
    return [bool(ok(e)) for e in r["episodios"]]


def juego(m: str, c: str, s: int) -> dict:
    """La vida y, al final, lo que sabe congelada, en una sola corrida."""
    from bioelastic.mundo.montana import ConfigMontana
    from bioelastic.mundo.pong import ConfigPong
    base, lenta = m.removesuffix("_lenta"), 4 if m.endswith("_lenta") else 1
    T, racha, examen = JUEGOS[base]
    cfg = replace(ConfigPong(), evolucion_desde=50_000) if m == "pong" else ConfigMontana(lentitud=4) if lenta > 1 else None
    r = nucleo.vida(base, s, lenta * T, cerebro=cerebro(c, m), cfg=cfg, examen=lenta * examen)
    if m == "pong":
        ev = [e for e in r["eventos"] if e[0] <= 50_000]                 # sostener se mide con la dificultad fija; el nivel, después
        out = {**dominio([e[1] == 1 for e in ev], [e[0] for e in ev], 50_000, racha), "nivel": float(r["nivel_final"])}
    else:
        out = {**dominio(aciertos(base, r, r["cfg"]), [e[1] for e in r["episodios"]], lenta * T, racha), "retorno": float(np.mean([e[2] for e in r["episodios"][-100:]]))}
    for x, nombre in (("mejor", "sabe"), ("azar", "sabe_azar")):
        A = aciertos(base, r["examen"][x], r["cfg"])
        out[nombre] = float(np.mean(A)) if A else 0.0
    h = [x[1] for x in r.get("ramas") or ()]
    return {**out, "gasto": P_SPK * r["spikes_por_paso"] + P_SYN * r["sinapsis_por_paso"], "E": float(r["E_final"]), "cambios": h.count("actos"), "tanteos": h.count("tantea")}


def w4(c: str, s: int) -> dict:
    import exp_necesidad as XN
    r = XN.vida("mundo_w4", s, EX.condicion_w4({"cerebro": cerebro(c, "w4")}, "mundo_w4"))
    t, x = float(r["vida"]), r["acierto_por_tipo"]
    return {"vida": t, "anticipacion": r["pred_real_acierto"], "reglas_nuevas": x["nueva"] if x and x.get("n_nueva", 0) >= 200 and x.get("nueva") is not None else float("nan"),
            "gasto": (P_SPK * r["spikes"] + P_SYN * r["sinapsis"]) / r["vida"], "muere": float(t < 30_000), "muere_temprano": float(t < 10_000), "muere_al_destete": float(4_000 < t <= 5_000)}


def final(I: list[int], t: list[int], pasos: float) -> dict:
    """El acierto en el último quinto de 50 000 pasos, y si lo terminó sin fallos."""
    f = [x for x, b in zip(I, t) if b > 40_000]
    return {"acierto_final": float(np.mean(f)), "sin_fallos": float(all(f)), "intentos": float(len(I)), "pasos": float(pasos)}


def esquivar(c: str, s: int) -> dict:
    f = nucleo.vidas_desafios([nucleo.pedido_desafios([ESQUIVAR], 1, {"esquivar": ESQUIVAR}, s, cerebro(c, "atrapar"))])[0]["fases"][0]
    I = [int(x) for x in f["intentos"]]
    return final(I, [9 * (i + 1) for i in range(len(I))], f["t_racha"].get("40", 50_000))          # cada caída dura 9 pasos


def buscar(c: str, s: int) -> dict:
    """Dos ejes: los actos que se oponen los dice el cuerpo de buscar, no el de los otros juegos. Lo domina con 80 aciertos en 100 intentos."""
    from bioelastic.mundo.buscar import Interfaz
    E = nucleo.vida("buscar", s, 50_000, cerebro={**CONDICIONES[c], "marco_ejes": tuple(Interfaz.OPUESTOS), "marco": 3.0})["episodios"]
    I = [int(e[2] > 0) for e in E]
    i = next((i for i in range(99, len(I)) if sum(I[i - 99:i + 1]) >= 80), None)
    return final(I, [e[1] for e in E], 50_000 if i is None else E[i][1])


def sesion(c: str, s: int) -> dict:
    """Los primeros 20 minutos de Pong: lo que pasa entre el 5 y el 20."""
    from bioelastic.mundo.pong import metricas, recortar
    q = metricas(recortar(nucleo.vida("pong", s, 10_000, cerebro=cerebro(c, "pong")), 10_000))["resto"]
    return {"largo": q["largo_medio"], "tasa": q["tasa_golpe"], "golpes": q["golpes"], "errores": q["errores"]}


def breakout(c: str, s: int) -> dict:
    from exp_bateria import _criterios, metricas_vida
    q = metricas_vida("breakout", nucleo.vida("breakout", s, 200_000, cerebro=cerebro(c, "breakout")), _criterios())
    return {"ladrillos": q["final"], "criterio": float(q["llega"]), "pasos": q["pasos_hasta"], "episodios": q["episodios"]}


def cambio(m: str, c: str, s: int) -> dict:
    """Un juego, el mismo con los actos cambiados, y como antes. Sin aviso, y sin que nada se vea distinto."""
    donde, cual = m.split("_")
    K = X.criterios()
    at = {"juego": "atrapar", "racha": 40, "tope": 40000, "quedarse": 10000} if donde == "cambio" else {**K["desafios"]["bajo"], "tope": 40000}
    K["desafios"].update(propio=at, cambiado={**at, "tope": at["tope"] // 2, **CAMBIO[cual]})
    K["guiones"]["cambio"] = {"fases": ["propio", "cambiado", "propio"], "examen": 4000, "examen_anota": True}
    r = X.vivir_motor("cambio", c, s, K)
    P = r["fases"]
    prim = [float(np.mean([int(x) for x in p["intentos"][:40]])) for p in P]
    h = [x[1] for x in r.get("ramas") or ()]
    return {"primera_40": prim[0], "cambio_40": prim[1], "cambio_final": float(np.mean([int(x) for x in P[1]["intentos"][-200:]])), "domina_cambio": float(X.hasta_dominar(P[1], K)),
            "volver_40": prim[2], "volver": float(X.hasta_dominar(P[2], K)), **{"sabe_" + k: v["acierto"] for k, v in r["sabe_final"].items()},
            "cambios": h.count("actos"), "tanteos": h.count("tantea")}


SUELTOS = {"w4": w4, "esquivar": esquivar, "buscar": buscar, "sesion": sesion, "breakout": breakout}


def vida(m: str, c: str, s: int) -> dict:
    """Lo que se guarda de una vida: entera en los guiones, y en los demás mundos, sus medidas."""
    if m in X.criterios()["guiones"]:
        return X.vivir_motor(m, c, s)
    return SUELTOS[m](c, s) if m in SUELTOS else juego(m, c, s) if m.removesuffix("_lenta") in JUEGOS else cambio(m, c, s)


# ---------------------------------------------------------------------- elegir qué experiencia sirve: la red llega a un tercer juego según lo que vivió
# de qué red llega cada una, según el tercero. A: vivió atrapar; S: esquivar; AS: las dos, atrapar primero
DE = {"atrapar'": {"nueva": "nueva", "techo": "A", "piso": "S", "ayuda ultima": "SA", "estorba ultima": "AS"},
      "esquivar'": {"nueva": "nueva", "techo": "S", "piso": "A", "ayuda ultima": "AS", "estorba ultima": "SA"},
      "pong'": {"nueva": "nueva", "techo": "A", "piso": "S", "ayuda ultima": "SA", "estorba ultima": "AS"}}


def llegadas(s: int) -> list[dict]:
    """Cada experiencia en sus propias líneas del ojo, alternadas por semilla; el tercero, en otras que nadie encendió. Sin símbolo."""
    K = X.criterios()
    E, (la, ls) = K["elegir"], (0, 20) if s % 2 else (20, 0)
    d = lambda n, **k: dict(juego="atrapar", mudo=True, nombre=n, tope=E["tope"], racha=E["racha"], **k)  # noqa: E731
    a, e = d("atrapar", desde=la, quedarse=E["quedarse"]), d("esquivar", desde=ls, esquiva=True, quedarse=E["quedarse"])
    tercero = {"atrapar'": d("atrapar'", desde=44, quedarse=0), "esquivar'": d("esquivar'", desde=44, quedarse=0, esquiva=True),
               "pong'": dict(K["desafios"]["pong' mudo"], nombre="pong'", quedarse=0)}
    return [dict(nombre=f"pasado {g}", de=de, guarda=g, desafio=x, semilla=s + 100_000 * k, detalle=True)
            for g, de, x, k in (("A", "nueva", a, 1), ("S", "nueva", e, 1), ("AS", "A", e, 2), ("SA", "S", a, 2))] + \
           [dict(nombre=f"{de} -> {n}", de=de, desafio=x, semilla=s + 300_000, detalle=True) for n, x in tercero.items() for de in ("nueva", "A", "S", "AS", "SA")]


def _elegir(S, C, sal: Path) -> None:
    """Las llegadas de una semilla comparten el pasado: se corren de a cuatro semillas y quedan en un archivo por condición."""
    for i in range(0, len(S), 10):
        for c in C:
            f = sal / "elegir" / f"{c}.jsonl"
            f.parent.mkdir(parents=True, exist_ok=True)
            hecho = {json.loads(x)["semilla"] for x in f.read_text().splitlines()} if f.exists() else set()
            falta = [s for s in S[i:i + 10] if s not in hecho]
            for j in range(0, len(falta), 4):
                L = [llegadas(s) for s in falta[j:j + 4]]
                nombres = [[x.pop("nombre") for x in q] for q in L]                  # los nombres no van al núcleo
                P = [nucleo.pedido_cadena(q, s, cerebro=CONDICIONES[c], examen=3000) for s, q in zip(falta[j:j + 4], L)]
                with f.open("a") as h:
                    for s, n, R in zip(falta[j:j + 4], nombres, nucleo.cadenas(P)):
                        h.write(json.dumps({"semilla": s, "R": dict(zip(n, R))}) + "\n")


# ---------------------------------------------------------------------- correr y leer
def correr(m: str, S, C, sal: Path) -> None:
    if m == "elegir":
        return _elegir(list(S), C, sal)
    for s in S:
        for c in C:
            f = sal / m / c / f"s{s}.json"
            if not f.exists():
                guardar(f, vida(m, c, s))
                print(m, c, s, flush=True)


def datos(m: str, c: str, S, sal: Path) -> dict:
    """Las vidas de esa condición, por semilla."""
    if m == "elegir":
        f = sal / m / f"{c}.jsonl"
        R = {r["semilla"]: r["R"] for r in map(json.loads, f.read_text().splitlines())} if f.exists() else {}
        return {s: R[s] for s in S if s in R}
    return {s: json.loads(f.read_text()) for s in S if (f := sal / m / c / f"s{s}.json").exists()}


def cambios(m: str, r: dict) -> int:
    """Cuántas veces creyó que sus actos hacían otra cosa."""
    return sum(x[1] == "actos" for x in r["ramas"]) if "ramas" in r else r.get("cambios", 0)


def primeros(r: dict, k: int, n: int) -> float:
    return float(np.mean([int(x) for x in r["fases"][k]["intentos"][:n]]))


def _secuencia(r: dict, K: dict) -> dict:
    F, hasta = r["fases"], lambda f: float(X.hasta_dominar(f, K))
    I, V = "".join(f["intentos"] for f in F), F[5:]
    out = {"pasos_hasta_dominar_las_cinco": (sum(map(hasta, F[:5])), -1, False), "acierto_en_la_vida": (I.count("1") / len(I), 1, True),
           "sabe_al_final": (float(np.mean([v["acierto"] for v in r["sabe_final"].values()])), 1, True), "gasto_de_aprender": (sum(f["energia_aprender"] for f in F), -1, False),
           "acierto_en_las_visitas": (float(np.mean([f["acierto"] for f in V])), 1, True)}
    for x in ("carro", "bajo", "alto"):
        out[f"visitas_{x}"] = (float(np.mean([f["acierto"] for f in V if f["nombre"] == x])), 1, True)
        out[f"final_{x}"] = (r["sabe_final"][x]["acierto"], 1, True)
        out[f"dominar_{x}"] = (hasta(X.fase(r, x)), -1, False)
    return {**out, "carro_tras_los_nuevos": (X.fase(r, "alto")["sabe"]["carro"]["acierto"], 1, True), "energia_de_aprender_en_visitas": (sum(f["energia_aprender"] for f in V), -1, False),
            "domina": (sum(map(hasta, F[:5])), -1, False), "visitas": (float(np.mean([out[f"visitas_{x}"][0] for x in ("carro", "bajo", "alto")])), 1, True),
            "sostiene": (float(all(f["acierto"] == 1.0 for f in V)), 1, True)}


def _calle(r: dict, K: dict) -> dict:
    F, hasta = r["fases"], lambda f: float(X.hasta_dominar(f, K))
    p = float(np.mean(F[2]["primeros"]))
    return {"dominar_el_cruce": (hasta(F[1]), -1, False), "primeros_40_al_volver": (p, 1, True), "volver_a_dominar": (hasta(F[2]), -1, False), "domina": (hasta(F[1]), -1, False),
            "llega": (float(F[1]["domina"]), 1, True), "volver": (hasta(F[2]), -1, False), "primeros": (p, 1, False), "gasto": (sum(f["energia_aprender"] for f in F) / r["pasos"], -1, False)}


def _quietud(r: dict, K: dict) -> dict:
    """La segunda mitad del rato quieto."""
    F, q = r["fases"], [x for x in r["serie"] if x["fase"] == 1]
    q = q[len(q) // 2:]
    return {"acierto": (float(F[1]["acierto"]), 1, False), "domina": (float(X.hasta_dominar(F[0], K)), -1, False), "llega": (float(F[0]["domina"]), 1, True),
            "sostiene": (float(sum(x["fallos"] for x in q) == 0), 1, True), "fallos": (float(np.mean([x["fallos"] for x in q])), -1, False),
            "gasto": (float(np.mean([x["energia_aprender"] for x in q])), -1, False)}


def _familia(r: dict, K: dict) -> dict:
    F = r["fases"]
    d = [X.hasta_dominar(f, K) for f in F]
    return {"pasos_los_tres": (float(sum(d)), -1, False), "pasos_el_tercero": (float(d[2]), -1, False),
            "p100_el_tercero": (float(np.mean(([int(i) for i in F[2]["intentos"]] + [1] * 100)[:100])), 1, True),
            "sabe_al_final": (float(np.mean([v["acierto"] for v in r["sabe_final"].values()])), 1, True), "gasto_de_aprender": (float(sum(f["energia_aprender"] for f in F)), -1, False)}


def _vuelven(r: dict, K: dict) -> dict:
    """examen al cerrar Pong y final: la copia congelada. justo: el mismo examen, con los actos que ese juego de verdad tiene; separa «no lo sabe» de
    «empieza con el mapa equivocado»."""
    F, out = [f["nombre"] for f in r["fases"]], {}
    for k, g in enumerate(F):
        for a in (10, 40):
            out[f"{k} {g}: primeros {a}"] = (primeros(r, k, a), 1, True)
    out["pasos en dominar Pong"] = (float(X.hasta_dominar(r["fases"][2], K)), 1, False)
    de = lambda d, *q: float("nan") if q[0] not in d else d[q[0]][q[1]]  # noqa: E731
    for g in dict.fromkeys(F):
        i = int("espejo" in g or "invertido" in g)
        out[f"examen al cerrar Pong, {g}"] = (de(r["fases"][2]["sabe"], g, "acierto"), 1, True)
        out[f"   justo, {g}"] = (de(r["fases"][2]["con_mapa"], g, i), 1, True)
        out[f"examen final, {g}"] = (r["sabe_final"][g]["acierto"], 1, True)
        out[f"   final justo, {g}"] = (r["con_mapa"][g][i], 1, True)
    return {**out, "ramas": (r["ramas_guardadas"]["total"], 1, False)}


def _alterna(r: dict, K: dict) -> dict:
    return {"primera_40": (primeros(r, 0, 40), 1, True), "cambio_40": (primeros(r, 1, 40), 1, True), "vuelve_10": (np.mean([primeros(r, k, 10) for k in range(2, 6)]), 1, True),
            "vuelve_40": (np.mean([primeros(r, k, 40) for k in range(2, 6)]), 1, True), "final_derecho": (r["sabe_final"]["derecho"]["acierto"], 1, True),
            "final_invertido": (r["sabe_final"]["invertido"]["acierto"], 1, True), "ramas": (r["ramas_guardadas"]["total"], 1, False), "avisos": (cambios(ALTERNA, r), 1, False)}


MIDE = {"secuencia": _secuencia, "calle": _calle, "quietud": _quietud, "quietud_carro": _quietud, "familia": _familia, "familia_muda": _familia, "familia_espejo": _familia,
        VIVA: _vuelven, VUELVEN: _vuelven, QUEDA: _vuelven, ALTERNA: _alterna}


def p100(r: dict) -> float:
    """El acierto en los primeros 100 intentos de una llegada; lo que sigue a dominarlo cuenta como acierto."""
    I = [int(c) for c in r.get("intentos", "")] or r["primeros"]
    return float(np.mean((I + [1] * (100 - len(I)) if r["domina"] else I)[:100]))


def medidas(m: str, V: dict) -> dict:
    """medida: (valor por semilla, signo, si es una proporción)."""
    if m == "elegir":
        return {f"{n}, {q}": ({s: p100(r[f"{x} -> {n}"]) for s, r in V.items()}, 1, True) for n, de in DE.items() for q, x in de.items()}
    una = next(iter(V.values()))
    if m not in MIDE:
        ks = [k for k, v in una.items() if k not in ("cambios", "tanteos") and isinstance(v, (int, float))]
        return {k: ({s: float(r[k]) for s, r in V.items()}, -1 if k in MENOS else 1, k in PROPORCION or k.startswith("sabe_")) for k in ks}
    K = X.criterios()
    Q = {s: MIDE[m](r, K) for s, r in V.items()}
    out = {k: ({s: float(q[k][0]) for s, q in Q.items()}, signo, prop) for k, (_, signo, prop) in next(iter(Q.values())).items()}
    if MIDE[m] in (_vuelven, _alterna):
        return out
    # cada juego por separado: el promedio tapa el que se olvidó
    return {**out, **{f"sabe_al_final_{n}": ({s: r["sabe_final"][n]["acierto"] for s, r in V.items()}, 1, True) for n in una.get("sabe_final", ())}}
