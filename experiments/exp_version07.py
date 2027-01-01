"""Ubicarse, elegir y los actos, solos y juntos, sobre la red del escalón 1 (experiments/version07_criterios.json; registro 6.41 y 6.43).

    exp_version07.py correr mundo [primera|ampliacion] | leer mundo [primera|ampliacion] | w4 | medir mundo a b carpeta brazo,...

Con BIOELASTIC_NUCLEO=1. Una vida por archivo, en results/version07/<mundo>/<brazo>/; retoma. Solo se lee la tanda completa; la ampliación se lee junto con la primera.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import exp_mapa as M  # noqa: I001  primero: prepara el entorno del núcleo antes de NumPy
import exp_actos as A
import exp_logro as L
import numpy as np
from scipy.stats import binomtest

EN, G, T, X = M.EN, M.G, M.T, M.X
F = X.RAIZ / "experiments" / "version07_criterios.json"
CR = json.loads(F.read_text()) if F.exists() else {}
SALIDA = X.RAIZ / "results" / "version07"
GUIONES = ("familia_muda", "familia", "familia_espejo", "espejo", "secuencia", "calle", "quietud", "quietud_carro")
VUELVE = "familia_espejo_vuelve"                                          # la familia del espejo y, al final, Atrapar otra vez con la red viva
MENOS = {"domina", "domina_cambio", "volver", "gasto", "falla_despues", "fallos", "muere", "muere_temprano", "muere_al_destete"}                   # lo que conviene que baje, en las medidas de los juegos sueltos y los permutados
PROPORCION = {"sostiene", "llega", "sabe", "sabe_azar", "acierto_final", "cambio_40", "cambio_final", "volver_40"}
A.brazo = A.J.brazo = lambda c: dict(X.CONDICIONES[c])                   # los brazos son condiciones escritas enteras en exp_desafios.py


def semillas(m: str, tanda: str = "primera") -> list[int]:
    return [s for t in (("primera",) if tanda == "primera" else ("primera", "ampliacion")) for s in range(*CR["mundos"][m][t])]


def brazos(m: str) -> list[str]:
    """Los de ese mundo. El tanteo va aparte: con aparte.entra en falso no se corre, y nada de lo demás cambia."""
    otros = CR["aparte"]["brazos"] if CR["aparte"]["entra"] and m in CR["aparte"]["en"] else {}
    return [*CR["solo"].get(m, CR["brazos"]), *otros]


def pares() -> list:
    return CR["pares"] + (CR["aparte"]["pares"] if CR["aparte"]["entra"] else [])


def criterios(m: str) -> dict:
    if m != VUELVE:
        return EN.criterios(m)[1]
    K = EN.criterios("familia_espejo")[1]
    g = K["guiones"]["familia_espejo"]
    K["guiones"][VUELVE] = {**g, "fases": [*g["fases"], g["fases"][0]]}
    return K


def correr(m: str, S, B, sal: Path = SALIDA) -> None:
    if m == "elegir":
        for i in range(0, len(S), 10):
            for c in B:
                G.correr([G.cadena(s, M.llegadas(s), c) for s in S[i:i + 10]], sal / m / f"{c}.jsonl")
    elif m in (*GUIONES, VUELVE):
        X.SALIDA = sal
        X.correr(m, B, S, criterios(m))
    else:
        if m == "un_eje":                                               # dos ejes: el peso del marco se reparte
            A.brazo = A.J.brazo = lambda c: {**X.CONDICIONES[c], "marco": X.CONDICIONES[c]["marco"] / 2}
        for s in S:
            for c in B:
                f = sal / m / c / f"s{s}.json"
                if not f.exists():
                    EN._guardar(f, A.vida(CR.get("como", {}).get(m, m), c, s))


def datos(m: str, c: str, S, sal: Path = SALIDA) -> dict:
    """Las vidas de ese brazo, por semilla."""
    if m == "elegir":
        f = sal / m / f"{c}.jsonl"
        R = {r["semilla"]: r["R"] for r in map(json.loads, f.read_text().splitlines())} if f.exists() else {}
        return {s: R[s] for s in S if s in R}
    return {s: json.loads(f.read_text()) for s in S if (f := sal / m / c / f"s{s}.json").exists()}


def cambios(m: str, r: dict) -> int:
    return sum(x[1] == "actos" for x in r["ramas"]) if m in (*GUIONES, VUELVE) else r.get("cambios", 0)


def misma(m: str, a: dict, b: dict) -> bool:
    q = lambda r: {k: v for k, v in EN._limpia(r).items() if k not in ("cambios", "tanteos")}  # noqa: E731
    return q(a) == q(b)


def medidas(m: str, V: dict) -> dict:
    """medida: (valor por semilla, signo, si es una proporción)."""
    if m == "elegir":
        return {f"{n}, {q}": ({s: G.medidas(r[f"{x} -> {n}"])["p100"] for s, r in V.items()}, 1, True) for n, D in M.DE.items() for q, x in D.items()}
    if m == VUELVE:
        n = lambda r, k, a: float(np.mean([int(x) for x in r["fases"][k]["intentos"][:a]]))  # noqa: E731
        e = lambda r, j: float(r["fases"][2]["sabe"][j]["acierto"])  # noqa: E731
        una = {"volver_40": lambda r: n(r, 3, 40), "volver_10": lambda r: n(r, 3, 10), "primera_40": lambda r: n(r, 0, 40), "vuelve_sabiendo": lambda r: float(n(r, 3, 40) >= 0.8),
               "volver_menos_primera": lambda r: n(r, 3, 40) - n(r, 0, 40), "examen_atrapar": lambda r: e(r, "atrapar mudo"), "examen_espejo": lambda r: e(r, "atrapar espejo mudo")}
        out = {k: ({s: g(r) for s, r in V.items()}, 1, k != "volver_menos_primera") for k, g in una.items()}
        # lo que sabe de cada juego al terminar la vida, como en los demás guiones: la primera lectura no lo traía
        return {**out, **{f"sabe_al_final_{n}": ({s: r["sabe_final"][n]["acierto"] for s, r in V.items()}, 1, True) for n in next(iter(V.values()))["sabe_final"]}}
    if m in GUIONES:
        out = T.medidas(m, V, EN.criterios(m)[1])
        if m == "calle" or m.startswith("quietud"):
            D = {s: L.medir_desafios(m, r) for s, r in V.items()}
            out.update({k: ({s: float(d[k]) for s, d in D.items()}, -1 if k in MENOS else 1, k in PROPORCION) for k in next(iter(D.values())) if k != "cambio_decide"})
        if m == "secuencia":
            D = {s: L.medir_desafios("desafios", r) for s, r in V.items()}
            out.update({k: ({s: d[k] for s, d in D.items()}, g, p) for k, g, p in (("domina", -1, False), ("visitas", 1, True), ("sostiene", 1, True))})
        # cada juego por separado: el promedio tapa el que se olvidó
        out.update({f"sabe_al_final_{n}": ({s: r["sabe_final"][n]["acierto"] for s, r in V.items()}, 1, True) for n in next(iter(V.values())).get("sabe_final", ())})                # las quietudes no llevan examen
        return out
    ks = [k for k, v in next(iter(V.values())).items() if k not in ("cambios", "tanteos") and isinstance(v, (int, float))]
    return {k: ({s: float(r[k]) for s, r in V.items()}, -1 if k in MENOS else 1, k in PROPORCION or k.startswith("sabe_")) for k in ks}


def contra(m: str, a: dict, b: dict, S) -> dict:
    A_, B_, out = medidas(m, a), medidas(m, b), {}
    for k, (x, signo, prop) in A_.items():
        if k not in B_:                                                  # un_eje anota la evidencia solo si la pieza está
            continue
        V = [s for s in S if np.isfinite(x[s]) and np.isfinite(B_[k][0][s])]
        if len(V) > 2:
            out[k] = X.comparar([x[s] for s in V], [B_[k][0][s] for s in V], signo, techo=prop)
    return out


def leer(m: str, S, B, pares, sal: Path = SALIDA) -> dict:
    V = {c: datos(m, c, S, sal) for c in B}
    if any(len(v) < len(S) for v in V.values()):
        raise SystemExit(f"{m}: falta completar la tanda {[(c, len(v), len(S)) for c, v in V.items()]}")
    out = {}
    if m == "elegir":                                                    # cada brazo contra su recién nacida
        for c in B:
            Q = medidas(m, V[c])
            for n in M.DE:
                nueva = [Q[f"{n}, nueva"][0][s] for s in S]
                v, e = (X.comparar([Q[f"{n}, {q}"][0][s] for s in S], nueva, 1, techo=True) for q in ("techo", "estorba ultima"))
                print(f"## {n}, {c}:", "NO MIDE" if v["ic"][0] <= 0 else "ELIGE" if e["ic"][0] > 0 else "NO ELIGE")
                out[f"{n}, {c}: solo la que ayuda contra recién nacida"], out[f"{n}, {c}: estorba última contra recién nacida"] = v, e
    for a, b in pares:
        if a not in V or b not in V:
            continue
        n = sum(misma(m, V[a][s], V[b][s]) for s in S) if m != "elegir" else sum(V[a][s] == V[b][s] for s in S)
        print(f"## {m}: {a} contra {b}, vidas idénticas {n} de {len(S)}")
        if n < len(S):
            out.update({f"{k}: {a} contra {b}": v for k, v in contra(m, V[a], V[b], S).items()})
        N = {s: cambios(m, V[a][s]) for s in S} if m != "elegir" else {}
        if any(N.values()):                                              # dónde cambió de actos, y cuánto cuesta en esas vidas solas
            Z = [s for s in S if N[s]]
            print(f"## cambia de actos {np.mean(list(N.values())):.2f} veces por vida, en {len(Z)} de {len(S)}")
            if 2 < len(Z) < len(S) and "actos" not in b and b != "hr_todo":
                out.update({f"{k}: {a} contra {b}, solo donde cambió": v for k, v in contra(m, V[a], V[b], Z).items()})
        if m == VUELVE:                                                 # y cada brazo contra su propia primera vez
            for c in (a, b):
                Q = medidas(m, V[c])
                out[f"al volver contra la primera vez, {c}"] = X.comparar([Q["volver_40"][0][s] for s in S], [Q["primera_40"][0][s] for s in S], 1, techo=True)
        if m == "acrobot":
            x, y = (np.array([V[c][s]["retorno"] < -130 for s in S]) for c in (a, b))
            i, j = int((x & ~y).sum()), int((y & ~x).sum())
            print(f"## trabadas: {a} {x.sum()}, {b} {y.sum()}; se traban {i} y se destraban {j}, p {binomtest(i, i + j).pvalue if i + j else 1:.3f}")
    print("##", m)
    for k, v in out.items():
        T._linea(k, v)
    return out


def w4() -> None:
    """Antes de seguir: las vidas de W4 tienen que ser las mismas en todos los brazos. Si no, se detiene y se mira qué manda version07_criterios.json."""
    S, V = semillas("w4"), {c: datos("w4", c, semillas("w4")) for c in brazos("w4")}
    if any(len(v) < len(S) for v in V.values()):
        raise SystemExit("w4: falta completar la tanda")
    otras = {c: n for c, v in V.items() if (n := sum(not misma("w4", v[s], V["hr"][s]) for s in S))}
    if otras:
        raise SystemExit(f"w4: vidas distintas de hr, por brazo: {otras}. Se detiene")
    print(f"w4: {len(S)} vidas idénticas en los {len(V)} brazos")


if __name__ == "__main__":
    que, m = (sys.argv + ["", ""])[1:3]
    if que == "w4":
        w4()
    elif que == "medir":                                                   # diseño: semillas y brazos a mano
        a, b, sal, B = int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5]), sys.argv[6].split(",")
        leer(m, list(range(a, b)), B, [(x, y) for i, y in enumerate(B) for x in B[i + 1:]], sal)
    else:
        tanda = sys.argv[3] if len(sys.argv) > 3 else "primera"
        S, B = semillas(m, tanda), brazos(m)
        if que == "correr":
            if m == "un_eje" and CR["un_eje_peso_repartido"]["espera"]:
                raise SystemExit("un_eje espera el peso del marco repartido entre los ejes (version07_criterios.json, un_eje_peso_repartido)")
            correr(m, S, B)
        else:
            EN._guardar(SALIDA / f"informe_{m}_{tanda}.json", leer(m, S, B, pares()))
