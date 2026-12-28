"""¿Por qué lo sabido no ayuda, y por qué frena? Injertos entre la red que sabe y la recién nacida (README 6.39). Diagnóstico, en Rust.

La red que aprendió Pong entra a atrapar con una parte cambiada por la de la recién nacida (rejuvenecer), y la recién nacida entra con una
parte de la que aprendió Pong (heredar). El segundo mundo es el mismo, con la misma semilla, para todas.

Uso: BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 diag_transferencia.py injertos <ojo> 40000-40060 | leer <archivo>
"""
from __future__ import annotations

import ast
import itertools
import json
import sys

import exp_desafios as X
import exp_transferencia as T
import numpy as np

from bioelastic.mundo import nucleo

SALIDA = X.RAIZ / "results" / "transferencia" / "causa"
ACCION = ["actor", "critico"]
CORTEZA = ["ocultas", "salida"]
JUNTAS = {"nada": [], "accion": ACCION, "corteza": CORTEZA, "accion+corteza": ACCION + CORTEZA, "todo": ACCION + CORTEZA + ["modos", "contadores", "sueno", "emocion"]}
SOLAS = ["actor", "critico", "ocultas", "salida", "modos", "contadores", "sueno", "emocion", "actor_ojo", "actor_comun", "actor_ocultas"]


def correr(pedidos: list[dict], f, cada: int = 4) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    hecho = {json.loads(x)["semilla"] for x in f.read_text().splitlines()} if f.exists() else set()
    P = [p for p in pedidos if p["semilla"] not in hecho]
    for i in range(0, len(P), cada):
        for p, R in zip(P[i:i + cada], nucleo.cadenas(P[i:i + cada])):
            with f.open("a") as h:
                h.write(json.dumps({"semilla": p["semilla"], "R": {n: r for n, r in zip(p.nombres, R)}}) + "\n")
        print(f.name, i + cada, "de", len(P), flush=True)


def cadena(s: int, llegadas: list[dict], cond: str = "duerme", ojo: str = "comun", examen: int = 3000) -> dict:
    nombres = [x.pop("nombre") for x in llegadas]
    class P(dict):                      # los nombres no van al núcleo
        nombres = None
    p = nucleo.pedido_cadena(llegadas, s, cerebro=X.CONDICIONES[cond], ojo=ojo, examen=examen)
    q = P(p)
    q.nombres = nombres
    return q


CORTO = {**{k: JUNTAS[k] for k in ("nada", "accion", "corteza", "todo")}, "modos": ["modos"], "contadores": ["contadores"], "sueno": ["sueno"]}


def injertos(ojo: str, a: int, b: int, viejo: str = "bajo", corto: str = "") -> None:
    dd = {k: dict(v, nombre=k) for k, v in T.criterios()["desafios"].items()}
    P = []
    for s in range(a, b):
        L = [dict(nombre="pasado", de="nueva", guarda="pong", desafio=dd[viejo], semilla=s + 100_000)]
        for base, otra in (("pong", "nueva"), ("nueva", "pong")):
            for n, partes in (CORTO if corto else {**JUNTAS, **{x: [x] for x in SOLAS}}).items():
                L.append(dict(nombre=f"{base} con {n}", de=base, desafio=dict(dd["atrapar"], quedarse=0), semilla=s + 200_000,
                              injertos=[(x, otra) for x in partes], detalle=True))
        L.append(dict(nombre="pong a 0.5", de="pong", desafio=dict(dd["atrapar"], quedarse=0), semilla=s + 200_000, energia=0.5, detalle=True))
        P.append(cadena(s, L, ojo=ojo))
    correr(P, SALIDA / f"injertos_{ojo}_{viejo}.jsonl")


OTRA = 44           # desde esta línea no dibuja ninguno de los desafíos viejos: la misma escena con otra apariencia
MUNDOS = {
    "atrapar": dict(juego="atrapar", lado=True, racha=40, tope=40000, quedarse=10000),
    "pong": dict(juego="pong", nivel=0, racha=60, tope=80000, quedarse=10000),
    "carro": dict(juego="carro", racha=10, tope=50000, quedarse=10000),
}
MUNDOS.update({k + "'": dict(MUNDOS[k], desde=OTRA) for k in ("atrapar", "pong")})
MUNDOS.update({k + " espejo": dict(MUNDOS[k], espejo=True) for k in ("atrapar", "atrapar'")})
ESCALERA = [(a, b) for b in ("atrapar'", "pong'") for a in ("nueva", "carro", "atrapar", "pong")] + [
    ("nueva", "atrapar espejo"), ("atrapar", "atrapar espejo"), ("atrapar", "atrapar' espejo")]


SIN_PUNTO_FIJO = [p for p in itertools.permutations(range(4)) if all(i != x for i, x in enumerate(p))]


def escalera(nombre: str, a: int, b: int, cond: dict, simbolo: str = "igual", llegadas=ESCALERA, mundo: dict | None = None) -> None:
    """Las llegadas de la escalera con un cerebro cualquiera. simbolo: «igual»; «permutado», en el segundo mundo cada símbolo quiere decir
    otra cosa, una permutación sin puntos fijos por semilla; «mudo», ningún mundo da símbolos."""
    X.CONDICIONES["_esc"] = cond
    dd = {k: dict(v, nombre=k, mudo=simbolo == "mudo", **(mundo or {})) for k, v in MUNDOS.items()}
    P = []
    for s in range(a, b):
        nuevo = {"simbolos": SIN_PUNTO_FIJO[np.random.default_rng([s, 639]).integers(9)]} if simbolo == "permutado" else {}
        L = [dict(nombre="pasado " + v, de="nueva", guarda=v, desafio=dd[v], semilla=s + 100_000, detalle=True) for v in sorted({x for x, _ in llegadas} - {"nueva"})]
        L += [dict(nombre=f"{v} -> {n}", de=v, desafio=dict(dd[n], quedarse=0, **nuevo), semilla=s + 200_000, detalle=True) for v, n in llegadas]
        P.append(cadena(s, L, "_esc"))
    correr(P, SALIDA.parent / "piloto" / f"{nombre}.jsonl")


def leer_escalera(*fs) -> None:
    for f in fs:
        R = [json.loads(x)["R"] for x in open(f)]
        print(f"== {f.split('/')[-1]}: {len(R)} semillas")
        for n in R[0]:
            M = [medidas(r[n]) for r in R]
            v = {k: np.array([m[k] for m in M]) for k in M[0]}
            print(f"  {n:28s} sabe {v['sabe'].mean():.2f} p20 {v['p20'].mean():.2f} p100 {v['p100'].mean():.2f} p300 {v['p300'].mean():.2f} "
                  f"pasos {v['pasos'].mean():6.0f} med {np.median(v['pasos']):6.0f} domina {v['domina'].mean():.2f}")


def medidas(r: dict) -> dict:
    I = [int(c) for c in r.get("intentos", "")] or r["primeros"]
    I = I + [1] * (300 - len(I)) if r["domina"] else I       # dominado: el resto cuenta como acierto
    return {"sabe": r["sabe_al_llegar"], "p20": float(np.mean(I[:20])), "p100": float(np.mean(I[:100])), "p300": float(np.mean(I[:300])),
            "pasos": r["pasos"], "domina": float(r["domina"])}


def leer(f, base: str | None = None) -> None:
    R = [json.loads(x)["R"] for x in open(f)]
    N = [n for n in R[0] if n != "pasado"]
    print(f"{len(R)} semillas; pasado: domina {np.mean([r['pasado']['domina'] for r in R]):.2f}, E al salir {np.mean([r['pasado']['E'] for r in R]):.2f}")
    V = {n: {k: np.array([medidas(r[n])[k] for r in R]) for k in ("sabe", "p20", "p100", "p300", "pasos", "domina")} for n in N}
    for n in N:
        ref = V[base or (n.split(" con ")[0].replace(" a 0.5", "") + " con nada")]
        d = V[n]["pasos"] - ref["pasos"]
        q = V[n]["p100"] - ref["p100"]
        e = lambda x: 1.96 * x.std(ddof=1) / len(x) ** 0.5  # noqa: E731
        print(f"{n:28s}" + " ".join(f"{k} {V[n][k].mean():8.2f}" if k != "pasos" else f"pasos {V[n][k].mean():7.0f} (med {np.median(V[n][k]):6.0f})" for k in V[n])
              + f"  | dif pasos {d.mean():+7.0f} ±{e(d):5.0f}  p100 {q.mean():+.3f} ±{e(q):.3f}")


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior("0.3.0")      # medido contra ese default (README 6.37)
    if sys.argv[1] == "injertos":
        injertos(sys.argv[2], *map(int, sys.argv[3].split("-")), *sys.argv[4:])
    elif sys.argv[1] == "escalera":         # escalera <nombre> 40000-40010 '<dict del cerebro>'
        escalera(sys.argv[2], *map(int, sys.argv[3].split("-")), ast.literal_eval(sys.argv[4]), sys.argv[5] if len(sys.argv) > 5 else "igual",
                  [x for x in ESCALERA if x[1] in sys.argv[6:]] or ESCALERA, {k: True for k in ("sin_cuerpo", "con_cuerpo") if k in sys.argv})
    elif sys.argv[1] == "leer_escalera":
        leer_escalera(*sys.argv[2:])
    else:
        leer(*sys.argv[2:])
