"""¿Se estorban las piezas del escalón siguiente? Diseño, antes de confirmarlas juntas (choques_criterios.json).

    BIOELASTIC_NUCLEO=1 python experiments/exp_choques.py experiments/choques_criterios.json correr|leer mundo,...

Con siete interruptores hay 128 combinaciones. Cada semilla corre 16: uno de los ocho grupos en que las parte el código de Hamming [7,4]. Dentro de una semilla,
con y sin cada pieza se comparan parejo sobre las demás; entre las ocho, cada par de piezas se separa de todos los otros. Así las mismas vidas estiman las siete
piezas y los veintiún pares. Una pieza: el promedio con ella menos sin ella. Un par: cuánto cambia el efecto de una cuando está la otra; 0 es que se suman.
"""
from __future__ import annotations

import itertools

import exp_piezas as P  # noqa: I001  primero: prepara el entorno del núcleo antes de NumPy
import numpy as np

CR, M = P.CR, P.M
PIEZAS = list(CR.get("piezas", {}))


def argumentos(x) -> dict:
    """Los del cerebro con esas piezas prendidas: las del examen van juntas en un diccionario."""
    out, e = {}, {}
    for p, v in zip(PIEZAS, x):
        if v:
            k = CR["piezas"][p]["argumentos"]
            out.update({a: b for a, b in k.items() if a != "examen"})
            e.update(k.get("examen", {}))
    return {**out, **({"examen": e} if e else {})}


def nombre(x) -> str:
    return "".join(map(str, x))


def grupo(i: int) -> list[tuple[int, ...]]:
    """Las 16 combinaciones de la semilla número i: las que dan el síndrome i mod 8."""
    def sindrome(x):
        s = 0
        for k, v in enumerate(x):
            s ^= (k + 1) * v
        return s
    return [x for x in itertools.product((0, 1), repeat=7) if sindrome(x) == i % 8]


def semillas(m: str) -> list[int]:
    return list(range(*CR["mundos"][m]["semillas"]))


def correr(m: str) -> None:
    for i, s in enumerate(semillas(m)):
        for x in grupo(i):
            M.CONDICIONES[nombre(x)] = argumentos(x)
        M.correr(m, [s], [nombre(x) for x in grupo(i)], P.SAL)


def contrastes(Y: np.ndarray, G: list) -> dict:
    """Y: semilla x combinación; G: las combinaciones de cada semilla. Por pieza y por par, un número por semilla."""
    Z = np.array(G) * 2 - 1
    n = range(Z.shape[2])
    una = {(a,): 2 * (Y * Z[:, :, a]).mean(1) for a in n}
    return {**una, **{(a, b): 4 * (Y * Z[:, :, a] * Z[:, :, b]).mean(1) for a, b in itertools.combinations(n, 2)}}


def leer(m: str) -> None:
    S, G = semillas(m), [grupo(i) for i in range(len(semillas(m)))]
    V = {(s, x): M.datos(m, nombre(x), [s], P.SAL).get(s) for s, g in zip(S, G) for x in g}
    if falta := sum(v is None for v in V.values()):
        raise SystemExit(f"{m}: faltan {falta} vidas")
    for k in CR["mundos"][m]["medidas"]:
        signo = -1 if k in CR["menos_es_mejor"] else 1
        Y = np.array([[M.medidas(m, {s: V[s, x]})[k][0][s] for x in g] for s, g in zip(S, G)], float)
        print(f"\n== {m}, {k}: {Y.size} vidas, {len(S)} semillas; media {np.nanmean(Y):.5g}. + a favor; ? al 99 %, ! al {100 * CR['firme']:g} %")
        for e, d in contrastes(Y, G).items():
            d = signo * d[np.isfinite(d)]
            (a, b), (f, g) = M.X.ic(d, 0.99), M.X.ic(d, CR["firme"])
            print(f"   {' x '.join(PIEZAS[i] for i in e):26s} {d.mean():+.4g} [{a:+.4g}, {b:+.4g}]{' !' if f * g > 0 else ' ?' if a * b > 0 else ''}")


if __name__ == "__main__":
    que, mundos = P.sys.argv[2], P.sys.argv[3].split(",")
    if que == "correr":
        P.E.SAL = P.SAL
        P.E.firmar()
    for m_ in mundos:
        (correr if que == "correr" else leer)(m_)
