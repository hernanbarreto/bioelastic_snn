"""Las cinco piezas que actúan en W4, en sus 32 combinaciones (cinco_w4_criterios.json): cuáles se quedan.

    BIOELASTIC_NUCLEO=1 python experiments/exp_cinco.py experiments/cinco_w4_criterios.json correr|leer
"""
from __future__ import annotations

import itertools

import exp_choques as C  # noqa: I001  primero: prepara el entorno del núcleo antes de NumPy
import numpy as np

CR, M, SAL, PIEZAS = C.CR, C.M, C.P.SAL, C.PIEZAS
TODAS = list(itertools.product((0, 1), repeat=5))


def efectos(Y: np.ndarray) -> dict:
    """Y: semilla x combinación, en el orden de TODAS. Por pieza y por par, un número por semilla: con menos sin, y cuánto cambia una con la otra."""
    return C.contrastes(Y, [TODAS] * len(Y))


def suma(E: dict, K) -> np.ndarray:
    return sum(E[i,] for i in K)


def elegir(E: dict, gana: list[bool], ic) -> tuple[list[int], list[str]]:
    """E: por medida, los efectos con + a favor. Aplica «pasar» y dice qué pieza salió y por qué."""
    mu, an, dice = E["muere"], E["anticipacion"], []
    K = []
    for i, g in enumerate(gana):
        m, b = mu[i,].mean(), ic(mu[i,], 0.975)[1]
        fuera = "muertes demostradas" if b < 0 else "media en contra, sin ganancia" if m < 0 and not g else "media de más de 0.5 puntos en contra" if m < -0.005 else ""
        dice += [f"sale {PIEZAS[i]}: {fuera}"] if fuera else []
        K += [] if fuera else [i]
    while K:
        par = next(((a, b) for a, b in itertools.combinations(K, 2) if ic(mu[a, b], 0.99)[1] < 0), None)
        s, t = suma(mu, K), suma(an, K)
        if par:
            sale, por = min(par, key=lambda i: mu[i,].mean()), "par en contra"
        elif s.mean() < -0.003 or ic(s, 0.975)[0] < -0.015:
            sale, por = min(K, key=lambda i: mu[i,].mean()), f"la suma de muertes, {-100 * s.mean():+.2f} puntos"
        elif ic(t, 0.975)[1] < 0 or t.mean() < -0.0005:
            sale, por = min(K, key=lambda i: an[i,].mean()), f"la suma de la anticipación, {t.mean():+.4f}"
        else:
            break
        K.remove(sale)
        dice.append(f"sale {PIEZAS[sale]}: {por}")
    return K, dice


def correr() -> None:
    for x in TODAS:
        M.CONDICIONES[C.nombre(x)] = C.argumentos(x)
    for s in C.semillas("w4"):
        M.correr("w4", [s], [C.nombre(x) for x in TODAS], SAL)


def leer() -> None:
    S = C.semillas("w4")
    V = [[M.datos("w4", C.nombre(x), [s], SAL).get(s) for x in TODAS] for s in S]
    if falta := sum(v is None for f in V for v in f):
        raise SystemExit(f"faltan {falta} vidas")
    E = {}
    for k in CR["mundos"]["w4"]["medidas"]:
        Y = np.array([[v[k] for v in f] for f in V], float)
        bien = np.isfinite(Y).all(1)                             # una vida corta no tiene todas las medidas: esa semilla no cuenta en esa
        E[k] = {e: (-1 if k in CR["menos_es_mejor"] else 1) * d for e, d in efectos(Y[bien]).items()}
        print(f"\n== w4, {k}: {int(bien.sum())} semillas, media {np.nanmean(Y):.5g}; + a favor; * 97.5 %; los pares, al 99 %")
        for e, d in E[k].items():
            a, b = M.X.ic(d, 0.975 if len(e) == 1 else 0.99)
            print(f"   {' x '.join(PIEZAS[i] for i in e):22s} {d.mean():+.5f} [{a:+.5f}, {b:+.5f}]{' *' if a * b > 0 else ''}")
    K, dice = elegir(E, [bool(CR["piezas"][p]["ganancia_demostrada_con_semillas_nuevas"]) for p in PIEZAS], M.X.ic)
    print("\n" + "\n".join(dice) + f"\nquedan: {', '.join(PIEZAS[i] for i in K) or 'ninguna'}")


if __name__ == "__main__":
    if C.P.sys.argv[2] == "correr":
        C.P.E.SAL = SAL
        C.P.E.firmar()
        correr()
    else:
        leer()
