"""Competencia: un rival se queda con el premio si llega antes (montana.reparto; registro 2.5, resolver y después resolver mejor). Diseño.

    BIOELASTIC_NUCLEO=1 python experiments/exp_rival.py correr|leer juego a b brazo,... carpeta [condición,...]
    BIOELASTIC_NUCLEO=1 python experiments/exp_rival.py parejas|leer_parejas juego a b brazo carpeta         # semillas de a dos: 2k contra 2k + 1

Cada vida son dos mitades. En la primera no hay nadie. En la segunda, según la condición: nadie; uno más lento que la red (1.25 veces lo que ella tarda); uno un poco más
rápido (0.9); uno tan rápido como lo mejor posible; uno imposible. Lo que tarda la red es la mediana de sus últimas 50 llegadas de la primera mitad, así que la primera mitad es la misma
vida en las cinco. A la red no se le dice nada: llega y no cobra. Con «sigue», el rival un poco más rápido se vuelve a poner en 0.9 a mitad de la segunda parte.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import exp_mapa as M  # noqa: I001  primero: prepara el entorno del núcleo antes de NumPy
import numpy as np

from bioelastic.mundo import nucleo as N
from bioelastic.mundo.acrobot import ConfigAcrobot
from bioelastic.mundo.montana import ConfigMontana

X, EN = M.X, M.EN
MITAD = {"montana": 100_000, "acrobot": 200_000}
CFG = {"montana": ConfigMontana, "acrobot": ConfigAcrobot}
MEJOR = {"montana": 98, "acrobot": 75}             # MountainCar: la media del mínimo, por programación dinámica. Acrobot: ver leer
CONDICIONES = {"nadie": None, "lento": 1.25, "rapido": 0.9, "mejor": "mejor", "imposible": "imposible"}


def vida(juego: str, brazo: str, s: int, rivales) -> dict:
    k = X.con_cuerpo(dict(X.CONDICIONES[brazo]), juego)
    r = N.vida(juego, s, 2 * MITAD[juego], cerebro=k, cfg=CFG[juego](rivales=tuple(rivales)))
    return {"semilla": s, "rivales": rivales, "ep": [[e[0], e[3], int(e[4])] for e in r["episodios"]], "gastado": [round(g, 6) for g in r["gastado"]],
            "suf": r.get("suficiencia", {}).get("cambios"), "ramas": r.get("ramas")}


def tarda(r: dict, hasta: int, n: int = 50) -> float:
    L = [e[1] for e in r["ep"] if e[2] and e[0] + e[1] <= hasta][-n:]
    return float(np.median(L)) if L else np.inf


def correr(juego: str, S, B, sal: Path, solo=tuple(CONDICIONES)) -> None:
    m = MITAD[juego]
    for s in S:
        for b in B:
            f = lambda c: sal / juego / b / c / f"s{s}.json"  # noqa: B023, E731
            if not f("nadie").exists():
                EN._guardar(f("nadie"), vida(juego, b, s, [(0, 0)]))
            t = tarda(json.loads(f("nadie").read_text()), m)
            for c, v in CONDICIONES.items():
                if v is None or c not in solo or f(c).exists() or not np.isfinite(t):
                    continue
                p = MEJOR[juego] if v == "mejor" else MEJOR[juego] // 2 if v == "imposible" else max(int(round(v * t)), 1)
                EN._guardar(f(c), vida(juego, b, s, [(0, 0), (m, p)]))
        print(juego, s, flush=True)


def reposo(r: dict, a: int, b: int) -> float:
    """La parte de [a, b) en que lo que sabía alcanzaba y no aprendía."""
    t, cerrada, n = 0, False, 0
    for u, c in [*(r["suf"] or []), [10**12, False]]:
        n += (min(u, b) - max(t, a)) * (cerrada and min(u, b) > max(t, a))
        t, cerrada = u, bool(c)
    return n / (b - a)


def medir(juego: str, r: dict) -> dict:
    """De la última cuarta parte de la vida, salvo lo que dice otra cosa. antes: el último cuarto de la primera mitad."""
    m = MITAD[juego]
    ep, g = np.array(r["ep"]), np.diff([0.0, *r["gastado"]])
    riv = r["rivales"][-1][1] if len(r["rivales"]) > 1 else 0
    v = lambda a, b: (ep[:, 0] >= a) & (ep[:, 0] + ep[:, 1] <= b)  # noqa: E731
    fin, antes, seg, u = v(1.5 * m, 2 * m), v(0.5 * m, m), v(m, 2 * m), ep[:, 2] == 1
    med = lambda q: float(np.median(ep[q & u, 1])) if (q & u).any() else 2.0 * ep[:, 1].max()  # noqa: E731
    return {"llega": float(u[fin].mean()), "llega_antes": float(u[antes].mean()), "llega_peor": float(min(u[seg][i:i + 50].mean() for i in range(0, max(seg.sum() - 49, 1), 25))),
            "tarda": med(fin), "tarda_antes": med(antes), "premios": float((u & (ep[:, 1] <= riv))[fin].mean()) if riv else float(u[fin].mean()),
            "energia": float(g[fin].sum() / max(u[fin].sum(), 1)), "energia_antes": float(g[antes].sum() / max(u[antes].sum(), 1)), "reposo": reposo(r, m, 2 * m), "reposo_antes": reposo(r, m // 2, m),
            "empeora": float(med(fin) > 1.1 * med(antes)), "mejora_10": float(med(fin) < 0.9 * med(antes))}


def leer(juego: str, S, B, sal: Path) -> None:
    for b in B:
        D = {c: {s: medir(juego, json.loads(f.read_text())) for s in S if (f := sal / juego / b / c / f"s{s}.json").exists()} for c in CONDICIONES}
        for c, v in D.items():
            if not v:
                continue
            print(f"{juego} {b} {c} n{len(v)}: " + "  ".join(f"{k} {np.mean([x[k] for x in v.values()]):.4g}" for k in next(iter(v.values()))))
            if c != "nadie":
                for k in ("tarda", "llega", "llega_peor", "energia", "reposo"):
                    d = np.array([v[s][k] - D["nadie"][s][k] for s in v])
                    i = X.ic(d) if len(d) > 2 else (np.nan, np.nan)
                    print(f"     {k} contra nadie {d.mean():+.4g} [{i[0]:+.4g}, {i[1]:+.4g}]")


def parejas(juego: str, S, b: str, sal: Path) -> None:
    """Dos redes iguales, de semillas distintas, que aprendieron solas la primera mitad. Al lado, cada una sola toda la vida."""
    m, k = MITAD[juego], X.con_cuerpo(dict(X.CONDICIONES[b]), juego)
    for s in S:
        for x in (2 * s, 2 * s + 1):
            f = sal / juego / b / "nadie" / f"s{x}.json"
            if not f.exists():
                EN._guardar(f, vida(juego, b, x, [(0, 0)]))
        f = sal / juego / b / "pareja" / f"s{s}.json"
        if not f.exists():
            R = N.pareja(*(N.pedido(juego, x, 2 * m, cerebro=k, cfg=CFG[juego](rivales=((0, 0),))) for x in (2 * s, 2 * s + 1)), m)
            EN._guardar(f, [{"semilla": x, "rivales": [(0, 0)], "desde": r["desde"], "ep": [[e[0], e[3], int(e[4])] for e in r["episodios"]], "gastado": [round(g, 6) for g in r["gastado"]],
                             "suf": r.get("suficiencia", {}).get("cambios"), "ramas": r.get("ramas")} for x, r in zip((2 * s, 2 * s + 1), R)])
        print(juego, s, flush=True)


def mitad(juego: str, ep, g) -> dict:
    """Lo que hace con esos intentos (dos_redes_criterios.json)."""
    e, u = np.array(ep), np.array(ep)[:, 2] == 1
    fin = u & (e[:, 0] >= 1.5 * MITAD[juego])
    return {"pasos": float(e[:, 1].sum() / max(u.sum(), 1)), "energia": float(np.sum(g) / max(u.sum(), 1)), "llega": float(u.mean()),
            "llega_peor": float(min(u[i:i + 50].mean() for i in range(0, max(len(u) - 49, 1), 10))), "trabadas": float(not fin.any() or np.median(e[fin, 1]) > 130)}


def leer_parejas(juego: str, S, b: str, sal: Path) -> None:
    m, F, reparte = MITAD[juego], [], []
    for s in S:
        A = json.loads((sal / juego / b / "pareja" / f"s{s}.json").read_text())
        ep = [np.array(r["ep"])[r["desde"]:] for r in A]
        n = min(map(len, ep))
        q = [np.where(e[:n, 2] == 1, e[:n, 1], 10**6) for e in ep]                  # carrera por carrera; la que no llega no gana
        cobra = [float(((q[i] < 10**6) & (q[i] <= q[1 - i]))[-n // 4:].mean()) for i in (0, 1)]
        reparte.append((max(cobra), min(cobra)))
        fila = []
        for i, r in enumerate(A):
            sola = json.loads((sal / juego / b / "nadie" / f"s{r['semilla']}.json").read_text())
            e, g = np.array(sola["ep"]), np.diff([0.0, *sola["gastado"]])
            v = e[:, 0] >= m
            fila.append((medir(juego, sola)["tarda_antes"], mitad(juego, ep[i], np.diff([0.0, *r["gastado"]])[r["desde"]:]), mitad(juego, e[v], g[v])))
        F.append(sorted(fila, key=lambda x: -x[0]))                                # primero, la que en la primera mitad tardaba más
    for n, de in (("las dos", (0, 1)), ("la que tardaba más", (0,)), ("la que tardaba menos", (1,))):
        for k in ("pasos", "trabadas", "energia", "llega", "llega_peor"):
            x, y = (np.array([np.mean([f[i][c][k] for i in de]) for f in F]) for c in (1, 2))
            i = X.ic(x - y)
            print(f"{juego} {b} {n:21s} {k:10s} en pareja {x.mean():.4g}  solas {y.mean():.4g}  diferencia {np.mean(x - y):+.4g} [{i[0]:+.4g}, {i[1]:+.4g}]  n {len(F)}")
    r = np.array(reparte)
    print(f"cobran, del último cuarto: la que más {r[:, 0].mean():.2f}, la que menos {r[:, 1].mean():.2f}; una se queda con más del 90 % y la otra con menos del 10 % en {int(((r[:, 0] > .9) & (r[:, 1] < .1)).sum())} de {len(r)}")


def senal(juego: str, S, b: str, sal: Path) -> None:
    """¿Tienen las trabadas algún motivo propio para buscar?"""
    x, y, nunca = [], [], []
    for s in S:
        r = json.loads((sal / juego / b / "nadie" / f"s{s}.json").read_text())
        e, g = np.array(r["ep"]), np.diff([0.0, *r["gastado"]])
        u = e[:, 2] == 1
        c = g[u & (e[:, 0] >= 120_000) & (e[:, 0] < 200_000)]
        x.append(np.mean(c < 0.7 * np.median(c)))
        y.append(np.median(e[u & (e[:, 0] >= 300_000), 1]) > 130)
        nunca.append(not (u & (e[:, 0] > 30_000) & (e[:, 1] <= 110)).any())
    x, y, nunca, z = np.array(x), np.array(y), np.array(nunca), np.random.default_rng(0)
    auc = lambda i: np.mean([(a > x[i][~y[i]]).mean() + 0.5 * (a == x[i][~y[i]]).mean() for a in x[i][y[i]]])  # noqa: E731
    B = [auc(i) for _ in range(4000) if 0 < y[i := z.integers(len(x), size=len(x))].sum() < len(x)]
    print(f"señal, {len(x)} vidas, {y.sum()} trabadas: AUC {auc(np.arange(len(x))):.2f} [{np.percentile(B, 1.25):.2f}, {np.percentile(B, 98.75):.2f}]; medias {x[y].mean():.4f} y {x[~y].mean():.4f}; nunca en 110 o menos: {nunca[y].sum()} de {y.sum()} trabadas, {nunca[~y].sum()} de las demás")


if __name__ == "__main__":
    if sys.argv[1] in ("parejas", "leer_parejas", "senal"):
        {"parejas": parejas, "leer_parejas": leer_parejas, "senal": senal}[sys.argv[1]](sys.argv[2], range(int(sys.argv[3]), int(sys.argv[4])), sys.argv[5], Path(sys.argv[6]))
    if sys.argv[1] == "leer":
        leer(sys.argv[2], range(int(sys.argv[3]), int(sys.argv[4])), sys.argv[5].split(","), Path(sys.argv[6]))
    if sys.argv[1] == "correr":
        correr(sys.argv[2], range(int(sys.argv[3]), int(sys.argv[4])), sys.argv[5].split(","), Path(sys.argv[6]), sys.argv[7].split(",") if len(sys.argv) > 7 else tuple(CONDICIONES))
