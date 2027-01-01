"""J1, el laberinto chico con un perseguidor: la medición de pacman_criterios.json.

    python experiments/exp_pacman.py correr nombre desde hasta | leer nombre [contra]        # retoma; un solo proceso
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.update(OPENBLAS_CORETYPE="Haswell", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", BIOELASTIC_NUCLEO="1")
import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RAIZ), str(RAIZ / "experiments")]
import diag_cuerpo  # noqa: E402,F401  primero: prepara el entorno del núcleo antes de NumPy
import numpy as np  # noqa: E402

from bioelastic.mundo import juegos, nucleo
from bioelastic.mundo import pacman as P

C = json.loads((RAIZ / "experiments" / "pacman_criterios.json").read_text())
SAL = RAIZ / "results" / "pacman" / "j1"
T, EXAMEN, SIN_RED = 200_000, 20_000, 20_000
# nombre: los argumentos del cerebro. candidato y adelante: el brazo cu_ZL, sin y con la pieza (adelante_criterios.json)
def red(nombre: str) -> dict:
    if nombre == "0.7.0":
        return {}
    from diag_adelante import brazo
    return brazo({"candidato": "base", "adelante": "h3f30"}[nombre], "pacman")


CUENTA = ("come todo", "bolitas", "atrapado", "energia")


def medir(E: list, pasos: int) -> dict:
    c, n = P.J1, len(P.Laberinto(P.J1.mapa).bolitas)
    r = P.resumen(E, n)
    r["energia"] = 1000.0 * sum(c.pago_bolita * e[2] - c.costo_atrapado * (e[4] and e[2] < n) for e in E) / pasos
    return r


def vida(nombre: str, s: int) -> dict:
    r = nucleo.vida("pacman", s, T, cerebro=red(nombre), examen=EXAMEN, serie=T // 20)
    E, n = r["episodios"], len(P.Laberinto(P.J1.mapa).bolitas)
    bien = np.array([e[2] == n for e in E], int)
    k = np.nonzero(np.convolve(bien, np.ones(100, int), "valid") >= 80)[0] if len(bien) >= 100 else []
    return {"final": medir([e for e in E if e[1] > 0.8 * T], T // 5), "domina": float(E[k[0] + 99][1]) if len(k) else float(T),
            "curva": [medir([e for e in E if i * T / 20 < e[1] <= (i + 1) * T / 20], T // 20) for i in range(20)], "E": [v[2] for v in r["serie"]],
            **{q: medir(r["examen"][q]["episodios"], EXAMEN) for q in ("azar", "mejor")}}


def programas(s: int) -> dict:
    out = {}
    for q in ("azar", *P.PROGRAMAS):
        m = P.MundoPacman(P.J1, s)
        ag, o = juegos.AgenteAzar(P.N_ACTOS, s) if q == "azar" else P.PROGRAMAS[q](m, s), m.observar()
        for _ in range(SIN_RED):
            o = m.paso(ag.paso(o))
        out[q] = medir(m.episodios, SIN_RED)
    return out


def correr(nombre: str, a: int, b: int) -> None:
    for s in range(a, b):
        for d, hace in ((nombre, lambda: vida(nombre, s)), ("sin_red", lambda: programas(s))):  # noqa: B023
            f = SAL / d / f"s{s}.json"
            if f.exists():
                continue
            t0 = time.time()
            r = hace()
            f.parent.mkdir(parents=True, exist_ok=True)
            f.with_suffix(".tmp").write_text(json.dumps(r))
            f.with_suffix(".tmp").rename(f)
            print(d, s, {k: round(v, 3) for k, v in r["final"].items()} if d == nombre else "", f"{time.time() - t0:.0f} s", flush=True)


def ic(x, nivel: float = 95.0) -> list[float]:
    x = np.asarray(x, float)
    b = x[np.random.default_rng(0).integers(len(x), size=(20_000, len(x)))].mean(1)
    return [float(v) for v in (x.mean(), *np.percentile(b, (50 - nivel / 2, 50 + nivel / 2)))]


def wilson(k: int, n: int, z: float = 1.959964) -> list[float]:
    p, d = k / n, 1 + z * z / n
    m, a = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(p), float(m - a), float(m + a)]


def leer(nombre: str, contra: str | None = None) -> None:
    S = range(*C["semillas"])
    faltan = [s for d in (nombre, "sin_red", *([contra] if contra else ())) for s in S if not (SAL / d / f"s{s}.json").exists()]
    if faltan:
        raise SystemExit(f"faltan {len(faltan)}: no se lee")
    R, Q = ([json.loads((SAL / d / f"s{s}.json").read_text()) for s in S] for d in (nombre, "sin_red"))
    out = {"red": nombre, "n": len(R)}
    for q in ("final", "azar", "mejor"):
        for k in CUENTA:
            x = np.array([r[q][k] for r in R])
            out[f"{q}: {k}"] = {"media e ic95": ic(x), "mediana": float(np.median(x)), "p10 y p90": [float(v) for v in np.percentile(x, (10, 90))]}
    out["programas"] = {q: {k: ic([r[q][k] for r in Q]) for k in (*CUENTA, "largo")} for q in Q[0]}
    de = lambda k, q: ic([r["final"][k] - p[q][k] for r, p in zip(R, Q)], 97.5)
    D = {"bolitas menos azar": de("bolitas", "azar"), "atrapado menos come": de("atrapado", "come"), "come todo menos huye": de("come todo", "huye"), "come todo menos come": de("come todo", "come")}
    dom = wilson(sum(r["domina"] < T for r in R), len(R))
    out.update(D, **{"llegan a 80 de 100": dom, "pasos hasta dominar": [float(v) for v in np.percentile([r["domina"] for r in R], (10, 50, 90))]})
    juega = D["come todo menos huye"][1] > 0 and D["come todo menos come"][1] > 0
    out["veredicto"] = {"aprende": D["bolitas menos azar"][1] > 0, "esquiva": D["atrapado menos come"][2] < 0, "juega": juega, "lo domina": juega and dom[0] >= 0.8 and dom[1] > 0.7}
    if contra:
        V = [json.loads((SAL / contra / f"s{s}.json").read_text()) for s in S]
        out[f"menos {contra}"] = {k: ic([a["final"][k] - b["final"][k] for a, b in zip(R, V)], 97.5) for k in CUENTA}
    (SAL / f"informe_{nombre}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    q, *r = sys.argv[1:]
    leer(*r) if q == "leer" else correr(r[0], int(r[1]), int(r[2]))
