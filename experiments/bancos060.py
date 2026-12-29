"""Lo que faltaba medir con la 0.6.0: Pong de 20 minutos, esquivar, buscar en dos dimensiones, Breakout y MNIST (bancos060_criterios.json).

    python experiments/bancos060.py correr sesion,esquivar,... | leer [mundo,...]        # retoma; un solo proceso
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.update(OPENBLAS_CORETYPE="Haswell", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", BIOELASTIC_NUCLEO="1")
import numpy as np  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RAIZ), str(RAIZ / "experiments")]
from bioelastic.mundo import desafios as D  # noqa: E402
from bioelastic.mundo import nucleo  # noqa: E402

C = json.loads((RAIZ / "experiments" / "bancos060_criterios.json").read_text())["mundos"]
ANTES = RAIZ / "results" / "version06" / "bancos"
SAL = RAIZ / "results" / "version07" / "bancos" if os.environ.get("BANCOS") == "07" else ANTES         # BANCOS=07: bancos07_criterios.json
ESQUIVAR = {"juego": "atrapar", "esquiva": True, "racha": 40, "pasos": 50_000, "nombre": "esquivar"}


def final(I: list[int], t: list[int], T: int) -> dict:
    """El acierto en el último quinto de la vida, y si lo terminó sin fallos."""
    f = [x for x, b in zip(I, t) if b > 0.8 * T]
    return {"acierto_final": float(np.mean(f)), "sin_fallos": float(all(f)), "intentos": len(I)}


def sesion(s: int) -> dict:
    from bioelastic.mundo.pong import metricas, recortar
    q = metricas(recortar(nucleo.vida("pong", s, 10_000), 10_000))["resto"]
    return {"largo": q["largo_medio"], "tasa": q["tasa_golpe"], "golpes": q["golpes"], "errores": q["errores"]}


def esquivar(s: int) -> dict:
    r = nucleo.vidas_desafios([nucleo.pedido_desafios([ESQUIVAR], 1, {"esquivar": ESQUIVAR}, s)])[0]
    f, T = r["fases"][0], ESQUIVAR["pasos"]
    I = [int(x) for x in f["intentos"]]
    t = [9 * (i + 1) for i in range(len(I))]                    # cada caída dura 9 pasos
    return {**final(I, t, T), "criterio": bool(f["domina"]), "pasos": float(f["t_racha"].get("40", T))}


def esquivar_azar(s: int) -> float:
    m, rng = D.MundoDesafios([ESQUIVAR], s), np.random.default_rng([s, 31])
    while m.t < 9_000:
        m.paso(int(rng.integers(3)))
    return float(np.mean([x for _, x in m.fase["intentos"]]))


def buscar(s: int) -> dict:
    T = 50_000
    E = nucleo.vida("buscar", s, T)["episodios"]
    I, t = [int(e[2] > 0) for e in E], [e[1] for e in E]
    k = next((i for i in range(99, len(I)) if sum(I[i - 99:i + 1]) >= 80), None)
    return {**final(I, t, T), "criterio": k is not None, "pasos": float(T if k is None else t[k])}


def buscar_sin_red(s: int) -> dict:
    from bioelastic.mundo.buscar import MundoBuscar
    out = {}
    for quien in ("control", "azar"):
        m, rng = MundoBuscar(s), np.random.default_rng([s, 31])
        while m.t < 9_000:
            m.paso(m.control() if quien == "control" else int(rng.integers(5)))
        out[quien] = float(np.mean([x for _, x in m.intentos]))
    return out


def breakout(s: int) -> dict:
    from exp_bateria import _criterios, metricas_vida
    r = nucleo.vida("breakout", s, 200_000)
    q = metricas_vida("breakout", r, _criterios())
    return {"ladrillos": q["final"], "criterio": bool(q["llega"]), "pasos": q["pasos_hasta"], "episodios": q["episodios"]}


def breakout_azar(s: int) -> float:
    from bioelastic.mundo import breakout as BK
    m, rng = BK.MundoBreakout(BK.ConfigBreakout(), s), np.random.default_rng([s, 31])
    while m.t < 20_000:
        m.paso(int(rng.integers(3)))
    return float(np.mean([e[2] for e in m.episodios]))


def banco(b: str, s: int) -> dict:
    import exp_externo as XE
    from examen import criterios, externo_aprendiz
    ap, hp = externo_aprendiz({"cerebro": {}}, b, criterios())
    r = XE.correr(b, ap, hp, s)
    return {"final": r["A"], "en_linea": r["en_linea"], "por_tarea": r["acc"][-1], "aprendiz": ap, "eta": hp["eta"]}


MIDE = {"sesion": sesion, "esquivar": esquivar, "buscar": buscar, "breakout": breakout}
SIN_RED = {"esquivar": esquivar_azar, "buscar": buscar_sin_red, "breakout": breakout_azar}


def correr(mundos: list[str]) -> None:
    for m in mundos:
        for s in range(*C[m]["semillas"]):
            f = SAL / m / f"s{s}.json"
            if f.exists():
                continue
            t0 = time.time()
            r = MIDE[m](s) if m in MIDE else banco(m, s)
            if m in SIN_RED:
                r["sin_red"] = SIN_RED[m](s)
            f.parent.mkdir(parents=True, exist_ok=True)
            f.with_suffix(".tmp").write_text(json.dumps(r))
            f.with_suffix(".tmp").rename(f)
            print(m, s, {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items() if k != "por_tarea"}, f"{time.time() - t0:.1f} s", flush=True)


def ic(x) -> dict:
    x = np.asarray(x, float)
    b = x[np.random.default_rng(0).integers(len(x), size=(20_000, len(x)))].mean(1)
    return {"n": len(x), "media": float(x.mean()), "ic95": [float(v) for v in np.percentile(b, (2.5, 97.5))], "mediana": float(np.median(x)), "p10_p90": [float(v) for v in np.percentile(x, (10, 90))]}


def wilson(k: int, n: int, z: float = 1.959964) -> dict:
    p, d = k / n, 1 + z * z / n
    m, a = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return {"k": k, "n": n, "ic95": [float(m - a), float(m + a)]}


def leer(mundos: list[str]) -> None:
    f = SAL / "informe.json"
    out = json.loads(f.read_text()) if f.exists() else {}
    for m in mundos:
        S = range(*C[m]["semillas"])
        if not all((SAL / m / f"s{s}.json").exists() for s in S):
            print(m, "sin terminar: no se lee")
            continue
        R = [json.loads((SAL / m / f"s{s}.json").read_text()) for s in S]
        o = out[m] = {}
        for k, v in R[0].items():
            if k == "sin_red":
                o["sin_red"] = {q: ic([r[k][q] for r in R]) for q in v} if isinstance(v, dict) else ic([r[k] for r in R])
            elif isinstance(v, bool) or k == "sin_fallos":
                o[k] = wilson(int(sum(r[k] for r in R)), len(R))
            elif isinstance(v, (int, float)):
                o[k] = ic([r[k] for r in R])
        if SAL != ANTES and all((ANTES / m / f"s{s}.json").exists() for s in S):          # de a pares contra la 0.6.0, en las mismas semillas
            from exp_desafios import ic as ic97
            V = [json.loads((ANTES / m / f"s{s}.json").read_text()) for s in S]
            o["menos la 0.6.0"] = {k: [float(np.mean(d)), *map(float, ic97(d))] for k, v in R[0].items() if k != "sin_red" and isinstance(v, (int, float)) for d in [np.array([float(a[k]) - float(b[k]) for a, b in zip(R, V)])]}
        print(f"\n== {m}")
        for k, v in o.items():
            print("  ", k, v)
    f.write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    {"correr": correr, "leer": leer}[sys.argv[1]](sys.argv[2].split(",") if len(sys.argv) > 2 else list(C))
