"""Los valores propios de la versión vigente, por mundo, para las tablas del README: results/version08/resumen.json. Sin comparaciones.

    BIOELASTIC_NUCLEO=1 python experiments/resumen_version.py [medidas]      medidas: la carpeta con las vidas, si no es results/version08
Solo los mundos cerrados, con todas sus vidas. Medias con intervalo t del 95 %, y mediana, percentiles 10 y 90; proporciones con el intervalo de Wilson del 95 %.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import exp_candidato as E  # noqa: I001  primero: prepara el entorno del núcleo antes de NumPy
import numpy as np
from scipy.stats import t as student

OPUESTOS = ("atrapar mudo", "atrapar espejo mudo")


def wilson(k: int, n: int, z: float = 1.959964) -> list[float]:
    p, d = k / n, 1 + z * z / n
    c, r = (p + z * z / (2 * n)) / d, z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5 / d
    return [c - r, c + r]


def proporcion(x) -> dict:
    k, n = int(np.sum(x)), len(x)
    lo, hi = wilson(k, n)
    return {"n": n, "vidas": k, "porcentaje": 100 * k / n, "ic95": [100 * lo, 100 * hi], "texto": f"{k} de {n}: {100 * k / n:.1f} % [{100 * lo:.1f}, {100 * hi:.1f}]"}


def media(x) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n, m = len(x), float(x.mean())
    e = float(student.ppf(0.975, n - 1) * x.std(ddof=1) / n ** 0.5)
    q = [float(v) for v in np.percentile(x, (50, 10, 90))]
    f = (lambda v: f"{v:.0f}") if abs(m) >= 1000 else lambda v: f"{v:.4g}"
    return {"n": n, "media": m, "mas_menos": e, "ic95": [m - e, m + e], "mediana": q[0], "p10": q[1], "p90": q[2], "peor": [float(x.min()), float(x.max())],
            "texto": f"{f(m)} ± {e:.2g}; mediana {f(q[0])} [{f(q[1])}, {f(q[2])}]"}


def propias(m: str, R: dict) -> dict:
    """Las que no están en las medidas de siempre: cuántas vidas cumplen algo."""
    V, out = list(R.values()), {}
    if m == "w4":
        return {"sobrevive": [r["muere"] == 0 for r in V]}
    if m in ("carro", "montana", "atrapar", "acrobot", "pong"):
        out["la copia congelada sin azar no falla nunca"] = [r["sabe"] == 1 for r in V if "sabe" in r]
    if m == "acrobot":
        out["tarda más de 130 pasos"] = [r["retorno"] < -130 for r in V]
        out["de las que no terminan sin fallar, tardan más de 130 pasos"] = [r["retorno"] < -130 for r in V if r["sostiene"] < 1]
    if m in ("buscar", "esquivar"):
        out["lo domina"] = [r["pasos"] < 50_000 for r in V]
    if "fases" in V[0]:
        F = [f["nombre"] for f in V[0]["fases"]]
        nuevas = [i for i, g in enumerate(F) if g not in F[:i]]
        if m in ("familia", "familia_muda"):                                  # ahí sus actos no cambian nunca
            out["cree alguna vez que sus actos cambiaron"] = [E.V.cambios(m, r) > 0 for r in V]
        if m == "calle":
            out["regla nueva: primeros 40"] = [float(np.mean([int(x) for x in r["fases"][1]["intentos"][:40]])) for r in V]
        if m == "secuencia":
            out["domina las cinco fases"] = [all(f["domina"] for f in r["fases"][:5]) for r in V]
        if m.startswith("cambio_"):
            out["menos de 0.7 en los primeros 40 al cambiar"] = [np.mean([int(x) for x in r["fases"][1]["intentos"][:40]]) < 0.7 for r in V]
        out["domina todos los juegos"] = [all(r["fases"][i]["domina"] for i in nuevas) for r in V]
        for g in V[0].get("sabe_final") or ():
            out[f"termina con 0.8 o más en {g}"] = [r["sabe_final"][g]["acierto"] >= 0.8 for r in V]
        if all(g in (V[0].get("sabe_final") or ()) for g in OPUESTOS):
            out["termina con 0.8 o más en los dos opuestos"] = [all(r["sabe_final"][g]["acierto"] >= 0.8 for g in OPUESTOS) for r in V]
        for i, g in enumerate(F):
            if i not in nuevas:
                out[f"vuelve {g} (etapa {i}) con 0.8 o más en los primeros 40"] = [np.mean([int(x) for x in r["fases"][i]["intentos"][:40]]) >= 0.8 for r in V]
    return out


def mundo(m: str, de: Path) -> dict | None:
    S, c = E.semillas(m), E.B["cand"]
    R = E.V.datos(m, c, S, de) if m == "elegir" else {s: json.loads(f.read_text()) for s in S if (f := de / m / c / f"s{s}.json").exists()}
    if len(R) < len(S):
        return None
    if m in E.SUELTOS:
        T = {k: [float(R[s][k]) for s in S] for k in R[S[0]] if k != "_commit"}
    else:
        if m.startswith("quietud"):
            R = {s: {"sabe_final": {}, **r} for s, r in R.items()}
        T = {k: [float(v[0][s]) for s in S] for k, v in E.C.medidas(m, R).items()}
    out = {"semillas": [S[0], S[-1] + 1], "vidas": len(S)}
    for k, x in {**propias(m, R), **T}.items():
        if len(x) and np.isfinite(np.asarray(x, float)).sum() > 2:
            out[k] = proporcion(x) if set(np.unique(x)) <= {0.0, 1.0} and k not in ("cayo", "borradas") else media(x)
    return out


if __name__ == "__main__":
    de = Path(sys.argv[1]) if len(sys.argv) > 1 else E.SAL
    hecho = {m: q for m in E.CR["orden"] if (q := mundo(m, de)) is not None}
    E.SAL.mkdir(parents=True, exist_ok=True)
    (E.SAL / "resumen.json").write_text(json.dumps({"version": "0.8.0", "mundos": hecho}, ensure_ascii=False, indent=1) + "\n")
    for m, q in hecho.items():
        print("==", m, q["vidas"])
        for k, v in q.items():
            if isinstance(v, dict):
                print(f"   {k:60s} {v['texto']}")
