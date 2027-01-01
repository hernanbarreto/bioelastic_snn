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


def vidas(m: str, de: Path) -> dict:
    S, c = E.semillas(m), E.B["cand"]
    R = E.V.datos(m, c, S, de) if m == "elegir" else {s: json.loads(f.read_text()) for s in S if (f := de / m / c / f"s{s}.json").exists()}
    return R if len(R) == len(S) else {}


def mundo(m: str, R: dict) -> dict:
    S = list(R)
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


# ---------------------------------------------------------------- los mismos valores, escritos como en las tablas del README
def _n(v: float, d: int) -> str:
    return (f"{round(v, -1):,.0f}".replace(",", " ") if d == 0 else f"{v:.{d}f}").replace("-", "−")


def me(x, d: int = 3) -> str:
    q = media(x)
    return f"{_n(q['media'], d)} ± {_n(q['mas_menos'], d)}"


def iv(x, d: int = 3) -> str:
    q = media(x)
    return f"{_n(q['media'], d)} [{_n(q['ic95'][0], d)}, {_n(q['ic95'][1], d)}]"


def med(x, d: int = 0) -> str:
    return "{} [{}, {}]".format(*(_n(float(v), d) for v in np.percentile(x, (50, 10, 90))))


def pr(x, d: int = 0) -> str:
    q = proporcion(x)
    return f"{q['porcentaje']:.1f} % [{q['ic95'][0]:.{d}f}, {q['ic95'][1]:.{d}f}]".replace(".0 %", " %")


def para_readme(m: str, R: dict) -> dict:
    """{nombre en el README: valores}. La familia del espejo y la vuelta salen de la misma vida: sus tres primeros juegos, y lo que sigue."""
    V, n, M = list(R.values()), len(R), {} if m in E.SUELTOS or m.startswith("quietud") else E.C.medidas(m, R)
    g = lambda k: np.array([r[k] for r in V], float)  # noqa: E731
    x = lambda k: np.array([v for v in M[k][0].values() if np.isfinite(v)], float)  # noqa: E731
    finales = lambda de: {f"sabe_al_final_{j}": me([r[j]["acierto"] for r in de]) for j in de[0]}  # noqa: E731
    todos = lambda de: me([np.mean([v["acierto"] for v in r.values()]) for r in de])  # noqa: E731
    if m == "w4":
        return {m: dict(n=n, vive=pr(g("muere") == 0, 1), pasos=me(g("vida"), 0), anticipa=me(g("anticipacion"), 4), nuevas=me(g("reglas_nuevas")))}
    if m in ("acrobot", "carro", "montana", "atrapar"):
        estable = (g("llega") > 0) & (g("sostiene") > 0)
        return {m: dict(n=n, domina=pr(g("llega")), pasos=med(g("domina")), retorno=me(g("retorno"), 1), mediano=_n(float(np.median(g("retorno"))), 1), acierto=me(g("acierto_final")),
                        estab=pr(estable), copia=int((g("sabe") == 1).sum()), copia_media=me(g("sabe")), lentas=int((g("retorno") < -130).sum()), no_estables=int((~estable).sum()),
                        no_estables_lentas=int((~estable & (g("retorno") < -130)).sum()))}
    if m == "pong":
        return {m: dict(n=n, domina=pr(g("llega")), pasos=med(g("domina")), acierto=me(g("acierto_final"), 4), estab=pr((g("llega") > 0) & (g("sostiene") > 0)), nivel=me(g("nivel"), 1),
                        copia=int((g("sabe") == 1).sum()))}
    if m in ("familia", "familia_muda"):
        F = [r["sabe_final"] for r in V]
        return {m: dict(n=n, domina=pr([all(f["domina"] for f in r["fases"]) for r in V]), pasos=me(x("pasos_los_tres"), 0), final=todos(F), juegos=finales(F))}
    if m == E.C.VIVA:
        F, fin = [r["fases"][2]["sabe"] for r in V], x("examen final, pong' mudo")
        pasos = [sum(E.V.X.hasta_dominar(f, E.C.viva()) for f in r["fases"][:3]) for r in V]
        v40, v10, una = (x(k) for k in ("3 atrapar mudo: primeros 40", "3 atrapar mudo: primeros 10", "0 atrapar mudo: primeros 40"))
        return {"familia_espejo": dict(n=n, domina=pr([all(f["domina"] for f in r["fases"][:3]) for r in V]), pasos=me(pasos, 0), final=todos(F), juegos=finales(F),
                                       dos=int(sum(all(r[j]["acierto"] >= 0.8 for j in OPUESTOS) for r in F))),
                "vuelta": dict(n=n, v40=me(v40), primera=me(una), v10=me(v10), altas=int((v40 >= 0.8).sum()), pong=me(fin), pong_bajo=int((fin < 0.5).sum()))}
    if m.startswith("cambio_") and "cambio_40" in V[0]:
        return {m: dict(n=n, **{k: me(g(k), 0 if k in ("domina_cambio", "volver") else 3) for k in ("primera_40", "cambio_40", "volver_40", "domina_cambio", "volver", "sabe_propio", "sabe_cambiado")})}
    if m == "secuencia":
        return {m: dict(n=n, domina=pr([all(f["domina"] for f in r["fases"][:5]) for r in V]), pasos=med(x("pasos_hasta_dominar_las_cinco")), tras=me(x("carro_tras_los_nuevos")),
                        final={k: me(x(f"sabe_al_final_{k}")) for k in ("carro", "bajo", "alto")}, visitas=me(x("visitas")))}
    if m == "elegir":
        o: dict = {}
        for k in M:
            juego, que = k.split(", ")
            o.setdefault(juego, {})[que] = me(x(k))
        return {m: o}
    if m == "calle":
        return {m: dict(n=n, domina=pr([r["fases"][1]["domina"] for r in V]), pasos=med(x("dominar_el_cruce")), llegar=me([np.mean([int(i) for i in r["fases"][1]["intentos"][:40]]) for r in V]),
                        volver=me(x("primeros_40_al_volver")))}
    if m in ("esquivar", "buscar"):
        return {m: dict(n=n, domina=pr(g("pasos") < 50_000), pasos=med(g("pasos")), acierto=iv(g("acierto_final")), estab=pr(g("sin_fallos")))}
    if m == "sesion":
        return {m: dict(n=n, tasa=iv(g("tasa")), largo=iv(g("largo"), 1), largo_med=med(g("largo"), 1))}
    if m == "breakout":
        return {m: dict(n=n, ladrillos=iv(g("ladrillos"), 1), pasan=int(g("criterio").sum()), pasos=_n(float(np.median(g("pasos"))), 0))}
    return {}


if __name__ == "__main__":
    de = Path(sys.argv[1]) if len(sys.argv) > 1 else E.SAL
    V = {m: R for m in E.CR["orden"] if (R := vidas(m, de))}
    hecho, readme = {m: mundo(m, R) for m, R in V.items()}, {k: v for m, R in V.items() for k, v in para_readme(m, R).items()}
    E.SAL.mkdir(parents=True, exist_ok=True)
    (E.SAL / "resumen.json").write_text(json.dumps({"version": "0.8.0", "readme": readme, "mundos": hecho}, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(readme, ensure_ascii=False, indent=1))
    for m, q in hecho.items():
        print("==", m, q["vidas"])
        for k, v in q.items():
            if isinstance(v, dict):
                print(f"   {k:60s} {v['texto']}")
