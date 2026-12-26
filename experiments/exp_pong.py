"""Pong, el primer banco de vida real (README 6.19).

Cada semilla es una vida de `pasos` pasos en el mundo Pong (`bioelastic/mundo/pong.py`). Los primeros
10 000 pasos son la sesión comparable con DishBrain (20 minutos: el azar completa unos 70
peloteos, como los 69 de DishBrain), con sus métricas en los primeros 2 500 pasos (minutos 0 a 5) y
en los 7 500 siguientes (minutos 6 a 20). La vida entera mide cuánto y qué tan rápido aprende.

    python experiments/exp_pong.py correr COND [COND ...] --semillas 0-99 [--dir results/pong/medicion]
    python experiments/exp_pong.py analizar [--dir results/pong/medicion]
    python experiments/exp_pong.py piloto_rl            # elección de hiperparámetros del RL (semillas 100+)

Caché por semilla (`<dir>/<cond>/s<semilla>.json`): una corrida cortada se retoma sin repetir.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from dataclasses import replace  # noqa: E402

from bioelastic.mundo.pong import (VERSIONES, AgenteAzar, AgenteInterceptor, AgentePong, AgenteSeguidor,  # noqa: E402
                                   ConfigPong, jugar, metricas, recortar)
from bioelastic.mundo.pong_rl import AgenteA2C, AgenteDQN, AgentePPO  # noqa: E402

CRITERIOS = RAIZ / "experiments" / "pong_criterios.json"
VIDEOS = RAIZ / "results" / "pong" / "videos"
VENTANA_SERIE = 2500
CUADROS_VIDEO = 450            # 15 s a 30 cuadros por segundo, un paso por cuadro


def _criterios() -> dict:
    return json.loads(CRITERIOS.read_text())


def fabrica(cond: str, cfg: ConfigPong, semilla: int, rl: dict | None = None):
    if cond in VERSIONES:
        return AgentePong(cfg, semilla, cond)
    if cond == "azar":
        return AgenteAzar(cfg, semilla)
    if cond == "seguidor":
        return AgenteSeguidor(cfg, semilla)
    if cond == "interceptor":
        return AgenteInterceptor(cfg, semilla)
    base, _, var = cond.partition(":")
    if var:
        kw = json.loads(var)
    else:
        rl = rl if rl is not None else _criterios()["rl_hiperparametros"]
        kw = dict(rl[base])
    return {"dqn": AgenteDQN, "a2c": AgenteA2C, "ppo": AgentePPO}[base](cfg, semilla, **kw)


def ventanas_video(pasos: int) -> list[tuple[int, int]]:
    """Al principio, a un cuarto, a la mitad y al final del tramo de dificultad fija."""
    W = CUADROS_VIDEO
    return [(0, W), (pasos // 4, pasos // 4 + W), (pasos // 2, pasos // 2 + W), (pasos - W, pasos)]


def codigo() -> str:
    import subprocess
    h = subprocess.run(["git", "-C", str(RAIZ), "rev-parse", "--short=7", "HEAD"], capture_output=True,
                       text=True).stdout.strip()
    sucio = subprocess.run(["git", "-C", str(RAIZ), "status", "--porcelain", "--", "bioelastic"],
                           capture_output=True, text=True).stdout.strip()
    return f"v0.3-dev · {h}" + (" (con cambios sin commit)" if sucio else "")


def metricas_evolucion(r: dict, desde: int) -> dict:
    """Tramo del mundo que evoluciona: nivel alcanzado, pasos en cada nivel (lo que tarda en volver a
    dominar tras cada escalón) y largo medio y tasa de golpe por nivel."""
    if r["pasos"] <= desde:
        return {}
    cambios = [c[0] for c in r["cambios"]]
    bordes = [desde] + cambios
    pasos_nivel = [b - a for a, b in zip(bordes[:-1], bordes[1:])]
    por_nivel = {}
    for t, g, n in (e for e in r["eventos"] if e[0] > desde):
        d = por_nivel.setdefault(int(n), [0, 0])
        d[0 if g == 1 else 1] += 1
    return {"nivel_final": r["nivel_final"], "cambios": cambios, "pasos_por_nivel": pasos_nivel,
            "bloques_subida": r.get("bloques_subida", []),
            "pasos_por_nivel_medio": float(np.mean(pasos_nivel)) if pasos_nivel else float(r["pasos"] - desde),
            "por_nivel": {n: {"golpes": a, "errores": b, "largo_medio": a / max(b, 1), "tasa_golpe": a / (a + b)}
                          for n, (a, b) in sorted(por_nivel.items())}}


def una_vida(cond: str, semilla: int, pasos: int, sesion: int, grabar: bool, rl: dict | None = None,
             desde: int = 0, fija: int | None = None) -> dict:
    """Una vida. Con `desde` > 0, el mundo evoluciona desde ese paso (con pasos > desde). `fija` es el
    largo del tramo de dificultad fija (las métricas de la vida se miden en ese tramo)."""
    cfg = replace(ConfigPong(), evolucion_desde=desde)
    fija = fija or pasos
    t0 = time.time()
    ag = fabrica(cond, cfg, semilla, rl)
    r = jugar(ag, cfg, semilla, pasos, serie=VENTANA_SERIE, grabar=ventanas_video(fija) if grabar else None,
              grabar_niveles=300 if grabar and pasos > desde > 0 else 0)
    serie = [list(v) for v in r["serie"]]
    tasas = [v[1] / (v[1] + v[2]) if v[1] + v[2] else float("nan") for v in serie]
    nf = sum(1 for v in serie if v[0] <= fija)
    rf = recortar(r, fija)
    rf["eventos"] = [e[:2] for e in rf["eventos"]]
    out = {"cond": cond, "semilla": semilla, "pasos": r["pasos"], "pasos_fija": fija, "segundos": time.time() - t0,
           "codigo": codigo(), "sesion": metricas(recortar(r, sesion)), "vida": metricas(rf, corte=0.8),
           "serie": serie, "tasas": tasas[:nf], "tasas_todas": tasas, "spikes_por_paso": r["spikes_por_paso"],
           "sinapsis_por_paso": r["sinapsis_por_paso"], "E_final": r["E_final"],
           "t_sin_energia": r["t_sin_energia"], "E_min": min([v[4] for v in serie] or [r["E_final"]]),
           "spikes_fija": float(np.mean([v[3] for v in serie if v[0] <= fija])) if nf else r["spikes_por_paso"],
           "evolucion": metricas_evolucion(r, desde) if desde > 0 else {}}
    if out["evolucion"]:
        out["evolucion"]["spikes_por_paso"] = float(np.mean([v[3] for v in serie if v[0] > desde]))
    if grabar:
        out["grabacion"] = r["grabacion"]
        out["escalones"] = r["escalones"]
        out["cfg"] = r["cfg"]
    return out


def correr(conds: list[str], semillas: list[int], d: pathlib.Path, crit: dict, grabar_semillas: set[int],
           rl: dict | None = None) -> None:
    evo = set(range(*crit["semillas_evolucion"]))
    desde = crit["evolucion_desde"]
    for cond in conds:
        (d / cond).mkdir(parents=True, exist_ok=True)
        for s in semillas:
            f = d / cond / f"s{s}.json"
            if f.exists():
                continue
            pasos = crit["pasos_vida_evolucion"] if s in evo else crit["pasos_vida"]
            res = una_vida(cond, s, pasos, crit["pasos_sesion"], s in grabar_semillas, rl, desde=desde,
                           fija=crit["pasos_vida"])
            if "grabacion" in res:
                (VIDEOS / "registros").mkdir(parents=True, exist_ok=True)
                g = {"version": cond, "semilla": s, "tipo_semilla": "medición" if s < 100 else "calibración",
                     "pasos": pasos, "codigo": res["codigo"], "cfg": res.pop("cfg"),
                     "grabacion": res.pop("grabacion"), "escalones": res.pop("escalones")}
                (VIDEOS / "registros" / f"{d.name}_{cond}_s{s}.json").write_text(json.dumps(g))
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(res, default=float))
            os.replace(tmp, f)
            print(f"{cond} s{s} {res['segundos']:.0f}s sesion {res['sesion']['primera']['largo_medio']:.2f}->"
                  f"{res['sesion']['resto']['largo_medio']:.2f} final {res['vida']['resto']['tasa_golpe']:.3f}"
                  f" nivel {res['evolucion'].get('nivel_final', '-')}", flush=True)


# ------------------------------------------------------------------ análisis
def _cargar(d: pathlib.Path, cond: str, semillas: list[int]) -> list[dict]:
    R = []
    for s in semillas:
        f = d / cond / f"s{s}.json"
        if f.exists():
            R.append(json.loads(f.read_text()))
    return R


def pasos_hasta_criterio(r: dict, umbral: float) -> float:
    """Fin de la primera ventana de 2 500 pasos con tasa de golpe >= umbral; si no llega, el largo de
    la vida (censurado)."""
    for v, q in zip(r["serie"], r["tasas"]):
        if q == q and q >= umbral:
            return float(v[0])
    return float(r["pasos"])


def llega(r: dict, umbral: float) -> bool:
    return any(q == q and q >= umbral for q in r["tasas"])


def _t975(n: int) -> float:
    from scipy import stats
    return float(stats.t.ppf(0.975, n - 1))


def ic_media(x) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    m = float(x.mean()) if n else float("nan")
    h = _t975(n) * float(x.std(ddof=1)) / np.sqrt(n) if n > 1 else float("nan")
    return {"n": n, "media": m, "ic95": [m - h, m + h]}


def comparar(a, b, ba, bb) -> dict:
    """A y B pareadas por semilla: diferencia media A - B con IC 95 % (t pareada); McNemar exacto
    unilateral sobre el resultado binario en las dos direcciones (README 5.2)."""
    from scipy import stats
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    dlt = (a - b)[ok]
    c = ic_media(dlt)
    ba, bb = np.asarray(ba, bool), np.asarray(bb, bool)
    x = int((ba & ~bb).sum())
    y = int((~ba & bb).sum())
    pa = float(stats.binomtest(x, x + y, 0.5, alternative="greater").pvalue) if x + y else 1.0
    pb = float(stats.binomtest(y, x + y, 0.5, alternative="greater").pvalue) if x + y else 1.0
    return {"n": c["n"], "media": c["media"], "ic95": c["ic95"], "mcnemar_solo_a": x, "mcnemar_solo_b": y,
            "p_a_mejor": pa, "p_b_mejor": pb}


def veredicto(c: dict) -> str:
    """gana: IC > 0 y McNemar no a favor de B; pierde: IC < 0 y McNemar no a favor de A; si no, empata."""
    if c["ic95"][0] > 0 and c["p_b_mejor"] >= 0.05:
        return "gana"
    if c["ic95"][1] < 0 and c["p_a_mejor"] >= 0.05:
        return "pierde"
    return "empata"


def resumen_cond(R: list[dict], crit: dict) -> dict:
    u = crit["criterio_tasa"]
    ses = lambda k, w: [r["sesion"][w][k] for r in R]  # noqa: E731
    return {
        "n": len(R),
        "sesion": {w: {k: ic_media(ses(k, w)) for k in ("largo_medio", "aces", "largos", "tasa_golpe",
                                                         "largo_medio_peloteos", "peloteos")}
                   for w in ("primera", "resto")},
        "mejora_sesion_largo": ic_media([r["sesion"]["resto"]["largo_medio"] - r["sesion"]["primera"]["largo_medio"]
                                         for r in R]),
        "tasa_final": ic_media([r["vida"]["resto"]["tasa_golpe"] for r in R]),
        "llega_al_criterio": float(np.mean([llega(r, u) for r in R])),
        "pasos_hasta_criterio": ic_media([pasos_hasta_criterio(r, u) for r in R]),
        "spikes_por_paso": ic_media([r["spikes_fija"] for r in R]),
        "E_final": ic_media([r["E_final"] for r in R]),
        "curva_tasa": [float(np.nanmean([r["tasas"][i] for r in R if len(r["tasas"]) > i]))
                       for i in range(max(len(r["tasas"]) for r in R))],
        "evolucion": _resumen_evolucion([r for r in R if r.get("evolucion")], crit),
        "deuda": _deuda(R, crit),
    }


def _deuda(R: list[dict], crit: dict) -> dict:
    """Con la regla de muerte de W2 y W4, la vida termina al quedarse sin energía: t_sin_energia es el
    paso en que habría muerto. Se informa sobre el tramo de dificultad fija (pasos_vida)."""
    T = crit["pasos_vida"]
    t = [r["t_sin_energia"] for r in R]
    muertas = [x for x in t if x is not None and x <= T]
    emin = [min([v[4] for v in r["serie"] if v[0] <= T] or [r["E_final"]]) for r in R]
    return {"fraccion_que_habria_muerto": len(muertas) / len(R),
            "paso_de_muerte_mediana": float(np.median(muertas)) if muertas else None,
            "paso_de_muerte_p10_p90": [float(np.percentile(muertas, 10)), float(np.percentile(muertas, 90))]
            if muertas else None,
            "energia_minima_en_cortes": ic_media(emin),
            "energia_minima_peor": float(min(emin))}


def _resumen_evolucion(R: list[dict], crit: dict) -> dict:
    if not R:
        return {}
    ev = [r["evolucion"] for r in R]
    niveles = sorted({int(n) for e in ev for n in e["por_nivel"]})
    por_nivel = {}
    for n in niveles:
        xs = [e["por_nivel"][str(n)] if str(n) in e["por_nivel"] else e["por_nivel"].get(n) for e in ev]
        xs = [x for x in xs if x]
        pasos = [e["pasos_por_nivel"][n] for e in ev if len(e["pasos_por_nivel"]) > n]
        por_nivel[n] = {"vidas": len(xs), "largo_medio": float(np.mean([x["largo_medio"] for x in xs])),
                        "tasa_golpe": float(np.mean([x["tasa_golpe"] for x in xs])),
                        "pasos_hasta_dominar_mediana": float(np.median(pasos)) if pasos else None,
                        "vidas_que_lo_dominan": len(pasos)}
    return {"n": len(R), "nivel_final": ic_media([e["nivel_final"] for e in ev]),
            "nivel_final_mediana": float(np.median([e["nivel_final"] for e in ev])),
            "fraccion_nivel_binario": float(np.mean([e["nivel_final"] >= crit["nivel_binario"] for e in ev])),
            "pasos_por_nivel_medio": ic_media([e["pasos_por_nivel_medio"] for e in ev]),
            "spikes_por_paso": ic_media([e["spikes_por_paso"] for e in ev]), "por_nivel": por_nivel}


def analizar(d: pathlib.Path) -> dict:
    crit = _criterios()
    sem = list(range(*crit["semillas_medicion"]))
    conds = [c for c in crit["condiciones"] if (d / c).exists()]
    datos = {c: _cargar(d, c, sem) for c in conds}
    out = {"semillas": sem, "condiciones": {c: resumen_cond(R, crit) for c, R in datos.items() if R}}
    u = crit["criterio_tasa"]
    azar_q95 = crit["azar_tasa_resto_p95"]

    def par(A: str, B: str, metrica: str) -> dict | None:
        if A not in datos or B not in datos:
            return None
        ra = {r["semilla"]: r for r in datos[A]}
        rb = {r["semilla"]: r for r in datos[B]}
        ss = sorted(set(ra) & set(rb))
        if metrica in ("nivel_final", "pasos_nivel", "spikes_evo"):
            ss = [x for x in ss if ra[x]["evolucion"] and rb[x]["evolucion"]]
            if not ss:
                return None
        nb = crit["nivel_binario"]
        f = {
            "nivel_final": lambda r: r["evolucion"]["nivel_final"],
            "pasos_nivel": lambda r: -r["evolucion"]["pasos_por_nivel_medio"],   # menos pasos es mejor
            "largo_resto": lambda r: r["sesion"]["resto"]["largo_medio"],
            "tasa_final": lambda r: r["vida"]["resto"]["tasa_golpe"],
            "pasos_criterio": lambda r: -pasos_hasta_criterio(r, u),     # más alto es mejor
            "spikes": lambda r: -r["spikes_fija"],                        # menos es mejor
            "spikes_evo": lambda r: -r["evolucion"]["spikes_por_paso"],
            "mejora_sesion": lambda r: r["sesion"]["resto"]["largo_medio"] - r["sesion"]["primera"]["largo_medio"],
        }[metrica]
        binario = {
            "nivel_final": lambda r: r["evolucion"]["nivel_final"] >= nb,
            "pasos_nivel": lambda r: r["evolucion"]["nivel_final"] >= nb,
            "largo_resto": lambda r: r["sesion"]["resto"]["tasa_golpe"] > azar_q95,
            "mejora_sesion": lambda r: r["sesion"]["resto"]["tasa_golpe"] > azar_q95,
            "tasa_final": lambda r: llega(r, u),
            "pasos_criterio": lambda r: llega(r, u),
            "spikes": lambda r: llega(r, u),
            "spikes_evo": lambda r: r["evolucion"]["nivel_final"] >= nb,
        }[metrica]
        c = comparar([f(ra[s]) for s in ss], [f(rb[s]) for s in ss], [binario(ra[s]) for s in ss],
                     [binario(rb[s]) for s in ss])
        c["veredicto"] = veredicto(c)
        return c

    def prioridad(A: str, B: str, metricas_=("tasa_final", "pasos_criterio", "spikes")) -> dict:
        """Regla de prioridad (README 2.5): 1 mejor aprendizaje, 2 más rápido, 3 menos energía (spikes por
        paso, solo entre versiones de la red: el RL y los controles no cuentan spikes); cada nivel decide
        solo si el anterior empata."""
        niveles = []
        if B not in VERSIONES:
            metricas_ = metricas_[:2]
        for m in metricas_:
            c = par(A, B, m)
            if c is None:
                return {"niveles": niveles, "decide": None, "veredicto": None}
            niveles.append({"metrica": m, **c})
            if c["veredicto"] != "empata":
                return {"niveles": niveles, "decide": m, "veredicto": c["veredicto"]}
        return {"niveles": niveles, "decide": None, "veredicto": "empata"}

    comps = {}
    for A, B in crit["comparaciones_prioridad"]:
        comps[f"{A}_vs_{B}"] = prioridad(A, B)
    for A, B in crit["comparaciones_evolucion"]:
        comps[f"{A}_vs_{B}_evolucion"] = prioridad(A, B, ("nivel_final", "pasos_nivel", "spikes_evo"))
    for A, B in crit["comparaciones_sesion"]:
        comps[f"{A}_vs_{B}_sesion"] = {"largo_resto": par(A, B, "largo_resto"), "mejora": par(A, B, "mejora_sesion")}
    out["comparaciones"] = comps
    # DishBrain: cifras publicadas, leídas de la figura 5B de Kagan et al. 2022
    db = crit["dishbrain_publicado"]
    dfl = out["condiciones"].get("default")
    if dfl:
        lr = dfl["sesion"]["resto"]["largo_medio"]
        mj = dfl["mejora_sesion_largo"]
        out["frente_a_dishbrain"] = {
            "largo_6_20_default": lr, "largo_6_20_hcc": db["HCC"]["largo"][1],
            "veredicto_largo": ("supera" if lr["ic95"][0] > db["HCC"]["largo"][1] else
                                "debajo" if lr["ic95"][1] < db["HCC"]["largo"][1] else "a la par"),
            "mejora_default": mj, "mejora_hcc": db["HCC"]["largo"][1] - db["HCC"]["largo"][0],
            "veredicto_mejora": ("supera" if mj["ic95"][0] > db["HCC"]["largo"][1] - db["HCC"]["largo"][0] else
                                 "debajo" if mj["ic95"][1] < db["HCC"]["largo"][1] - db["HCC"]["largo"][0]
                                 else "a la par")}
    f = d / "resumen.json"
    f.write_text(json.dumps(out, indent=1, default=float))
    return out


# ------------------------------------------------------------------ elección del RL (semillas piloto)
CANDIDATOS_RL = {
    "dqn": [dict(lr=3e-4, eps_pasos=2500), dict(lr=3e-4, eps_pasos=5000, eps_fin=0.01),
            dict(lr=1e-3, eps_pasos=5000, eps_fin=0.01), dict(lr=1e-4, eps_pasos=5000, eps_fin=0.01)],
    "a2c": [dict(lr=3e-3), dict(lr=1e-2), dict(lr=1e-2, entropia=0.001)],
    "ppo": [dict(lr=1e-3, horizonte=128, minilote=32, epocas=10), dict(lr=1e-3, horizonte=64, minilote=32, epocas=8),
            dict(lr=3e-3, horizonte=128, minilote=32, epocas=10)],
}


def piloto_rl(d: pathlib.Path, semillas: list[int], pasos: int) -> dict:
    """Cada candidato en las semillas piloto; se elige el de mayor tasa de golpe media en toda la vida
    (el área bajo la curva: junta rapidez y nivel final)."""
    elegidos = {}
    for base, cands in CANDIDATOS_RL.items():
        filas = []
        for kw in cands:
            cond = f"{base}:{json.dumps(kw, sort_keys=True)}"
            nombre = base + "_" + "_".join(f"{k}{v}" for k, v in sorted(kw.items()))
            sub = d / nombre
            sub.mkdir(parents=True, exist_ok=True)
            R = []
            for s in semillas:
                f = sub / f"s{s}.json"
                if not f.exists():
                    res = una_vida(cond, s, pasos, 10000, False)
                    f.write_text(json.dumps(res, default=float))
                R.append(json.loads(f.read_text()))
            auc = float(np.mean([np.nanmean(r["tasas"]) for r in R]))
            fin = float(np.mean([r["vida"]["resto"]["tasa_golpe"] for r in R]))
            ses = float(np.mean([r["sesion"]["resto"]["largo_medio"] for r in R]))
            filas.append({"hiper": kw, "tasa_media_vida": auc, "tasa_final": fin, "largo_sesion_6_20": ses})
            print(base, kw, f"auc {auc:.3f} final {fin:.3f} sesion {ses:.2f}", flush=True)
        mejor = max(filas, key=lambda x: x["tasa_media_vida"])
        elegidos[base] = {"elegido": mejor["hiper"], "candidatos": filas}
    (d / "eleccion_rl.json").write_text(json.dumps(elegidos, indent=1))
    return elegidos


def _rango(s: str) -> list[int]:
    out = []
    for p in s.split(","):
        a, _, b = p.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("correr")
    a.add_argument("conds", nargs="+")
    a.add_argument("--semillas", default="0-99")
    a.add_argument("--dir", default=str(RAIZ / "results" / "pong" / "medicion"))
    a.add_argument("--grabar", default="", help="semillas con grabación para videos")
    b = sub.add_parser("analizar")
    b.add_argument("--dir", default=str(RAIZ / "results" / "pong" / "medicion"))
    c = sub.add_parser("piloto_rl")
    c.add_argument("--dir", default=str(RAIZ / "results" / "pong" / "piloto_rl"))
    c.add_argument("--semillas", default="100-109")
    c.add_argument("--pasos", type=int, default=50000)
    args = ap.parse_args()
    if args.cmd == "correr":
        crit = _criterios()
        correr(args.conds, _rango(args.semillas), pathlib.Path(args.dir), crit,
               set(_rango(args.grabar)) if args.grabar else set())
    elif args.cmd == "analizar":
        out = analizar(pathlib.Path(args.dir))
        print(json.dumps({"comparaciones": {k: v.get("veredicto") if isinstance(v, dict) and "veredicto" in v
                                            else v for k, v in out["comparaciones"].items()},
                          "frente_a_dishbrain": out.get("frente_a_dishbrain")}, indent=1, default=float))
    else:
        piloto_rl(pathlib.Path(args.dir), _rango(args.semillas), args.pasos)


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior()         # medición cerrada: su «default» es el de entonces, sin sueño (README 6.26)
    main()
