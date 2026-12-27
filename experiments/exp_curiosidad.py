"""Curiosidad y memoria temporal (README 6.28): las hipótesis C y D contra el default vigente.

C, la necesidad de saber mueve la acción: `CerebroTasas(curiosidad=w)`, la novedad del percepto como
premio intrínseco del TD, por necesidad (cerebro.py). D, predecir más lejos que el paso siguiente:
`CerebroTasas(prospectiva=(0.8, 0.95))`, la representación sucesora del símbolo con dos escalas de
tiempo, cuyo error baja a las ocultas. Las dos son mecanismos generales: el mismo cerebro y los mismos
parámetros en todos los mundos. Criterios en `experiments/curiosidad_criterios.json`, preinscritos antes
de medir; W4 en `results/mundo/criterios_necesidad_cur.json`.

Mundos (cada semilla es una vida; caché por semilla en results/curiosidad/<mundo>/<dir>/<cond>/s<semilla>.json):
  montana   MountainCar con el premio escaso (la batería de 6.21)
  breakout  Breakout de MinAtar (6.21), con la sonda de la columna de llegada
  carro     CartPole (6.21)
  pong8     Pong con la entrada de DishBrain (6.19): sesión, vida fija y mundo que evoluciona, con la sonda
  pong32    Pong con 32 + 32 sitios (la variante diagnóstica de 6.19.1), mundo que evoluciona, con la sonda
  w4        W4 por la regla 8 (experiments/exp_necesidad.py con NECESIDAD=cur)

    python experiments/exp_curiosidad.py calibrar                  # w de C en MountainCar (semillas piloto)
    python experiments/exp_curiosidad.py correr MUNDO COND [COND ...] --semillas A-B [--dir medicion]
    python experiments/exp_curiosidad.py w4 COND[,COND] A-B        # vidas de W4
    python experiments/exp_curiosidad.py analizar [MUNDO ...]
    python experiments/exp_curiosidad.py veredicto                 # la decisión preinscrita
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time
from dataclasses import replace

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "experiments"))

from bioelastic.mundo import breakout as BK  # noqa: E402
from bioelastic.mundo import carro as CP  # noqa: E402
from bioelastic.mundo import montana as MC  # noqa: E402
from bioelastic.mundo import pong as PG  # noqa: E402
from bioelastic.mundo.juegos import AgenteCerebro  # noqa: E402
from bioelastic.mundo.pong import VERSIONES  # noqa: E402

CRITERIOS = RAIZ / "experiments" / "curiosidad_criterios.json"
SALIDA = RAIZ / "results" / "curiosidad"
SERIE = 5000                 # ventana de la serie de los juegos de la batería
SERIE_PONG = 2500            # ventana de la serie de Pong (6.19)
GAMMAS_D = (0.8, 0.95)
OCULTAS_GRANDE = (38, 38)
PARCHES: list[str] = []      # lo que un experimento cambió del cerebro en este proceso: con algo acá no se usa el núcleo
EXPLORAR_AZAR: list[int] = []  # la semilla con que se reparte al azar lo que enseña a explorar (control «_azar»), que el núcleo sí tiene


def criterios() -> dict:
    return json.loads(CRITERIOS.read_text()) if CRITERIOS.exists() else {}


def registrar_versiones(crit: dict | None = None) -> None:
    """Las condiciones de esta prueba como versiones del cerebro (pong.VERSIONES): cu (C con el w fijado),
    pr (D), cupr (las dos) y cu_<w> (calibración)."""
    crit = criterios() if crit is None else crit
    w = (crit.get("fijados") or {}).get("curiosidad")
    VERSIONES["pr"] = dict(prospectiva=GAMMAS_D)
    VERSIONES["grande"] = dict(ocultas=OCULTAS_GRANDE)      # control de capacidad (enmienda 3)
    if w is not None:
        VERSIONES["cu"] = dict(curiosidad=float(w))
        VERSIONES["cupr"] = dict(curiosidad=float(w), prospectiva=GAMMAS_D)


def version(cond: str) -> str:
    if cond.startswith("cu_") and cond not in VERSIONES:
        VERSIONES[cond] = dict(curiosidad=float(cond[3:]))
    return cond


def codigo() -> str:
    h = subprocess.run(["git", "-C", str(RAIZ), "rev-parse", "--short=7", "HEAD"], capture_output=True,
                       text=True).stdout.strip()
    sucio = subprocess.run(["git", "-C", str(RAIZ), "status", "--porcelain", "--", "bioelastic"],
                           capture_output=True, text=True).stdout.strip()
    return f"v0.3-dev · {h}" + (" (con cambios sin commit)" if sucio else "")


# ------------------------------------------------------------------ sonda lineal (descriptiva)
def sonda(H: np.ndarray, X: np.ndarray, y: np.ndarray, lam: float = 1e-3) -> dict:
    """Regresión lineal con cresta (lambda lam n) ajustada en la primera mitad y R^2 en la segunda, desde
    las ocultas, desde la entrada sensorial y desde las dos. Solo lee: no cambia la vida."""
    n = len(y)
    if n < 200:
        return {"n": int(n)}
    k = n // 2
    out = {"n": int(n)}
    for nombre, Z in (("ocultas", H), ("entrada", X), ("ambas", np.concatenate([H, X], 1))):
        Zt, Zs, yt, ys = Z[:k], Z[k:], y[:k], y[k:]
        mz, my = Zt.mean(0), yt.mean()
        A = Zt - mz
        w = np.linalg.solve(A.T @ A + lam * k * np.eye(A.shape[1]), A.T @ (yt - my))
        p = (Zs - mz) @ w + my
        sst = float(((ys - ys.mean()) ** 2).sum())
        out[nombre] = float(1.0 - ((ys - p) ** 2).sum() / sst) if sst > 0 else float("nan")
    return out


class _Saturacion:
    """Fracción de unidades ocultas saturadas (actividad > 0.95), muestreada cada 50 pasos (descriptivo)."""

    def __init__(self):
        self.s, self.n = 0.0, 0

    def anotar(self, t: int, red) -> None:
        if t % 50 == 0:
            self.s += float((red.h > 0.95).mean())
            self.n += 1

    def media(self) -> float:
        return self.s / max(self.n, 1)


class _Registro:
    """Ventanas [t0, t1) en las que se guardan las ocultas, la entrada sensorial y el objetivo de la sonda."""

    def __init__(self, ventanas):
        self.v = {f"{a}-{b}": (a, b, [], [], []) for a, b in ventanas}

    def anotar(self, t: int, red, y: float) -> None:
        for a, b, H, X, Y in self.v.values():
            if a <= t < b:
                H.append(np.asarray(red.h, np.float32).copy())
                X.append(np.asarray(red._x_prev, np.float32).copy())
                Y.append(float(y))

    def resultado(self) -> dict:
        return {k: (sonda(np.array(H), np.array(X), np.array(Y)) if Y else {"n": 0})
                for k, (a, b, H, X, Y) in self.v.items()}


# ------------------------------------------------------------------ juegos de la batería (6.21)
JUEGOS = {"montana": (MC, MC.ConfigMontana, MC.MundoMontana), "breakout": (BK, BK.ConfigBreakout, BK.MundoBreakout),
          "carro": (CP, CP.ConfigCarro, CP.MundoCarro)}


def vida_juego(juego: str, cond: str, semilla: int, pasos: int, sonda_pasos: int = 0,
               grabar: list | None = None) -> dict:
    """Una vida en un juego de la batería, como juegos.vivir, con la sonda de Breakout (la columna de
    llegada de la pelota relativa a la paleta, mientras la pelota baja) en los últimos sonda_pasos."""
    if not grabar and (not PARCHES or EXPLORAR_AZAR):
        import con_nucleo
        r = con_nucleo.juego(juego, cond, version(cond), semilla, pasos, SERIE, codigo(), *EXPLORAR_AZAR)
        if r is not None:
            return r
    mod, Cfg, Mundo = JUEGOS[juego]
    t0, c0 = time.time(), time.process_time()
    m = Mundo(Cfg(), semilla)
    ag = AgenteCerebro(mod.Interfaz, semilla, version(cond))
    reg = _Registro([(pasos - sonda_pasos, pasos)]) if (sonda_pasos and juego == "breakout") else None
    graba = [{"t0": int(a), "t1": int(b), "cuadros": []} for a, b in (grabar or [])]
    o = m.observar()
    spk = syn = vs = 0.0
    serie = []
    sat = _Saturacion()
    for t in range(pasos):
        a = ag.paso(o)
        sat.anotar(t, ag.red)
        if reg is not None and o.direccion in (2, 3) and not o.nuevo:
            reg.anotar(t, ag.red, BK.llegada(o) - o.pos)
        s_, y_ = float(ag.spikes), float(ag.sinapsis)
        spk += s_
        syn += y_
        vs += s_
        o = m.paso(a, s_, y_)
        for gr in graba:
            if gr["t0"] <= t < gr["t1"]:
                gr["cuadros"].append(m.cuadro())
        if (t + 1) % SERIE == 0:
            serie.append([t + 1, vs / SERIE, float(o.E)])
            vs = 0.0
    T = max(m.t, 1)
    from exp_bateria import compactar
    out = {"juego": juego, "cond": cond, "semilla": semilla, "pasos": m.t, "segundos": time.time() - t0,
           "cpu_s": time.process_time() - c0, "codigo": codigo(), "ep": compactar(m.episodios),
           "spikes_por_paso": spk / T, "sinapsis_por_paso": syn / T, "E_final": float(o.E), "serie": serie,
           "saturadas": sat.media(),
           "cuenta": {k: float(v) for k, v in ag.red.cuenta.items()}}
    if reg is not None:
        out["sonda"] = reg.resultado()
    if grabar:
        out["grabacion"] = graba
    return out


# ------------------------------------------------------------------ Pong (6.19 y 6.19.1)
def cfg_pong(mundo: str, desde: int) -> PG.ConfigPong:
    c = replace(PG.ConfigPong(), evolucion_desde=desde)
    return replace(c, sitios=32, sitios_paleta=32) if mundo == "pong32" else c


def vida_pong(mundo: str, cond: str, semilla: int, pasos: int, fija: int, sesion: int, sonda_pasos: int,
              grabar: list | None = None) -> dict:
    """Una vida de Pong como la de exp_pong.una_vida: sesión comparable (primeros `sesion` pasos), vida con
    dificultad fija (hasta `fija`) y mundo que evoluciona desde `fija`. Sonda: la altura de llegada de la
    pelota relativa a la paleta (método de las imágenes), mientras la pelota va hacia la paleta, en los
    últimos sonda_pasos del tramo fijo y de la vida."""
    from exp_pong import metricas_evolucion, recortar
    cfg = cfg_pong(mundo, fija)
    if mundo == "pong8" and not grabar and not PARCHES:
        import con_nucleo
        r = con_nucleo.pong8(cond, version(cond), semilla, pasos, fija, sesion, cfg, SERIE_PONG, codigo())
        if r is not None:
            return r
    t0, c0 = time.time(), time.process_time()
    ag = PG.AgentePong(cfg, semilla, version(cond))
    reg = _Registro([(fija - sonda_pasos, fija), (pasos - sonda_pasos, pasos)])
    paso_orig = ag.paso
    reloj = [0]
    sat = _Saturacion()

    def paso(o):
        a = paso_orig(o)
        sat.anotar(reloj[0], ag.red)
        if o.bola and o.vx > 0:
            reg.anotar(reloj[0], ag.red, PG.llegada(o, cfg) - o.py)
        reloj[0] += 1
        return a

    ag.paso = paso
    r = PG.jugar(ag, cfg, semilla, pasos, serie=SERIE_PONG, grabar=grabar)
    serie = [list(v) for v in r["serie"]]
    tasas = [v[1] / (v[1] + v[2]) if v[1] + v[2] else float("nan") for v in serie]
    nf = sum(1 for v in serie if v[0] <= fija)
    rf = recortar(r, fija)
    out = {"mundo": mundo, "cond": cond, "semilla": semilla, "pasos": r["pasos"], "pasos_fija": fija,
           "segundos": time.time() - t0, "cpu_s": time.process_time() - c0, "codigo": codigo(),
           "sesion": PG.metricas(recortar(r, sesion)), "vida": PG.metricas(rf, corte=0.8), "serie": serie,
           "tasas": tasas[:nf], "spikes_por_paso": r["spikes_por_paso"], "sinapsis_por_paso": r["sinapsis_por_paso"],
           "E_final": r["E_final"], "saturadas": sat.media(),
           "spikes_fija": float(np.mean([v[3] for v in serie if v[0] <= fija])) if nf else r["spikes_por_paso"],
           "evolucion": metricas_evolucion(r, fija) if pasos > fija else {},
           "cuenta": {k: float(v) for k, v in ag.red.cuenta.items()}, "sonda": reg.resultado()}
    if out["evolucion"]:
        out["evolucion"]["spikes_por_paso"] = float(np.mean([v[3] for v in serie if v[0] > fija]))
    if grabar:
        out["grabacion"] = r["grabacion"]
        out["cfg"] = r["cfg"]
    return out


# ------------------------------------------------------------------ correr con caché por semilla
def _guardar(f: pathlib.Path, datos: dict) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(datos, default=float))
    os.replace(tmp, f)


def correr(mundo: str, conds: list[str], semillas: list[int], d: str, pasos: int | None = None,
           grabar: dict | None = None) -> None:
    crit = criterios()
    cm = crit.get("mundos", {}).get(mundo, {})
    for cond in conds:
        for s in semillas:
            f = SALIDA / mundo / d / cond / f"s{s}.json"
            if f.exists():
                continue
            gr = (grabar or {}).get(s)
            if mundo in JUEGOS:
                P = pasos or cm["pasos_vida"]
                res = vida_juego(mundo, cond, s, P, cm.get("sonda_pasos", 0), gr)
            else:
                P = pasos or cm["pasos_vida"]
                res = vida_pong(mundo, cond, s, P, cm["pasos_fija"], cm.get("pasos_sesion", 10000),
                                cm.get("sonda_pasos", 5000), gr)
            if "grabacion" in res:
                # el formato de los registros de pong_video.py y juegos_video.py
                g = {"juego": mundo, "version": cond, "semilla": s,
                     "tipo_semilla": "medición" if d == "medicion" else "calibración", "pasos": P,
                     "codigo": res["codigo"], "grabacion": res.pop("grabacion"),
                     "cfg": res.pop("cfg", None) or dict(JUEGOS[mundo][1]().__dict__), "escalones": []}
                _guardar(SALIDA / mundo / "videos" / "registros" / f"{d}_{cond}_s{s}.json", g)
            _guardar(f, res)
            m = metricas(mundo, res)
            print(f"{mundo} {cond} s{s} cpu {res['cpu_s']:.0f}s " +
                  " ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in m.items()
                           if not isinstance(v, (dict, list))), flush=True)


# ------------------------------------------------------------------ métricas preinscritas
def metricas(mundo: str, r: dict) -> dict:
    if mundo in JUEGOS:
        from exp_bateria import _criterios as crit_bateria
        from exp_bateria import metricas_vida
        m = metricas_vida(mundo, r, crit_bateria())
        if mundo == "montana":
            m = {k: m[k] for k in ("final", "llega", "pasos_hasta", "exitos", "alguna_cima", "primer_exito",
                                   "primer_exito_episodio", "episodios")}
        else:
            m = {k: m[k] for k in ("final", "llega", "pasos_hasta", "episodios")}
        m["spikes"] = r["spikes_por_paso"]
        return m
    crit = criterios()
    cm = crit["mundos"][mundo]
    umbral = crit["pong"]["criterio_tasa"]
    pasos_hasta = next((float(v[0]) for v, q in zip(r["serie"], r["tasas"]) if q == q and q >= umbral),
                       float(r["pasos_fija"]))
    ev = r.get("evolucion") or {}
    return {"sesion_largo": r["sesion"]["resto"]["largo_medio"], "sesion_tasa": r["sesion"]["resto"]["tasa_golpe"],
            "tasa_final": r["vida"]["resto"]["tasa_golpe"], "llega_criterio": any(q == q and q >= umbral for q in r["tasas"]),
            "pasos_criterio": pasos_hasta, "spikes_fija": r["spikes_fija"],
            "nivel_final": ev.get("nivel_final", float("nan")),
            "pasos_por_nivel": ev.get("pasos_por_nivel_medio", float("nan")),
            "spikes_evolucion": ev.get("spikes_por_paso", float("nan")), "nivel_binario": cm.get("nivel_binario")}


# ------------------------------------------------------------------ calibración de w (C), semillas piloto
def calibrar() -> dict:
    """Grilla preinscrita de w en MountainCar con el premio escaso, semillas piloto: el mayor retorno
    final medio; empate dentro de `empate`: menos spikes por paso. Regla del borde: si el elegido queda en
    un borde, un punto más afuera (x/3 o x3), hasta dos por lado, en las mismas semillas, antes de elegir."""
    crit = criterios()
    cal = crit["calibracion_C"]
    sem = list(range(*cal["semillas"]))
    grilla = list(cal["grilla"])
    P = cal["pasos"]

    def medir(w):
        cond = f"cu_{w:g}"
        correr("montana", [cond], sem, "calibracion", P)
        R = [json.loads((SALIDA / "montana" / "calibracion" / cond / f"s{s}.json").read_text()) for s in sem]
        M = [metricas("montana", r) for r in R]
        return {"w": w, "final": float(np.mean([m["final"] for m in M])),
                "vidas_con_cima": int(sum(m["alguna_cima"] for m in M)),
                "vidas_umbral": int(sum(m["llega"] for m in M)),
                "spikes": float(np.mean([m["spikes"] for m in M]))}

    res = {w: medir(w) for w in grilla}
    correr("montana", ["default"], sem, "calibracion", P)
    R0 = [metricas("montana", json.loads((SALIDA / "montana" / "calibracion" / "default" / f"s{s}.json").read_text()))
          for s in sem]
    base = {"final": float(np.mean([m["final"] for m in R0])), "vidas_con_cima": int(sum(m["alguna_cima"] for m in R0))}

    def elegir():
        orden = sorted(res.values(), key=lambda x: (-x["final"], x["spikes"]))
        mejor = orden[0]
        empatados = [x for x in orden if mejor["final"] - x["final"] <= cal["empate"]]
        return min(empatados, key=lambda x: x["spikes"])["w"]

    extension = []
    for _ in range(2):
        w = elegir()
        ws = sorted(res)
        if w == ws[0]:
            nuevo = ws[0] / 3
        elif w == ws[-1]:
            nuevo = ws[-1] * 3
        else:
            break
        nuevo = float(f"{nuevo:.3g}")
        extension.append(nuevo)
        res[nuevo] = medir(nuevo)
    w = elegir()
    out = {"semillas": [sem[0], sem[-1]], "pasos": P, "grilla": grilla, "extension_borde": extension,
           "resultados": [res[k] for k in sorted(res)], "default": base, "elegido": w}
    _guardar(SALIDA / "montana" / "calibracion" / "eleccion.json", out)
    print(json.dumps(out, indent=1))
    return out


# ------------------------------------------------------------------ W4 (regla 8)
def _necesidad():
    os.environ["NECESIDAD"] = "cur"
    import exp_necesidad as N
    return N


def w4(conds: list[str], semillas: list[int]) -> None:
    N = _necesidad()
    N.correr(conds, semillas)


def veredicto_w4(cand: str, base: str = "vm", semillas=None) -> dict | None:
    """Regla 8 de 2.5 (criterios_necesidad_cur.json): vida cand - 0.9 base con IC > 0 y McNemar no
    significativo a favor de base; anticipación cand - base con IC > -0.03."""
    N = _necesidad()
    c = json.loads(N.CRITERIOS.read_text())
    sem = semillas or c["semillas_medicion"]
    R = {k: [N._hecho(f"{N.PREFIJO}_{k}_s{s}") for s in sem] for k in (cand, base)}
    if any(r is None for v in R.values() for r in v):
        return None
    M = c["margenes"]
    A, B = R[cand], R[base]
    vida09 = N.comparar(A, B, factor=1 - M["vida"])
    vida = N.comparar(A, B)
    ant = N.comparar(A, B, "pred_real_acierto")
    bal = N.comparar(A, B, "balance_por_paso")
    ea = N.comparar(A, B, "energia_aprender_por_paso")
    ok_vida = N.no_inferior(vida09, 0.0)
    ok_ant = ant["ic95"][0] > -M["anticipacion"]
    # flujos del libro de energía por paso (enmienda 2: la causa de la pérdida de vida)
    flu = {k: N.comparar([{**r, "x": r["flujos"][k] / max(r["vida"], 1)} for r in A],
                         [{**r, "x": r["flujos"][k] / max(r["vida"], 1)} for r in B], "x")
           for k in ("ingreso", "gasto", "penalidad", "dolor")}
    causa = None
    if not ok_vida:
        aprende_peor = ant["ic95"][1] < 0
        por_energia = (flu["gasto"]["ic95"][0] > 0 and not flu["penalidad"]["ic95"][0] > 0
                       and not flu["ingreso"]["ic95"][1] < 0)
        causa = ("aprende_peor" if aprende_peor else "costo_de_energia" if por_energia else "no_resuelta")
    out = {"cand": cand, "base": base, "n": len(sem), "vida_cand-0.9base": vida09, "vida": vida, "anticipacion": ant,
           "balance_por_paso": bal, "energia_aprender_por_paso": ea, "flujos_por_paso": flu,
           "causa_perdida_de_vida": causa,
           "medias": {k: {"vida": float(np.mean([r["vida"] for r in v])),
                          "anticipacion": float(np.mean([r["pred_real_acierto"] for r in v])),
                          "llegan_al_horizonte": int(sum(not r["murio"] for r in v))} for k, v in R.items()},
           "vida_no_inferior": bool(ok_vida), "anticipacion_no_inferior": bool(ok_ant),
           "no_empeora_w4": bool(ok_vida and ok_ant)}
    return out


# ------------------------------------------------------------------ análisis y veredicto
def _cargar(mundo: str, d: str, cond: str, semillas) -> dict:
    out = {}
    for s in semillas:
        f = SALIDA / mundo / d / cond / f"s{s}.json"
        if f.exists():
            out[s] = json.loads(f.read_text())
    return out


def _cmp(A: dict, B: dict, f, binario):
    from exp_bateria import comparar, veredicto
    ss = sorted(set(A) & set(B))
    if not ss:
        return None
    c = comparar([f(A[s]) for s in ss], [f(B[s]) for s in ss], [binario(A[s]) for s in ss],
                 [binario(B[s]) for s in ss])
    c["veredicto"] = veredicto(c)
    return c


def _prioridad(A: dict, B: dict, niveles) -> dict:
    """Regla de prioridad (2.5): cada nivel decide solo si el anterior empata. niveles: [(nombre, f, binario)],
    con f más alto = mejor."""
    out = []
    for nombre, f, b in niveles:
        c = _cmp(A, B, f, b)
        if c is None:
            return {"niveles": out, "decide": None, "veredicto": None}
        out.append({"metrica": nombre, **c})
        if c["veredicto"] != "empata":
            return {"niveles": out, "decide": nombre, "veredicto": c["veredicto"]}
    return {"niveles": out, "decide": None, "veredicto": "empata"}


def pruebas(mundo: str) -> dict:
    """Las pruebas preinscritas de un mundo: {nombre: (niveles)}; f sobre las métricas de una vida."""
    crit = criterios()
    if mundo in JUEGOS:
        def b(m):
            return m["llega"]
        return {mundo: [("final", lambda m: m["final"], b), ("pasos_hasta", lambda m: -m["pasos_hasta"], b),
                        ("spikes", lambda m: -m["spikes"], b)]}
    p95 = crit["pong"]["azar_tasa_resto_p95"]
    nb = crit["mundos"][mundo]["nivel_binario"]
    sesion = [("sesion_largo", lambda m: m["sesion_largo"], lambda m: m["sesion_tasa"] > p95)]
    vida = [("tasa_final", lambda m: m["tasa_final"], lambda m: m["llega_criterio"]),
            ("pasos_criterio", lambda m: -m["pasos_criterio"], lambda m: m["llega_criterio"]),
            ("spikes_fija", lambda m: -m["spikes_fija"], lambda m: m["llega_criterio"])]
    evo = [("nivel_final", lambda m: m["nivel_final"], lambda m: m["nivel_final"] >= nb),
           ("pasos_por_nivel", lambda m: -m["pasos_por_nivel"], lambda m: m["nivel_final"] >= nb),
           ("spikes_evolucion", lambda m: -m["spikes_evolucion"], lambda m: m["nivel_final"] >= nb)]
    if mundo == "pong8":
        return {"pong8_sesion": sesion, "pong8_vida": vida, "pong8_evolucion": evo}
    return {"pong32_evolucion": evo}


def _media(x) -> dict:
    from exp_bateria import ic_media
    return ic_media(x)


def analizar(mundo: str, d: str = "medicion") -> dict:
    crit = criterios()
    cm = crit["mundos"][mundo]
    sem = list(range(*cm["semillas_medicion"]))
    conds = [c for c in cm["condiciones"] if (SALIDA / mundo / d / c).exists()]
    R = {c: _cargar(mundo, d, c, sem) for c in conds}
    M = {c: {s: metricas(mundo, r) for s, r in v.items()} for c, v in R.items()}
    out = {"mundo": mundo, "semillas": [sem[0], sem[-1]], "condiciones": {}, "comparaciones": {}, "sonda": {}}
    for c, mm in M.items():
        if not mm:
            continue
        v = list(mm.values())
        out["condiciones"][c] = {k: (_media([x[k] for x in v]) if isinstance(v[0][k], float) else
                                     float(np.mean([bool(x[k]) for x in v])))
                                 for k in v[0] if isinstance(v[0][k], (float, bool)) and k != "nivel_binario"}
        out["condiciones"][c]["n"] = len(v)
        cuentas = [r["cuenta"] for r in R[c].values()]
        P = np.array([max(r["pasos"], 1) for r in R[c].values()], float)
        out["condiciones"][c]["r_int_por_paso"] = float(np.mean([k["r_int"] for k in cuentas] / P))
        out["condiciones"][c]["novedad_media"] = float(np.mean([k["novedad"] for k in cuentas] / P))
        if R[c] and "sonda" in next(iter(R[c].values())):
            ventanas = next(iter(R[c].values()))["sonda"].keys()
            out["sonda"][c] = {w: {k: _media([r["sonda"][w].get(k, float("nan")) for r in R[c].values()])
                                   for k in ("ocultas", "entrada", "ambas")} for w in ventanas}
    for cand in [c for c in conds if c != "default"]:
        for nombre, niveles in pruebas(mundo).items():
            out["comparaciones"][f"{nombre}:{cand}_vs_default"] = _prioridad(M[cand], M["default"], niveles)
            if "grande" in M and cand not in ("grande", "default"):
                out["comparaciones"][f"{nombre}:{cand}_vs_grande"] = _prioridad(M[cand], M["grande"], niveles)
    _guardar(SALIDA / mundo / d / "resumen.json", out)
    return out


MUNDO_DE = {"montana": "MountainCar", "breakout": "Breakout", "carro": "CartPole", "pong8": "Pong", "pong32": "Pong"}
NIVEL_ENERGIA = ("spikes", "spikes_fija", "spikes_evolucion")


def juzgar(comp: dict, w4v: dict | None) -> dict:
    """El juicio de la enmienda 4: comp = {prueba: {veredicto, decide}} contra el default, por mundo como
    en el examen (5.9), y W4 por la regla 8."""
    mundos, energia = {}, {}
    for prueba, v in comp.items():
        m = MUNDO_DE[prueba.split("_")[0]]
        mundos.setdefault(m, []).append(v["veredicto"])
        if v["veredicto"] == "pierde":
            energia.setdefault(m, []).append(v["decide"] in NIVEL_ENERGIA)
    est = {m: "empeora" if "pierde" in v else "mejora" if "gana" in v else "empata" for m, v in mundos.items()}
    aprende = {MUNDO_DE[p.split("_")[0]] for p, v in comp.items()
               if v["veredicto"] == "gana" and v["decide"] not in NIVEL_ENERGIA}
    if w4v is not None:
        sube = [k for k in ("vida", "anticipacion") if w4v[k]["ic95"][0] > 0]
        est["W4"] = "empeora" if not w4v["no_empeora_w4"] else "mejora" if sube else "empata"
        if est["W4"] == "empeora":
            energia["W4"] = [w4v["causa_perdida_de_vida"] == "costo_de_energia" and w4v["anticipacion_no_inferior"]]
        elif "anticipacion" in sube:
            aprende.add("W4")
    peor = [m for m, v in est.items() if v == "empeora"]
    mejor = [m for m, v in est.items() if v == "mejora"]
    juicio = "empeora" if peor else "general" if len(mejor) >= 2 else "inducida" if mejor else "sin efecto"
    deuda = bool(peor and aprende and all(all(energia[m]) for m in peor))
    return {"mundos": est, "juicio": juicio, "mejora_en": mejor, "empeora_en": peor,
            "aprende_mejor_en": sorted(aprende), "deuda_de_energia": deuda}


def veredicto() -> dict:
    """La decisión preinscrita (curiosidad_criterios.json, enmiendas 2 a 4)."""
    crit = criterios()
    res = {m: analizar(m) for m in crit["mundos"] if (SALIDA / m / "medicion").exists()}
    out = {"hipotesis": {}}
    w4c = json.loads((RAIZ / "results" / "mundo" / "criterios_necesidad_cur.json").read_text())["semillas_medicion"]
    for nombre, cand, ex in (("C", "cu", "curiosidad"), ("D", "pr", "prospectiva")):
        comp = {k.split(":")[0]: v for m in res.values() for k, v in m["comparaciones"].items()
                if k.endswith(f":{cand}_vs_default")}
        juegos = juzgar(comp, None)
        w4v, n4 = veredicto_w4(cand), 272
        if w4v is None:
            w4v, n4 = veredicto_w4(cand, semillas=w4c[:136]), 136
        j = juzgar(comp, w4v)
        gr = {k.split(":")[0]: v["veredicto"] for m in res.values() for k, v in m["comparaciones"].items()
              if k.endswith(f":{cand}_vs_grande")}
        fe = RAIZ / "results" / "examen" / ex / "informe.json"
        entra = j["juicio"] == "general" and n4 == 272 and w4v is not None and "pierde" not in gr.values()
        out["hipotesis"][nombre] = {
            "pruebas": {k: {"veredicto": v["veredicto"], "decide": v["decide"]} for k, v in comp.items()},
            "solo_juegos": juegos, "w4": w4v, "w4_semillas": n4 if w4v else 0, **j, "contra_grande": gr,
            "examen": json.loads(fe.read_text())["juicio"] if fe.exists() else None, "entra_al_default": entra,
            "decision": "entra al default" if entra else "candidata con deuda de energía" if j["deuda_de_energia"]
            else "candidata (regla 6)"}
    _guardar(SALIDA / "veredicto.json", out)
    print(json.dumps({k: {x: v[x] for x in v if x != "w4"} for k, v in out["hipotesis"].items()}, indent=1,
                     ensure_ascii=False))
    return out


def _rango(s: str) -> list[int]:
    a, _, b = s.partition("-")
    return list(range(int(a), int(b or a) + 1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd")
    p.add_argument("args", nargs="*")
    p.add_argument("--semillas", default="")
    p.add_argument("--dir", default="medicion")
    p.add_argument("--pasos", type=int, default=None)
    p.add_argument("--grabar", default="", help="semillas que se graban (videos): a-b")
    a = p.parse_args()
    registrar_versiones()
    if a.cmd == "calibrar":
        calibrar()
    elif a.cmd == "correr":
        mundo, conds = a.args[0], a.args[1:]
        gr = None
        if a.grabar:
            cm = criterios()["mundos"][mundo]
            P = a.pasos or cm["pasos_vida"]
            L = cm.get("pasos_video", 450)
            ventanas = [(0, L), (P // 4, P // 4 + L), (P // 2, P // 2 + L), (P - L, P)]
            gr = {s: ventanas for s in _rango(a.grabar)}
        correr(mundo, conds, _rango(a.semillas), a.dir, a.pasos, gr)
    elif a.cmd == "w4":
        w4(a.args[0].split(","), _rango(a.args[1]))
    elif a.cmd == "analizar":
        for m in a.args or list(criterios()["mundos"]):
            print(json.dumps(analizar(m, a.dir)["comparaciones"], indent=1, default=float)[:6000])
    elif a.cmd == "veredicto":
        veredicto()
    else:
        raise SystemExit(f"comando {a.cmd!r}")


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior()         # medición cerrada: su «default» es el de entonces, sin sueño (README 6.26)
    main()
