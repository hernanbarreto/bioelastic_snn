"""Regulación (README 6.23): la compuerta de la acción (A) y la temperatura por la tendencia de la
utilidad (B) contra el default vigente, en la batería de juegos. W4 va por `exp_necesidad.py`
(NECESIDAD=rg) y los bancos no tienen actor-crítico ni temperatura: la red de los bancos es la misma
por construcción (test). Criterios en `experiments/regulacion_criterios.json`, preinscritos antes de
calibrar y de medir.

Versiones (se registran en `pong.VERSIONES`, que usan Pong y los juegos de la batería):
  rga_u<umbral>_n<n0>          compuerta de la acción (CerebroTasas(compuerta_accion=...))
  rgb_<tau>                    temperatura por la tendencia (Emocion(tendencia=tau))
  rgab_u<umbral>_n<n0>_t<tau>  las dos
  rga, rgb, rgab               las mismas con los parámetros fijados en la calibración

    python experiments/exp_regulacion.py piloto COND [COND ...] --semillas 100-109
    python experiments/exp_regulacion.py elegir
    python experiments/exp_regulacion.py pong COND [COND ...] --semillas 2000-2059
    python experiments/exp_regulacion.py maestria COND [COND ...] --semillas 2100-2109
    python experiments/exp_regulacion.py juego JUEGO COND [COND ...] --semillas 2000-2029
    python experiments/exp_regulacion.py analizar

Caché por semilla (`results/regulacion/<prueba>/<cond>/s<semilla>.json`): una corrida cortada se retoma
sin repetir.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
from dataclasses import asdict, replace

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "experiments"))

import exp_bateria as EB  # noqa: E402
import exp_pong as EP  # noqa: E402
from bioelastic.mundo.pong import VERSIONES, AgentePong, ConfigPong, MundoPong  # noqa: E402

CRITERIOS = RAIZ / "experiments" / "regulacion_criterios.json"
SALIDA = RAIZ / "results" / "regulacion"


def _criterios() -> dict:
    return json.loads(CRITERIOS.read_text()) if CRITERIOS.exists() else {}


def _num(x: str) -> float:
    v = float(x)
    return int(v) if v == int(v) else v


def version(nombre: str, fijados: dict | None = None) -> dict | None:
    """Los argumentos de una versión de la regulación (los de CerebroTasas más `tendencia`, que va a la
    Emocion del agente), o None si el nombre no es de la regulación."""
    p = nombre.split("_")
    if nombre in ("rga", "rgb", "rgab"):
        f = fijados if fijados is not None else (_criterios().get("fijados") or {})
        if not f:
            raise KeyError(f"{nombre}: los parámetros todavía no están fijados (calibración)")
        kw = {}
        if "a" in nombre[2:]:
            kw["compuerta_accion"] = dict(f["compuerta_accion"])
        if "b" in nombre[2:]:
            kw["tendencia"] = float(f["tendencia"])
        return kw
    if p[0] == "rga" and len(p) == 3:
        return {"compuerta_accion": {"umbral": _num(p[1][1:]), "n0": _num(p[2][1:])}}
    if p[0] == "rgb" and len(p) == 2:
        return {"tendencia": float(p[1])}
    if p[0] == "rgab" and len(p) == 4:
        return {"compuerta_accion": {"umbral": _num(p[1][1:]), "n0": _num(p[2][1:])}, "tendencia": float(p[3][1:])}
    return None


def registrar(conds) -> None:
    """Agrega a pong.VERSIONES las versiones de la regulación pedidas."""
    for c in conds:
        if c not in VERSIONES:
            kw = version(c)
            if kw is not None:
                VERSIONES[c] = kw


def _guardar(f: pathlib.Path, res: dict) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, default=float))
    os.replace(tmp, f)


# ------------------------------------------------------------------ Pong
def piloto(conds, semillas, pasos: int) -> None:
    """Calibración: vidas de `pasos` pasos con dificultad fija en las semillas piloto."""
    registrar(conds)
    for c in conds:
        for s in semillas:
            f = SALIDA / "piloto_pong" / c / f"s{s}.json"
            if f.exists():
                continue
            t0 = time.process_time()
            r = EP.una_vida(c, s, pasos, 10_000, False, desde=0, fija=pasos)
            r["cpu_s"] = time.process_time() - t0
            r["auc"] = float(np.nanmean(r["tasas"]))
            _guardar(f, r)
            print(f"piloto {c} s{s} auc {r['auc']:.4f} final {r['vida']['resto']['tasa_golpe']:.4f} "
                  f"cpu {r['cpu_s']:.0f}s", flush=True)


def pong(conds, semillas, crit: dict, grabar: set[int]) -> None:
    """La batería de Pong de 6.19 con semillas nuevas: sesión (0 a 10 000), vida con dificultad fija (0 a
    50 000) y, en las semillas del mundo que evoluciona, el mundo que evoluciona (50 000 a 150 000)."""
    registrar(conds)
    P = crit["pong"]
    evo = set(range(*P["semillas_evolucion"]))
    for c in conds:
        for s in semillas:
            f = SALIDA / "pong" / c / f"s{s}.json"
            if f.exists():
                continue
            pasos = P["pasos_vida_evolucion"] if s in evo else P["pasos_vida"]
            t0 = time.process_time()
            r = EP.una_vida(c, s, pasos, P["pasos_sesion"], s in grabar, desde=P["evolucion_desde"],
                            fija=P["pasos_vida"])
            r["cpu_s"] = time.process_time() - t0
            if "grabacion" in r:
                reg = SALIDA / "videos" / "registros"
                reg.mkdir(parents=True, exist_ok=True)
                g = {"version": c, "semilla": s, "tipo_semilla": "medición", "pasos": pasos, "codigo": r["codigo"],
                     "cfg": r.pop("cfg"), "grabacion": r.pop("grabacion"), "escalones": r.pop("escalones")}
                (reg / f"pong_{c}_s{s}.json").write_text(json.dumps(g))
            _guardar(f, r)
            print(f"pong {c} s{s} cpu {r['cpu_s']:.0f}s sesion {r['sesion']['resto']['largo_medio']:.2f} "
                  f"final {r['vida']['resto']['tasa_golpe']:.3f} nivel {r['evolucion'].get('nivel_final', '-')}",
                  flush=True)


def una_maestria(cond: str, semilla: int, racha_ideal: int, tope: int, ventana: int = 10_000,
                 grabar: int = 0, sitios: int = 8, sitios_paleta: int = 0) -> dict:
    """Maestría corta: juego fijo (nivel 0) hasta una racha de `racha_ideal` llegadas seguidas sin errar
    o hasta `tope` pasos. Serie por ventana: golpes, errores, temperatura media, energía, spikes, racha
    máxima y, con la compuerta de la acción, su ganancia media. `sitios` y `sitios_paleta`: la entrada
    (8 y 0, la de DishBrain; 32 y 32, la variante diagnóstica de 6.19.1)."""
    cfg = replace(ConfigPong(), sitios=sitios, sitios_paleta=sitios_paleta)
    ag = AgentePong(cfg, semilla, cond)
    m = MundoPong(cfg, semilla)
    o = m.observar()
    racha = racha_max = 0
    t_ideal = None
    serie = []
    w = dict(g=0, e=0, temp=0.0, spk=0.0, G=0.0, n=0)
    buf: list = []
    clip = None
    t0 = time.process_time()
    t = 0
    for t in range(tope):
        a = ag.paso(o)
        w["temp"] += ag.emo.temperatura()
        w["spk"] += ag.spikes
        if ag.red.ca is not None:
            w["G"] += ag.red.ca["G"]
        w["n"] += 1
        o = m.paso(a, ag.spikes, ag.sinapsis)
        if o.golpe:
            racha += 1
            w["g"] += 1
        if o.error:
            racha = 0
            w["e"] += 1
        racha_max = max(racha_max, racha)
        if grabar:
            buf.append([t + 1, int(o.bola), round(o.bx, 2), round(o.by, 2), round(o.py, 2), int(o.golpe),
                        int(o.error), round(o.E, 3), m.nivel, round(m.pal, 2), racha])
            if len(buf) > grabar:
                buf.pop(0)
        if (t + 1) % ventana == 0:
            n = w["n"]
            serie.append([t + 1, w["g"], w["e"], round(w["temp"] / n, 4), round(float(m.E), 4), round(w["spk"] / n, 1),
                          racha_max, round(w["G"] / n, 4) if ag.red.ca is not None else None])
            w = dict(g=0, e=0, temp=0.0, spk=0.0, G=0.0, n=0)
        if racha >= racha_ideal:
            t_ideal = t + 1
            clip = buf[:] if grabar else None
            break
    res = {"cond": cond, "semilla": semilla, "pasos": t + 1, "cpu_s": time.process_time() - t0,
           "codigo": EP.codigo(), "t_racha_ideal": t_ideal, "racha_max": racha_max, "tope": tope,
           "racha_ideal": racha_ideal, "serie": serie,
           "spikes_por_paso": float(np.mean([v[5] for v in serie])) if serie else float(ag.spikes)}
    if grabar:
        res["video"] = {"racha": clip, "final": buf[-grabar:], "cfg": asdict(cfg)}
    return res


def maestria(conds, semillas, crit: dict, grabar: set[int]) -> None:
    registrar(conds)
    M = crit["maestria"]
    for c in conds:
        for s in semillas:
            f = SALIDA / "maestria" / c / f"s{s}.json"
            if f.exists():
                continue
            r = una_maestria(c, s, M["racha_ideal"], M["tope"], grabar=M["cuadros_video"] if s in grabar else 0)
            v = r.pop("video", None)
            if v is not None:
                reg = SALIDA / "videos" / "registros"
                reg.mkdir(parents=True, exist_ok=True)
                (reg / f"maestria_{c}_s{s}.json").write_text(json.dumps(
                    {"version": c, "semilla": s, "tipo_semilla": "medición", "codigo": r["codigo"], "video": v}))
            _guardar(f, r)
            print(f"maestria {c} s{s} cpu {r['cpu_s']:.0f}s racha_max {r['racha_max']} ideal {r['t_racha_ideal']}",
                  flush=True)


CASOS = {"511": ("32_32", "rga"), "514": ("32_32", "rga"), "503": ("8", "rgb"), "508": ("8", "rgb"),
         "510": ("32_32", "rgb"), "513": ("32_32", "rgb")}


def casos(semillas, pasos: int = 600_000, verificar: int = 50_000) -> None:
    """Casos de diagnóstico reproducibles (regulacion_criterios.json, diagnostico_reproducible): las vidas
    de la maestría de Pong (6.19.1) donde se vieron las fallas, con la pieza que corresponde. Antes, el
    default se repite `verificar` pasos y se compara con la serie registrada (golpes y errores por
    ventana de 10 000 pasos)."""
    for s in semillas:
        var, pieza = CASOS[str(s)]
        registrar([pieza])
        sit, sp = (32, 32) if var == "32_32" else (8, 0)
        reg = json.loads((RAIZ / "results" / "pong" / "maestria" / var / f"s{s}.json").read_text())
        f = SALIDA / "casos" / f"verificacion_s{s}.json"
        if not f.exists():
            r = una_maestria("default", s, 10 ** 9, verificar, sitios=sit, sitios_paleta=sp)
            a = [x[1:3] for x in r["serie"]]
            b = [x[1:3] for x in reg["serie"][:len(a)]]
            _guardar(f, {"semilla": s, "variante": var, "pasos": verificar, "repetida": a, "registrada": b,
                         "igual": a == b, "cpu_s": r["cpu_s"]})
            print(f"caso s{s} verificación {'igual' if a == b else 'DISTINTA'} {a[:3]} {b[:3]}", flush=True)
        f = SALIDA / "casos" / pieza / f"s{s}.json"
        if not f.exists():
            r = una_maestria(pieza, s, 10 ** 9, pasos, sitios=sit, sitios_paleta=sp)
            r["variante"] = var
            r["default_registrado"] = [[x[0], x[1], x[2], round(x[3], 4), round(x[7], 3), x[9]]
                                       for x in reg["serie"] if x[0] <= pasos]
            _guardar(f, r)
            e_c = sum(x[2] for x in r["serie"])
            e_d = sum(x[2] for x in r["default_registrado"])
            print(f"caso s{s} {pieza} errores {e_c} contra {e_d} del default; racha_max {r['racha_max']} contra "
                  f"{max(x[5] for x in r['default_registrado'])}; cpu {r['cpu_s']:.0f}s", flush=True)


def juego(nombre: str, conds, semillas, crit: dict, grabar: set[int]) -> None:
    registrar(conds)
    J = crit["juegos"][nombre]
    EB.correr(nombre, conds, semillas, SALIDA / "juegos" / nombre, J["pasos_vida"], grabar, J.get("pasos_video", 300))


# ------------------------------------------------------------------ calibración
def _cargar(d: pathlib.Path, cond: str, semillas) -> dict:
    R = {}
    for s in semillas:
        f = d / cond / f"s{s}.json"
        if f.exists():
            R[s] = json.loads(f.read_text())
    return R


def elegir() -> dict:
    """La regla preinscrita de la calibración (regulacion_criterios.json, calibracion)."""
    crit = _criterios()
    K = crit["calibracion"]
    sem = list(range(*K["semillas"]))
    d = SALIDA / "piloto_pong"
    out = {"semillas": sem, "pieza": {}}
    for pieza in ("a", "b"):
        G = K[pieza]
        conds = [c.name for c in d.iterdir() if c.is_dir() and c.name.startswith(f"rg{pieza}_")]
        tabla = []
        for c in conds:
            R = _cargar(d, c, sem)
            if len(R) < len(sem):
                continue
            n = K["pasos"] // EP.VENTANA_SERIE
            tabla.append({"cond": c, "auc": float(np.mean([np.nanmean(r["tasas"][:n]) for r in R.values()])),
                          "final": float(np.mean([r["vida"]["resto"]["tasa_golpe"] for r in R.values()])),
                          "spikes": float(np.mean([r["spikes_fija"] for r in R.values()]))})
        if not tabla:
            continue
        mejor = max(t["auc"] for t in tabla)
        empatados = [t for t in tabla if t["auc"] >= mejor - G["empate"]]
        elegido = min(empatados, key=lambda t: t["spikes"])
        orden = sorted(tabla, key=lambda t: -t["auc"])
        out["pieza"][pieza] = {"tabla": orden, "elegido": elegido["cond"], "kw": version(elegido["cond"])}
    R = _cargar(d, "default", sem)
    if len(R) == len(sem):
        n = K["pasos"] // EP.VENTANA_SERIE
        out["default"] = {"auc": float(np.mean([np.nanmean(r["tasas"][:n]) for r in R.values()])),
                          "final": float(np.mean([r["vida"]["resto"]["tasa_golpe"] for r in R.values()]))}
    _guardar(SALIDA / "calibracion.json", out)
    print(json.dumps({k: (v if k != "pieza" else {p: {"elegido": x["elegido"], "primeros": x["tabla"][:4]}
                                                   for p, x in v.items()}) for k, v in out.items()}, indent=1))
    return out


# ------------------------------------------------------------------ análisis
def _par(ra: dict, rb: dict, f, b) -> dict | None:
    ss = sorted(set(ra) & set(rb))
    ss = [s for s in ss if f(ra[s]) is not None and f(rb[s]) is not None]
    if len(ss) < 2:
        return None
    c = EP.comparar([f(ra[s]) for s in ss], [f(rb[s]) for s in ss], [b(ra[s]) for s in ss], [b(rb[s]) for s in ss])
    c["veredicto"] = EP.veredicto(c)
    return c


def _prioridad(ra: dict, rb: dict, niveles) -> dict:
    out = []
    for nombre, f, b in niveles:
        c = _par(ra, rb, f, b)
        if c is None:
            return {"niveles": out, "decide": None, "veredicto": None}
        out.append({"metrica": nombre, **c})
        if c["veredicto"] != "empata":
            return {"niveles": out, "decide": nombre, "veredicto": c["veredicto"]}
    return {"niveles": out, "decide": None, "veredicto": "empata"}


def pruebas_pong(crit: dict) -> dict:
    P = crit["pong"]
    u, q95, nb = P["criterio_tasa"], P["azar_tasa_resto_p95"], P["nivel_binario"]
    sem = list(range(*P["semillas_medicion"]))
    sesion = [("largo_resto", lambda r: r["sesion"]["resto"]["largo_medio"],
               lambda r: r["sesion"]["resto"]["tasa_golpe"] > q95)]
    vida = [("tasa_final", lambda r: r["vida"]["resto"]["tasa_golpe"], lambda r: EP.llega(r, u)),
            ("pasos_criterio", lambda r: -EP.pasos_hasta_criterio(r, u), lambda r: EP.llega(r, u)),
            ("spikes", lambda r: -r["spikes_fija"], lambda r: EP.llega(r, u))]
    ev = lambda f: (lambda r: f(r["evolucion"]) if r.get("evolucion") else None)  # noqa: E731
    evol = [("nivel_final", ev(lambda e: e["nivel_final"]), lambda r: bool(r.get("evolucion")) and
             r["evolucion"]["nivel_final"] >= nb),
            ("pasos_nivel", ev(lambda e: -e["pasos_por_nivel_medio"]), lambda r: bool(r.get("evolucion")) and
             r["evolucion"]["nivel_final"] >= nb),
            ("spikes_evo", ev(lambda e: -e["spikes_por_paso"]), lambda r: bool(r.get("evolucion")) and
             r["evolucion"]["nivel_final"] >= nb)]
    return {"sem": sem, "sesion": sesion, "vida": vida, "evolucion": evol}


def pruebas_maestria(crit: dict) -> list:
    M = crit["maestria"]
    R, T = M["racha_ideal"], M["tope"]
    llega = lambda r: r["t_racha_ideal"] is not None  # noqa: E731
    return [("racha_max", lambda r: min(r["racha_max"], R), llega),
            ("pasos_hasta_racha", lambda r: -(r["t_racha_ideal"] or T), llega),
            ("spikes", lambda r: -r["spikes_por_paso"], llega)]


def pruebas_juego(nombre: str) -> list:
    bc = EB._criterios()
    m = lambda r: EB.metricas_vida(nombre, r, bc)  # noqa: E731
    return [("final", lambda r: m(r)["final"], lambda r: m(r)["llega"]),
            ("pasos_hasta", lambda r: -m(r)["pasos_hasta"], lambda r: m(r)["llega"]),
            ("spikes", lambda r: -r["spikes_por_paso"], lambda r: m(r)["llega"])]


def _resumen(R: dict, niveles) -> dict:
    out = {"n": len(R)}
    for nombre, f, b in niveles:
        xs = [f(r) for r in R.values()]
        out[nombre] = EP.ic_media([x for x in xs if x is not None])
        out[nombre + "_binario"] = float(np.mean([b(r) for r in R.values()])) if R else None
    return out


def analizar() -> dict:
    crit = _criterios()
    base = crit["control"]
    cands = crit["candidatos"]
    PP = pruebas_pong(crit)
    pruebas = {"pong_sesion": ("pong", PP["sem"], PP["sesion"]),
               "pong_vida": ("pong", PP["sem"], PP["vida"]),
               "pong_evolucion": ("pong", list(range(*crit["pong"]["semillas_evolucion"])), PP["evolucion"]),
               "maestria": ("maestria", list(range(*crit["maestria"]["semillas"])), pruebas_maestria(crit))}
    for j, J in crit["juegos"].items():
        if not isinstance(J, dict):        # "prueba": el texto del criterio
            continue
        pruebas[j] = (f"juegos/{j}", list(range(*J["semillas"])), pruebas_juego(j))
    out = {"control": base, "candidatos": cands, "pruebas": {}, "resumen": {}}
    for nombre, (sub, sem, niveles) in pruebas.items():
        d = SALIDA / sub
        R = {c: _cargar(d, c, sem) for c in [base] + cands + [x for x in crit.get("comparaciones_directas_conds", [])]}
        R = {c: v for c, v in R.items() if v}
        out["resumen"][nombre] = {c: _resumen(v, niveles) for c, v in R.items()}
        comp = {}
        completo = {c: len(v) == len(sem) for c, v in R.items()}
        for c in cands:
            if c in R and base in R:
                comp[f"{c}_vs_{base}"] = {**_prioridad(R[c], R[base], niveles),
                                          "completo": bool(completo[c] and completo[base])}
        for a, b in crit.get("comparaciones_directas", []):
            if a in R and b in R:
                comp[f"{a}_vs_{b}"] = {**_prioridad(R[a], R[b], niveles), "completo": bool(completo[a] and completo[b])}
        out["pruebas"][nombre] = comp
    # decisión preinscrita (sin W4, que va por exp_necesidad veredicto_rg)
    juegos_ = list(pruebas)
    dec = {}
    for c in cands:
        v = {p: (out["pruebas"][p].get(f"{c}_vs_{base}") or {}) for p in juegos_}
        listo = all(x.get("completo") for x in v.values())
        gana = [p for p, x in v.items() if x.get("veredicto") == "gana"]
        pierde = [p for p, x in v.items() if x.get("veredicto") == "pierde"]
        dec[c] = {"completo": listo, "gana_en": gana, "pierde_en": pierde,
                  "gana_en_una_prueba_valida": bool(gana) and not pierde}
    out["decision_juegos"] = dec
    # decisión preinscrita (decision.entra_al_default): la lógica del examen por mundo, con W4
    D = crit["decision"]
    w4 = {}
    for c in cands:
        f = RAIZ / "results" / "mundo" / "necesidad_rg" / f"nrg_veredicto_{c}.json"
        if f.exists():
            w4[c] = json.loads(f.read_text())
    final = {}
    for c in cands:
        mundos = {}
        for m, ps in D["mundos"].items():
            if m == "w4":
                if c not in w4:
                    mundos[m] = None
                    continue
                C = w4[c]["comparaciones"]
                r8 = w4[c]["regla_8_w4"]
                vida, ant = C[f"vida_{c}-vm"]["ic95"], C[f"anticipacion_{c}-vm"]["ic95"]
                empeora = not r8["cumple"]
                mejora = (vida[0] > 0 or ant[0] > 0) and not empeora
                mundos[m] = "empeora" if empeora else "mejora" if mejora else "empata"
                continue
            vs = [(out["pruebas"][p].get(f"{c}_vs_{base}") or {}) for p in ps]
            if not all(v.get("completo") for v in vs):
                mundos[m] = None
                continue
            ver = [v.get("veredicto") for v in vs]
            mundos[m] = "empeora" if "pierde" in ver else "mejora" if "gana" in ver else "empata"
        listo = all(v is not None for v in mundos.values())
        n_mej = sum(v == "mejora" for v in mundos.values())
        n_emp = sum(v == "empeora" for v in mundos.values())
        juicio = ("empeora" if n_emp else "general" if n_mej >= 2 else "inducida" if n_mej == 1 else "sin efecto")
        final[c] = {"mundos": mundos, "completo": listo, "juicio": juicio if listo else None,
                    "entra_al_default": bool(listo and juicio == "general")}
    out["decision"] = final
    _guardar(SALIDA / "resumen.json", out)
    return out


def _rango(s: str) -> list[int]:
    out = []
    for parte in s.split(","):
        a, _, b = parte.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nombre in ("piloto", "pong", "maestria"):
        p = sub.add_parser(nombre)
        p.add_argument("conds", nargs="+")
        p.add_argument("--semillas", required=True)
        p.add_argument("--grabar", default="")
        p.add_argument("--pasos", type=int, default=0)
    p = sub.add_parser("juego")
    p.add_argument("juego")
    p.add_argument("conds", nargs="+")
    p.add_argument("--semillas", required=True)
    p.add_argument("--grabar", default="")
    p = sub.add_parser("casos")
    p.add_argument("--semillas", default="511,514,503,508,510,513")
    p.add_argument("--pasos", type=int, default=600_000)
    sub.add_parser("elegir")
    sub.add_parser("analizar")
    a = ap.parse_args()
    crit = _criterios()
    grabar = set(_rango(a.grabar)) if getattr(a, "grabar", "") else set()
    if a.cmd == "piloto":
        piloto(a.conds, _rango(a.semillas), a.pasos or crit["calibracion"]["pasos"])
    elif a.cmd == "pong":
        pong(a.conds, _rango(a.semillas), crit, grabar)
    elif a.cmd == "maestria":
        maestria(a.conds, _rango(a.semillas), crit, grabar)
    elif a.cmd == "juego":
        juego(a.juego, a.conds, _rango(a.semillas), crit, grabar)
    elif a.cmd == "casos":
        casos(_rango(a.semillas), a.pasos)
    elif a.cmd == "elegir":
        elegir()
    elif a.cmd == "analizar":
        out = analizar()
        print(json.dumps(out["decision"], indent=1))
        for p, comp in out["pruebas"].items():
            for k, v in comp.items():
                print(p, k, v.get("veredicto"), v.get("decide"), "completo" if v.get("completo") else "parcial")


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior()         # medición cerrada: su «default» es el de entonces, sin sueño (README 6.26)
    main()
