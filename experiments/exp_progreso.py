"""El valor de lo desconocido contra el default y sus controles (README, Curiosidad por progreso). Reusa las vidas,
las métricas y la regla de exp_curiosidad.py (6.28), con sus propios criterios (`progreso_criterios.json`) y su
propia caché (`results/progreso/<mundo>/<dir>/<cond>/s<semilla>.json`; W4 en `results/progreso/w4/`).

Condiciones:
  default    el default vigente, corrido en esta máquina
  des        CerebroTasas(desconocido=w), con el w fijado; des_<w> en la calibración
  des_azar   el mismo delta_u, pero el de otro paso al azar de los últimos 1 000: igual tamaño, sin dirección
  grande     el default con 38 + 38 ocultas en lugar de 32 + 32 (el control de capacidad de 6.28)
  cu         C de 6.28, la novedad como premio, w 9
  cu_tarde   C sin el premio de los primeros 4 000 pasos

    python experiments/exp_progreso.py correr MUNDO COND[,COND] A-B DIR [PASOS]
    python experiments/exp_progreso.py w4 COND[,COND] A-B
    python experiments/exp_progreso.py calibrar          # la regla de calibración y la compuerta, entera
    python experiments/exp_progreso.py medir             # la cola de medición preinscrita
    python experiments/exp_progreso.py veredicto
    PIEZA=exp python experiments/exp_progreso.py calibrar_explorar | medir | veredicto     # explorar en la elección
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
from collections import deque

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RAIZ), str(RAIZ / "experiments")]
os.environ["NECESIDAD"] = "cur"                    # el diseño de W4 de 6.28, sin cambios
os.environ["NECESIDAD_SALIDA"] = str(RAIZ / "results" / "progreso" / "w4")

import exp_curiosidad as C  # noqa: E402
from bioelastic.mundo import acrobot as AC  # noqa: E402
from bioelastic.mundo import atrapar as AT  # noqa: E402
from bioelastic.mundo.cerebro import CerebroTasas  # noqa: E402
from bioelastic.mundo.pong import VERSIONES  # noqa: E402
from exp_bateria import ic_media  # noqa: E402

# PIEZA=des (por defecto): el valor de lo desconocido, con progreso_criterios.json. PIEZA=exp: explorar en la elección,
# con explorar_criterios.json
PIEZA = os.environ.get("PIEZA", "des")
C.CRITERIOS = RAIZ / "experiments" / {"des": "progreso_criterios.json", "exp": "explorar_criterios.json",
                                      "sil": "silencio_criterios.json"}[PIEZA]
C.SALIDA = SALIDA = RAIZ / "results" / "progreso"
_aprender = CerebroTasas.aprender

# los dos mundos que no se usaron para diseñar nada (README, El silencio de la vida)
C.JUEGOS["acrobot"] = (AC, AC.ConfigAcrobot, AC.MundoAcrobot)
C.JUEGOS["atrapar"] = (AT, AT.ConfigAtrapar, AT.MundoAtrapar)
C.MUNDO_DE.update(acrobot="Acrobot", atrapar="Atrapar")
_metricas = C.metricas


def metricas(mundo: str, r: dict) -> dict:
    if mundo not in ("acrobot", "atrapar"):
        return _metricas(mundo, r)
    from bioelastic.mundo.juegos import media_movil_episodios, paso_hasta
    from exp_bateria import episodios_de
    E, u = episodios_de(r), C.criterios()["mundos"][mundo]["umbral_retorno"]
    mm, T = media_movil_episodios(E, 100, 2), r["pasos"]
    t_u = paso_hasta(E, u, 100, 2, True)
    m = {"final": float(mm[-1]), "llega": t_u is not None, "pasos_hasta": float(T if t_u is None else t_u),
         "episodios": len(E), "spikes": r["spikes_por_paso"]}
    if mundo == "acrobot":
        k = next((i for i, e in enumerate(E) if e[4]), None)
        m.update(exitos=int(sum(e[4] for e in E)), alguna_cima=k is not None,
                 primer_exito=float(T if k is None else E[k][1]), primer_exito_episodio=float(len(E) + 1 if k is None else k + 1))
    return m


C.metricas = metricas


def tras_la_primera(r: dict) -> dict:
    """Llegar y quedarse, por separado: el episodio de la primera cima, la fracción de llegadas en los 100 episodios
    siguientes y en los últimos 100, y el hueco más largo sin llegar después de la primera."""
    from exp_bateria import episodios_de
    X = np.array([bool(e[4]) for e in episodios_de(r)])
    if not X.any():
        return {"primera": None}
    k = int(np.argmax(X))
    i = np.flatnonzero(np.append(X[k:], True))
    return {"primera": k + 1, "siguientes_100": float(X[k + 1:k + 101].mean()) if k + 1 < len(X) else None,
            "ultimos_100": float(X[-100:].mean()), "hueco_maximo": int(np.diff(i).max()) if len(i) > 1 else 0}


def preparar(cond: str) -> None:
    """Registra la condición como versión del cerebro e instala, solo en este proceso, lo que cambia."""
    fij = C.criterios().get("fijados") or {}
    VERSIONES["grande"] = dict(ocultas=C.OCULTAS_GRANDE)
    VERSIONES["cu"] = VERSIONES["cu_tarde"] = dict(curiosidad=9.0)
    if cond in ("des", "des_azar"):
        VERSIONES[cond] = dict(desconocido=float(fij["desconocido"]))
    elif cond.startswith("des_"):              # des_<w>, y des_<w>_azar en el diagnóstico
        VERSIONES[cond] = dict(desconocido=float(cond.removesuffix("_azar")[4:]))
    elif cond in ("exp", "exp_azar"):
        VERSIONES[cond] = dict(explorar=float(fij["explorar"]))
    elif cond.startswith("sus"):               # sus, sus_azar: en silencio y si lo que sabe no la sustenta, w 1 000
        VERSIONES[cond] = dict(explorar=1000.0, silencio=True, sustento=True)
    elif cond in ("sil", "sil_azar"):
        VERSIONES[cond] = dict(explorar=float(fij["explorar"]), silencio=True)
    elif cond.startswith("sil_"):              # sil_<w>: explorar en la elección, solo en silencio
        w, *resto = cond.removesuffix("_azar").split("_")[1:]
        VERSIONES[cond] = dict(explorar=float(w), silencio=True,
                               **({"repaso": {"kappa": 2.0, "largo": 8}} if resto == ["rd"] else {}))
    elif cond.startswith("exp_"):              # exp_<w> o exp_<w>_<tau>: explorar en la elección
        w, *tau = cond.removesuffix("_azar").removesuffix("_corta10").split("_")[1:]
        VERSIONES[cond] = dict(explorar=float(w), **({"tau_explorar": float(tau[0])} if tau else {}))
    azar, cola = np.random.default_rng(77), deque(maxlen=1000)

    def aprender(self, delta, ganancia):
        if cond == "cu_tarde" and self.cuenta["pasos"] < 4000:
            self.novedad = 0.0
        elif cond.endswith("_corta10") and self.cuenta["pasos"] >= 10000:
            self.W_x[:] = 0.0                   # diagnóstico: el sesgo se apaga del todo en el paso 10 000
        elif cond.endswith("_azar"):            # reparte delta_u, que es lo que enseña a explorar
            cola.append(self.delta_u)
            self.delta_u = cola[int(azar.integers(len(cola)))]
        _aprender(self, delta, ganancia)

    cambia = cond == "cu_tarde" or cond.endswith(("_azar", "_corta10"))
    CerebroTasas.aprender = aprender if cambia else _aprender
    C.PARCHES[:] = [cond] if cambia else []          # ese cambio vive en Python: esa condición no va al núcleo,
    C.EXPLORAR_AZAR[:] = [77] if cond.endswith("_azar") and "explorar" in VERSIONES[cond] else []       # salvo el reparto al azar


def correr(mundo: str, conds, semillas, d: str, pasos: int | None = None) -> None:
    for s in semillas:                          # por semilla: un corte deja pares completos
        for c in conds:
            preparar(c)
            C.correr(mundo, [c], [s], d, pasos)


def w4(conds, semillas, sueno: dict | None = None) -> None:
    """Vidas de W4. Con sueno, todas las condiciones duermen, como el default desde 0.3.0: ahí el default es «base»."""
    N = C._necesidad()
    VERSIONES["base"] = {}
    for s in semillas:
        for c in conds:
            preparar(c)
            if c != "vm" and c != "cu":
                ex = dict(N.CONDICIONES["vm"][2], **({"sueno": dict(sueno)} if sueno else {}), **VERSIONES[c])
                N.CONDICIONES[c] = (*N.CONDICIONES["vm"][:2], ex)
            N.correr([c], [s])


def _m(mundo, d, cond, sem):
    return [C.metricas(mundo, json.loads((SALIDA / mundo / d / cond / f"s{s}.json").read_text())) for s in sem]


def danos(cond: str) -> dict:
    """La compuerta: cada medida, más alto es mejor. Daña si el IC de la diferencia es todo negativo o si la media
    baja más de medio desvío entre semillas del default (progreso_criterios.json, calibracion.compuerta)."""
    cal = C.criterios()["calibracion"]
    sem = list(range(*cal["semillas_compuerta"]))
    out = {}
    correr("pong8", ["default", cond], sem, "calibracion", 50000)
    correr("carro", ["default", cond], sem, "calibracion")
    w4(["vm", cond], sem)
    for mundo, k, signo in (("pong8", "sesion_largo", 1), ("pong8", "tasa_final", 1), ("carro", "final", 1),
                            ("carro", "pasos_hasta", -1)):
        a, b = (np.array([signo * float(m[k]) for m in _m(mundo, "calibracion", c, sem)]) for c in (cond, "default"))
        out[f"{mundo}:{k}"] = {**ic_media(a - b), "sd": float(b.std(ddof=1))}
    N = C._necesidad()
    for k in ("vida", "pred_real_acierto"):
        a, b = (np.array([float(N._hecho(f"{N.PREFIJO}_{c}_s{s}")[k]) for s in sem]) for c in (cond, "vm"))
        out[f"w4:{k}"] = {**ic_media(a - b), "sd": float(b.std(ddof=1))}
    for v in out.values():
        v["dana"] = bool(v["ic95"][1] < 0 or v["media"] < -0.5 * v["sd"])
    return out


def calibrar() -> dict:
    cal = C.criterios()["calibracion"]
    sem = list(range(*cal["semillas_montana"]))
    out = {"montana": {}, "compuerta": {}, "elegido": None}
    correr("montana", ["default"] + [f"des_{w:g}" for w in cal["grilla"]], sem, "calibracion")
    for c in ["default"] + [f"des_{w:g}" for w in cal["grilla"]]:
        M = _m("montana", "calibracion", c, sem)
        out["montana"][c] = {"cumplen": sum(bool(m["llega"]) for m in M), "llegan": sum(bool(m["alguna_cima"]) for m in M),
                             "final": float(np.mean([m["final"] for m in M])), "spikes": float(np.mean([m["spikes"] for m in M]))}
        print(c, out["montana"][c], flush=True)
    pasan = [w for w in cal["grilla"] if out["montana"][f"des_{w:g}"]["cumplen"] >= cal["minimo_montana"]]
    for w in sorted(pasan):
        d = danos(f"des_{w:g}")
        out["compuerta"][f"des_{w:g}"] = d
        for k, v in d.items():
            print(f"des_{w:g}", k, round(v["media"], 4), [round(x, 4) for x in v["ic95"]], "DAÑA" if v["dana"] else "", flush=True)
        if not any(v["dana"] for v in d.values()):
            out["elegido"] = w
            break
    C._guardar(SALIDA / "calibracion.json", out)
    print("elegido", out["elegido"], flush=True)
    return out


def compuerta_explorar(cond: str) -> dict:
    """La compuerta de explorar en la elección (explorar_criterios.json): Pong con 150 vidas y el conteo de vidas
    trabadas; si pasa, CartPole y W4 con 40."""
    from exp_bateria import comparar
    cal = C.criterios()["calibracion"]
    out = {}

    def juzgar(nombre, a, b, margen=None, ba=None, bb=None, k=1.0):
        a, b = np.asarray(a, float), np.asarray(b, float)
        x = {**ic_media(a - k * b), "media_cand": float(a.mean()), "media_default": float(b.mean())}
        if margen is not None:
            x["falla"] = bool(x["ic95"][0] <= -margen or (k == 1.0 and x["ic95"][1] < 0))
        else:
            x["falla"] = bool(x["ic95"][1] < 0)
        if ba is not None:
            q = comparar(a, b, ba, bb)           # binario: lo malo (trabada, no llega al horizonte)
            x["mcnemar"] = [q["mcnemar_solo_a"], q["mcnemar_solo_b"], q["p_a_mejor"]]
            x["falla"] = bool(x["falla"] or q["p_a_mejor"] < 0.05)
        out[nombre] = x
        print(cond, nombre, {k_: (np.round(v, 4).tolist() if isinstance(v, list) else v) for k_, v in x.items()}, flush=True)

    g = lambda M, k: [float(m[k]) for m in M]  # noqa: E731
    if PIEZA == "sil" or cond != f"exp_{cal['grilla'][0]:g}":      # corte por futilidad con 40 vidas
        sem = list(range(*cal["semillas_corte"]))
        correr("pong8", ["default", cond], sem, "calibracion", 50000)
        A, B = (_m("pong8", "calibracion", c, sem) for c in (cond, "default"))
        juzgar("pong:sesion (corte)", g(A, "sesion_largo"), g(B, "sesion_largo"))
        juzgar("pong:pasos_ganados (corte)", [-x for x in g(A, "pasos_criterio")], [-x for x in g(B, "pasos_criterio")])
        if all(v["falla"] for v in out.values()):
            return out
        out.clear()
    sem = list(range(*cal["semillas_pong"]))
    correr("pong8", ["default", cond], sem, "calibracion", 50000)
    A, B = (_m("pong8", "calibracion", c, sem) for c in (cond, "default"))
    t = cal["trabada"]
    juzgar("pong:tasa_final", g(A, "tasa_final"), g(B, "tasa_final"), cal["margen_tasa"],
           [m["tasa_final"] < t for m in A], [m["tasa_final"] < t for m in B])
    juzgar("pong:sesion", g(A, "sesion_largo"), g(B, "sesion_largo"), cal["margen_sesion"])
    juzgar("pong:pasos_ganados", [-x for x in g(A, "pasos_criterio")], [-x for x in g(B, "pasos_criterio")])
    if any(v["falla"] for v in out.values()):
        return out
    sem = list(range(*cal["semillas_resto"]))
    correr("carro", ["default", cond], sem, "calibracion")
    A, B = (_m("carro", "calibracion", c, sem) for c in (cond, "default"))
    juzgar("carro:final", g(A, "final"), g(B, "final"), 0.5 * float(np.std(g(B, "final"), ddof=1)))
    juzgar("carro:pasos_ganados", [-x for x in g(A, "pasos_hasta")], [-x for x in g(B, "pasos_hasta")])
    w4(["vm", cond], sem)
    N = C._necesidad()
    A, B = ([N._hecho(f"{N.PREFIJO}_{c}_s{s}") for s in sem] for c in (cond, "vm"))
    juzgar("w4:vida-0.9", g(A, "vida"), g(B, "vida"), 0.0, [r["murio"] for r in A], [r["murio"] for r in B], k=0.9)
    juzgar("w4:anticipacion", g(A, "pred_real_acierto"), g(B, "pred_real_acierto"), 0.03)
    if "atrapar" in C.criterios()["mundos"]:
        correr("atrapar", ["default", cond], sem, "calibracion")
        A, B = (_m("atrapar", "calibracion", c, sem) for c in (cond, "default"))
        juzgar("atrapar:final", g(A, "final"), g(B, "final"), max(0.5 * float(np.std(g(B, "final"), ddof=1)), 0.05))
        juzgar("atrapar:pasos_ganados", [-x for x in g(A, "pasos_hasta")], [-x for x in g(B, "pasos_hasta")])
    return out


def calibrar_explorar() -> dict:
    cal = C.criterios()["calibracion"]
    sem = list(range(*cal["semillas_montana"]))
    out = {"montana": {}, "compuerta": {}, "elegido": None}
    conds = ["default"] + [f"{PIEZA}_{w:g}" for w in cal["grilla"]]
    correr("montana", conds, sem, "calibracion")
    for c in conds:
        M = _m("montana", "calibracion", c, sem)
        out["montana"][c] = {"cumplen": sum(bool(m["llega"]) for m in M), "llegan": sum(bool(m["alguna_cima"]) for m in M),
                             "final": float(np.mean([m["final"] for m in M])), "spikes": float(np.mean([m["spikes"] for m in M]))}
        R = [tras_la_primera(json.loads((SALIDA / "montana" / "calibracion" / c / f"s{s}.json").read_text())) for s in sem]
        out["montana"][c]["tras_la_primera"] = R
        print(c, {k: v for k, v in out["montana"][c].items() if k != "tras_la_primera"}, flush=True)
        print("   ", [(x["primera"], x.get("siguientes_100"), x.get("ultimos_100"), x.get("hueco_maximo")) for x in R], flush=True)
    for w in cal["grilla"]:
        c = f"{PIEZA}_{w:g}"
        if out["montana"][c]["cumplen"] >= cal["minimo_montana"]:
            out["compuerta"][c] = compuerta_explorar(c)
            C._guardar(SALIDA / f"calibracion_{PIEZA}.json", out)
            if not any(v["falla"] for v in out["compuerta"][c].values()):
                out["elegido"] = w
                break
    C._guardar(SALIDA / f"calibracion_{PIEZA}.json", out)
    print("elegido", out["elegido"], flush=True)
    return out


def medir() -> None:
    crit = C.criterios()
    if (crit.get("fijados") or {}).get({"des": "desconocido", "exp": "explorar", "sil": "explorar"}[PIEZA]) is None:
        raise SystemExit("sin w fijado: la compuerta no pasó o no se registró")
    for mundo, conds in crit["medicion"]["cola"]:
        if mundo == "w4":
            w4(conds, range(*crit["medicion"]["semillas_w4"]))
        else:
            correr(mundo, conds, range(*crit["mundos"][mundo]["semillas_medicion"]), "medicion")


def veredicto() -> dict:
    crit = C.criterios()
    res = {}
    for mundo in crit["mundos"]:
        sem = range(*crit["mundos"][mundo]["semillas_medicion"])
        R = {}
        for d in sorted((SALIDA / mundo / "medicion").glob("*")):
            if d.is_dir():
                x = {s: json.loads((d / f"s{s}.json").read_text()) for s in sem if (d / f"s{s}.json").exists()}
                R[d.name] = {s: C.metricas(mundo, r) for s, r in x.items()}
        for nombre, niveles in C.pruebas(mundo).items():
            for b in R:
                if PIEZA in R and b != PIEZA:
                    res[f"{nombre}:{PIEZA}_vs_{b}"] = C._prioridad(R[PIEZA], R[b], niveles)
    comp = {k.split(":")[0]: v for k, v in res.items() if k.endswith("_vs_default")}
    w = None
    try:
        w = C.veredicto_w4(PIEZA, semillas=list(range(*crit["medicion"]["semillas_w4"])))
    except (KeyError, FileNotFoundError):
        pass
    out = {"juicio": C.juzgar(comp, w), "w4": w, "comparaciones": res}
    C._guardar(SALIDA / f"veredicto_{PIEZA}.json", out)
    for k, v in res.items():
        print(k, v["veredicto"], v["decide"], [(n["metrica"], round(n["media"], 3), [round(x, 3) for x in n["ic95"]],
                                               n["mcnemar_solo_a"], n["mcnemar_solo_b"]) for n in v["niveles"]])
    print(json.dumps({"juicio": out["juicio"], "w4": w and {k: w[k] for k in w if k != "flujos_por_paso"}}, indent=1,
                     ensure_ascii=False, default=float))
    return out


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior()         # medición cerrada: su «default» es el de entonces, sin sueño (README 6.26)
    a = sys.argv[1:]
    if a[0] == "correr":
        correr(a[1], a[2].split(","), C._rango(a[3]), a[4], int(a[5]) if len(a) > 5 else None)
    elif a[0] == "w4":
        w4(a[1].split(","), C._rango(a[2]))
    else:
        {"calibrar": calibrar, "calibrar_explorar": calibrar_explorar, "medir": medir, "veredicto": veredicto}[a[0]]()
