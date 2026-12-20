"""Etapa 4 en el mundo: el cerebro en tasas (bioelastic/mundo/cerebro.py) anticipa el próximo símbolo
y una compuerta decide cuándo aprende.

Un agente vive en el mundo digital (bioelastic/mundo) con uno de estos cerebros (mismo agente, mismas
señales internas, mismos reflejos, mismo costo por spike y por sinapsis):

  a   compuerta del déficit presente (N = hambre)          g1  compuerta alostática
  b   aprende siempre                                      g2  alostática más sorpresa
  c   sin plasticidad                                      f   azar con probabilidad fija
  d   reservorio que aprende siempre (en 2t, con la compuerta del déficit)
  da  reservorio con la compuerta del déficit
  e   aprendiz mínimo LIF con la tabla de pares (anterior, actual): techo descriptivo
  e1  el mismo aprendiz con una tabla de un solo símbolo (validez del mundo, pilotos)

El experimento se elige con NECESIDAD (2t o 3; por defecto 3): criterios en
results/mundo/criterios_necesidad_<n>.json y vidas en results/mundo/necesidad_<n>/. Necesidad 1 y 2
usaron el cerebro en spikes, que se borró: su código está en e0155a0 y 751393a. Mundo: W2 de
necesidad 2 (reglas de orden 2 de ciclo 12 que cambian, sin memoria explícita, con crianza).

Uso (nice y un hilo; caché reanudable por semilla):
    python experiments/exp_necesidad.py vida a 100            una vida (piloto o medición)
    python experiments/exp_necesidad.py correr a,b,c 0-9      todas las vidas que falten
    python experiments/exp_necesidad.py resumen 0-9           tabla por condición
    python experiments/exp_necesidad.py veredicto             aplica los criterios preinscritos
    python experiments/exp_necesidad.py potencia              cálculo de semillas (necesidad 2)
    python experiments/exp_necesidad.py validar W1            validez del mundo candidato (pilotos)
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from bioelastic.mundo import Agente, Mundo, config  # noqa: E402
from bioelastic.mundo.agente import indices_sentidos  # noqa: E402
from bioelastic.mundo.cerebro import CerebroTasas  # noqa: E402
from bioelastic.mundo.senales import Curiosidad  # noqa: E402

EXP = os.environ.get("NECESIDAD", "3")
SALIDA = pathlib.Path(os.environ.get("NECESIDAD_SALIDA", RAIZ / "results" / "mundo" / f"necesidad_{EXP}"))
CRITERIOS = RAIZ / "results" / "mundo" / f"criterios_necesidad_{EXP}.json"
PREFIJO = f"n{EXP}"

# condición -> (plasticidad, compuerta) del cerebro en tasas, o "lif" / "tabla1" (aprendiz mínimo)
CONDICIONES = {"a": ("completa", "deficit"), "b": ("completa", "siempre"), "c": ("congelada", "siempre"),
               "d": ("reservorio", "siempre"), "da": ("reservorio", "deficit"), "f": ("completa", "azar"),
               "g1": ("completa", "alostatica"), "g2": ("completa", "alostatica_sorpresa"),
               "e": "lif", "e1": "tabla1"}
if EXP == "2t":                  # en necesidad 2t el reservorio tenía la compuerta del déficit
    CONDICIONES["d"] = ("reservorio", "deficit")
MEDIDAS = ("a", "b", "c", "d", "da", "e", "f", "g1", "g2")

# Configuración fijada en la calibración piloto (semillas 100+) y escrita en el JSON de criterios
# antes de medir. La función `diseno()` la lee de ahí si existe.
DISENO = {
    "mundo": {"capacidad": 0, "fuentes": ["real", "real", "ruido"], "firmas": [0, 3, -1],
              "por_spike": 1e-6, "p_regen": 0.025, "tasa_cambio": 2e-4},
    "crianza": {"pasos": 4000, "E_cria": 0.5, "racion_max": 0.01},
    "horizonte": 30000,
    "red": {"T": 20},
    "ocultas": [32, 32],
    "por_clase": 4,
    "p_azar": None,
}


def diseno() -> dict:
    """El diseño fijado en los criterios ("diseno"; en necesidad 2, antes de fijar el mundo,
    "diseno_base")."""
    if CRITERIOS.exists():
        c = json.loads(CRITERIOS.read_text())
        return c.get("diseno") or c["diseno_base"]
    return DISENO


def diseno_candidato(nombre: str) -> dict:
    """Necesidad 2: el diseño base con el mundo candidato `nombre` (validez del mundo)."""
    c = json.loads(CRITERIOS.read_text())
    d = json.loads(json.dumps(c["diseno_base"]))
    d["mundo"] = next(w["mundo"] for w in c["mundos_candidatos"]["lista"] if w["nombre"] == nombre)
    return d


def validar(nombre: str, semillas=(100, 101, 102, 103, 104)):
    """Corre la validez del mundo candidato en las semillas piloto: (e), (e1) y (d)."""
    d = diseno_candidato(nombre)
    pref = f"{PREFIJO}v_{nombre}"
    for s in semillas:
        for c in ("e", "e1", "d"):
            n = f"{pref}_{c}_s{s}"
            if _hecho(n) is None:
                r = vida(c, s, d)
                _guardar(n, r)
                print(n, "vida", r["vida"], "anticipa %.2f" % r["pred_real_acierto"], flush=True)
    v = validez(pref, semillas)
    _guardar(f"{pref}_validez", v)
    return v


def _guardar(nombre: str, datos: dict):
    SALIDA.mkdir(parents=True, exist_ok=True)
    tmp = SALIDA / (nombre + ".tmp")
    tmp.write_text(json.dumps(datos, indent=1, default=float))
    os.replace(tmp, SALIDA / (nombre + ".json"))


def _hecho(nombre: str):
    f = SALIDA / (nombre + ".json")
    return json.loads(f.read_text()) if f.exists() else None


class CuriosidadUnSimbolo(Curiosidad):
    """La tabla del modelo del mundo indexada sólo por el símbolo actual (control de validez)."""

    def paso(self, k, previo, simbolo, p_cerebro=None):
        return super().paso(k, 0, simbolo, p_cerebro)

    def prediccion(self, k, previo, simbolo):
        return super().prediccion(k, 0, simbolo)


def fabrica(cond: str, semilla: int, d: dict, K: int):
    spec = CONDICIONES[cond]
    if spec in ("lif", "tabla1"):
        return "minimo"          # el aprendiz mínimo con la tabla del modelo del mundo
    plasticidad, compuerta = spec
    rt = d["red_tasas"]

    def f(n_in, n_acc, g, rng):
        return CerebroTasas(n_in, n_acc, g, rng, plasticidad=plasticidad, compuerta=compuerta,
                            ocultas=tuple(d["ocultas"]), eta=rt["eta"], amp=rt.get("amp", 0.125),
                            semilla=20_000 + semilla, p_azar=d.get("p_azar") or 0.0,
                            tau=d.get("tau") or 300.0, kappa=d.get("kappa") or 0.5, sentidos=indices_sentidos(K))
    return f


def vida(cond: str, semilla: int, d: dict | None = None, registrar: bool = False) -> dict:
    """Una vida completa. Devuelve vida, energía, aprendizaje y desempeño en las fuentes."""
    d = d or diseno()
    mk = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d["mundo"].items()}
    m = Mundo(config(**mk), semilla=semilla)
    cfg = m.cfg
    ag = Agente(semilla=10_000 + semilla, K=cfg.K, aprendiz=fabrica(cond, semilla, d, cfg.K))
    if CONDICIONES[cond] == "tabla1":
        ag.curio = CuriosidadUnSimbolo(ag.g, cfg.K)
    i = m.agregar_agente(ag)
    Nc, E_cria, r_max, H = (d["crianza"]["pasos"], d["crianza"]["E_cria"], d["crianza"]["racion_max"],
                            d["horizonte"])
    gasto = racion = ingreso = 0.0
    spikes = sinapsis = 0
    n_pred = n_pred_ok = 0           # predicciones del próximo símbolo de una fuente real
    apuestas = {"real": [0, 0], "falsa": [0, 0], "toxica": [0, 0]}
    t_real = 0
    serie_E = []
    pred_serie = []
    t0 = time.process_time()
    t = 0
    while t < H and i in m.agentes:
        if t < Nc:
            # crianza: el progenitor sostiene a la cría en E_cria (déficit moderado: la cría tiene
            # hambre y aprende, pero no muere); repone lo que falta, hasta r_max por paso
            v = m.agentes[i].vit
            r = min(r_max, max(0.0, E_cria - v.contenido_energia()))
            if r > 0:
                m.pagar(i, r)
                racion += r
        k = m.agentes[i].fuente
        n_ev = len(m.eventos)
        m.paso()
        t += 1
        for e in m.eventos[n_ev:]:
            if e[1] == "apuesta" and e[2] == i:
                _, rol, ok = e[3]
                if rol in apuestas:
                    apuestas[rol][0] += 1
                    apuestas[rol][1] += int(ok)
                    if ok:
                        ingreso += {"real": cfg.K_pago, "toxica": cfg.K_toxico}.get(rol, 0.0)
        if i not in m.agentes:
            break
        a = m.agentes[i]
        reg = a.registro
        gasto += reg["gasto"]
        spikes += reg["spikes"]
        sinapsis += reg["sinapsis"]
        if m.rol[k] == "real":
            t_real += 1
            n_pred += 1
            ok = int(np.argmax(ag._pred) == m.simbolo[k])
            n_pred_ok += ok
            pred_serie.append((t, ok))
        if t % 100 == 0:
            serie_E.append(round(float(a.vit.E), 4))
    vivio = t if i not in m.agentes else H
    murio = i not in m.agentes
    causa = m.muertos[-1]["causa"] if murio else ""
    out = {"cond": cond, "semilla": semilla, "vida": vivio, "murio": murio, "causa": causa,
           "energia_total": gasto, "racion": racion, "ingreso_apuestas": ingreso,
           "balance_por_paso": (ingreso - gasto) / max(vivio, 1),
           "spikes": spikes, "sinapsis": sinapsis,
           "pred_real_acierto": n_pred_ok / max(n_pred, 1), "pred_real_n": n_pred,
           "pred_real_acierto_ultimo_tercio": float(np.mean([o for (tt, o) in pred_serie if tt > 2 * vivio / 3]))
           if any(tt > 2 * vivio / 3 for (tt, _) in pred_serie) else float("nan"),
           "frac_tiempo_real": t_real / max(vivio, 1),
           "apuestas": apuestas, "serie_E_cada_100": serie_E,
           "cpu_s": time.process_time() - t0}
    por_spike, por_sin = cfg.por_spike, cfg.por_sinapsis
    if isinstance(ag.red, CerebroTasas):
        c = ag.red.cuenta
        out.update({k: c[k] for k in ("spk_percibir", "spk_aprender", "syn_red", "syn_lectura", "eventos",
                                      "validos")})
        out["necesidad_media"] = c["necesidad"] / max(c["pasos"], 1)
        out["compuerta_media"] = c["compuerta"] / max(c["validos"], 1)
        out["energia_aprender"] = c["spk_aprender"] * por_spike + (c["syn_red"] + c["syn_lectura"]) * por_sin
    else:
        # aprendiz mínimo: todos sus spikes son de percibir; aprender son sus cambios sinápticos
        # (pesos, lecturas y la tabla del modelo del mundo)
        out["energia_aprender"] = sinapsis * por_sin
    out["energia_aprender_por_paso"] = out["energia_aprender"] / max(vivio, 1)
    return out


def _semillas(txt: str) -> list[int]:
    if "-" in txt and "," not in txt:
        a, b = txt.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in txt.split(",")]


def correr(conds, semillas, prefijo=PREFIJO):
    d = diseno()
    for s in semillas:
        for c in conds:
            nombre = f"{prefijo}_{c}_s{s}"
            if _hecho(nombre) is not None:
                continue
            r = vida(c, s, d)
            _guardar(nombre, r)
            print(nombre, "vida", r["vida"], "pred %.2f" % r["pred_real_acierto"],
                  "aprender/paso %.2e" % r["energia_aprender_por_paso"], "cpu %.0f s" % r["cpu_s"], flush=True)


def tabla(semillas, prefijo=PREFIJO, conds=("a", "b", "c", "d", "e", "f", "e1")):
    filas = {}
    for c in conds:
        R = [_hecho(f"{prefijo}_{c}_s{s}") for s in semillas]
        R = [r for r in R if r is not None]
        if not R:
            continue
        f = lambda k: np.array([r[k] for r in R], float)
        filas[c] = {"n": len(R), "vida_media": float(f("vida").mean()),
                    "sobreviven": int(sum(not r["murio"] for r in R)),
                    "energia_aprender_por_paso": float(f("energia_aprender_por_paso").mean()),
                    "balance_por_paso": float(f("balance_por_paso").mean()),
                    "pred_real_acierto": float(f("pred_real_acierto").mean()),
                    "pred_real_acierto_ultimo_tercio": float(np.nanmean([r.get("pred_real_acierto_ultimo_tercio", np.nan)
                                                                         for r in R])),
                    "necesidad_media": float(np.mean([r.get("necesidad_media", np.nan) for r in R]))}
    return filas


# ------------------------------------------------------------------ regla simétrica (README 5.2)
def _t975(gl: int) -> float:
    from scipy import stats
    return float(stats.t.ppf(0.975, gl))


def comparar(A: list[dict], B: list[dict], clave="vida", H=None) -> dict:
    """A y B pareadas por semilla. Diferencia media A - B con IC 95 % (t pareada); McNemar exacto
    unilateral sobre «sobrevive hasta el horizonte» en las dos direcciones."""
    from scipy import stats
    a = np.array([r[clave] for r in A], float)
    b = np.array([r[clave] for r in B], float)
    dlt = a - b
    n = len(dlt)
    m = float(dlt.mean())
    se = float(dlt.std(ddof=1) / np.sqrt(n)) if n > 1 else float("inf")
    h = _t975(n - 1) * se
    sa = np.array([not r["murio"] for r in A])
    sb = np.array([not r["murio"] for r in B])
    b_ = int((sa & ~sb).sum())     # A sobrevive, B no
    c_ = int((~sa & sb).sum())     # B sobrevive, A no
    p_a = float(stats.binomtest(b_, b_ + c_, 0.5, alternative="greater").pvalue) if b_ + c_ else 1.0
    p_b = float(stats.binomtest(c_, b_ + c_, 0.5, alternative="greater").pvalue) if b_ + c_ else 1.0
    return {"n": n, "media": m, "ic95": [m - h, m + h], "a_mejor_en": int((dlt > 0).sum()),
            "b_mejor_en": int((dlt < 0).sum()), "mcnemar_a_sobrevive_b_no": b_, "mcnemar_b_sobrevive_a_no": c_,
            "p_a_mejor": p_a, "p_b_mejor": p_b}


def gana(cmp_: dict) -> bool:
    """A gana a B: IC 95 % de la diferencia de vida enteramente > 0 y McNemar no significativo a favor
    de B (p_b_mejor >= 0.05)."""
    return cmp_["ic95"][0] > 0 and cmp_["p_b_mejor"] >= 0.05


def no_peor(cmp_: dict) -> bool:
    """A no es peor que B: el IC 95 % de A - B no queda enteramente < 0 y McNemar no significativo a
    favor de B."""
    return cmp_["ic95"][1] >= 0 and cmp_["p_b_mejor"] >= 0.05


def veredicto(prefijo=PREFIJO):
    crit = json.loads(CRITERIOS.read_text())
    semillas = crit.get("semillas_medicion") or crit["semillas"]["medicion"]
    if EXP == "3":
        return veredicto_n3(prefijo)
    conds = [c for c in crit["condiciones"] if c != "e1"]
    R = {c: [_hecho(f"{prefijo}_{c}_s{s}") for s in semillas] for c in conds}
    faltan = {c: sum(r is None for r in v) for c, v in R.items() if any(r is None for r in v)}
    if faltan:
        print("faltan vidas:", faltan)
        return None
    out = {"semillas": semillas, "tabla": tabla(semillas, prefijo, conds)}
    cmp_ = {f"{x}-{y}": comparar(R[x], R[y]) for x, y in (("a", "c"), ("a", "d"), ("a", "b"), ("a", "e"),
                                                          ("a", "f"), ("b", "c"), ("b", "d"))}
    cmp_["energia_aprender_a-b"] = comparar(R["a"], R["b"], "energia_aprender_por_paso")
    for x, y in (("a", "c"), ("a", "d"), ("a", "b"), ("a", "e")):
        cmp_[f"anticipacion_{x}-{y}"] = comparar(R[x], R[y], "pred_real_acierto")
    out["comparaciones"] = cmp_
    principal = gana(cmp_["a-c"]) and gana(cmp_["a-d"])
    e_ab = cmp_["energia_aprender_a-b"]
    h2 = no_peor(cmp_["a-b"]) and e_ab["ic95"][1] < 0
    out["criterio_principal_cumple"] = principal
    out["hipotesis_necesidad_cumple"] = h2
    out["compuerta_por_el_momento"] = gana(cmp_["a-f"])
    out["reemplaza_al_aprendiz_minimo"] = no_peor(cmp_["a-e"]) and principal and h2
    out["momento_a-f"] = {"gana": gana(cmp_["a-f"]), "comparacion": cmp_["a-f"]}
    _guardar(f"{prefijo}_veredicto", out)
    print(json.dumps(out, indent=1, default=float))
    return out


def calibrar_compuerta(parametro: str, valores, cond: str, base: dict | None = None,
                       semillas=(100, 101, 102, 103, 104)):
    """Necesidad 3: elige el parámetro de una compuerta en las semillas piloto. Regla preinscrita:
    mayor vida media; dentro del 2 % de la mejor, mayor anticipación; después, menos energía de
    aprender por paso."""
    filas = []
    for v in valores:
        d = json.loads(json.dumps(base or diseno()))
        d[parametro] = v
        R = []
        for s_ in semillas:
            nom = f"{PREFIJO}p_{cond}_{parametro}{v:g}_s{s_}"
            r = _hecho(nom)
            if r is None:
                r = vida(cond, s_, d)
                _guardar(nom, r)
                print(nom, "vida", r["vida"], "anticipa %.2f" % r["pred_real_acierto"], flush=True)
            R.append(r)
        filas.append({"valor": v, "vida": float(np.mean([r["vida"] for r in R])),
                      "anticipacion": float(np.mean([r["pred_real_acierto"] for r in R])),
                      "energia_aprender": float(np.mean([r["energia_aprender_por_paso"] for r in R]))})
    mejor = max(f["vida"] for f in filas)
    cand = [f for f in filas if f["vida"] >= 0.98 * mejor]
    cand.sort(key=lambda f: (-f["anticipacion"], f["energia_aprender"]))
    return {"elegido": cand[0]["valor"], "filas": filas}


def veredicto_n3(prefijo=PREFIJO):
    crit = json.loads(CRITERIOS.read_text())
    semillas = crit["semillas_medicion"]
    conds = crit["condiciones_medidas"]
    R = {c: [_hecho(f"{prefijo}_{c}_s{s}") for s in semillas] for c in conds}
    faltan = {c: sum(r is None for r in v) for c, v in R.items() if any(r is None for r in v)}
    if faltan:
        print("faltan vidas:", faltan)
        return None
    out = {"semillas": semillas, "tabla": tabla(semillas, prefijo, conds), "comparaciones": {}}
    C = out["comparaciones"]
    for x, y in (("b", "c"), ("b", "d"), ("b", "da"), ("b", "e")):
        C[f"vida_{x}-{y}"] = comparar(R[x], R[y])
        C[f"anticipacion_{x}-{y}"] = comparar(R[x], R[y], "pred_real_acierto")
    confirmado = gana(C["vida_b-c"]) and gana(C["vida_b-d"])
    out["cerebro_confirmado"] = confirmado
    entran = []
    for g in ("a", "g1", "g2"):
        v = comparar(R[g], R["b"])
        an = comparar(R[g], R["b"], "pred_real_acierto")
        en = comparar(R[g], R["b"], "energia_aprender_por_paso")
        ok = no_peor(v) and an["ic95"][1] >= 0 and en["ic95"][1] < 0
        C[f"vida_{g}-b"], C[f"anticipacion_{g}-b"], C[f"energia_aprender_{g}-b"] = v, an, en
        out[f"compuerta_{g}_entra"] = ok
        if ok:
            t = out["tabla"][g]
            entran.append((-t["pred_real_acierto"], -t["vida_media"], t["energia_aprender_por_paso"], g))
    out["compuerta_por_defecto"] = sorted(entran)[0][3] if entran else "siempre"
    if not confirmado:
        out["decision"] = "el cerebro en tasas no se confirma: se borra"
    else:
        cg = CONDICIONES[out["compuerta_por_defecto"]][1] if entran else "siempre"
        out["decision"] = (f"CerebroTasas pasa al default del agente con plasticidad completa y compuerta {cg}"
                           + ("" if entran else "; ninguna compuerta cumple: en este mundo la necesidad no limita el aprendizaje"))
    _guardar(f"{prefijo}_veredicto", out)
    print(json.dumps(out, indent=1, default=float))
    return out


def potencia(objetivo=0.8, n_max=80):
    """Número de semillas de necesidad 2 (preinscrito): la menor n con potencia >= objetivo para que
    el IC 95 % (t pareada) de la diferencia de vida a - d quede > 0, suponiendo el efecto y el desvío
    de las diferencias pareadas medidos en necesidad 1 (t no central). Se informa también a - c y
    a - b, y la potencia por remuestreo de las 10 diferencias observadas."""
    from scipy import stats
    d1 = RAIZ / "results" / "mundo" / "necesidad_1"
    R = {c: [json.loads((d1 / f"n1_{c}_s{s}.json").read_text())["vida"] for s in range(10)] for c in "abcd"}
    out = {}
    rng = np.random.default_rng(0)
    for x, y in (("a", "d"), ("a", "c"), ("a", "b")):
        dif = np.array(R[x], float) - np.array(R[y], float)
        delta, sd = float(dif.mean()), float(dif.std(ddof=1))
        filas = {}
        for n in range(10, n_max + 1):
            t = stats.t.ppf(0.975, n - 1)
            pw = float(stats.nct.sf(t, n - 1, delta * np.sqrt(n) / sd))
            muestras = rng.choice(dif, size=(4000, n))
            lo = muestras.mean(1) - stats.t.ppf(0.975, n - 1) * muestras.std(1, ddof=1) / np.sqrt(n)
            filas[n] = (pw, float((lo > 0).mean()))
        n_ok = next((n for n, (pw, _) in filas.items() if pw >= objetivo), None)
        out[f"{x}-{y}"] = {"delta": delta, "desvio": sd, "n_minimo_t_no_central": n_ok,
                           "potencia_en": {n: {"t_no_central": round(v[0], 3), "remuestreo": round(v[1], 3)}
                                           for n, v in filas.items() if n in (10, 20, 30, 32, 35, 40, 50, 60)}}
    return out


def validez(prefijo=PREFIJO, semillas=(100, 101, 102, 103, 104)):
    """Validez del mundo en las semillas piloto (preinscrita en los criterios): el techo (e) vive y
    anticipa; la tabla de un símbolo (e1) y el reservorio (d) quedan claramente debajo."""
    crit = json.loads(CRITERIOS.read_text())["validez_del_mundo"]
    R = {c: [_hecho(f"{prefijo}_{c}_s{s}") for s in semillas] for c in ("e", "e1", "d")}
    if any(r is None for v in R.values() for r in v):
        return None
    H = json.loads(CRITERIOS.read_text())["diseno_base"]["horizonte"]
    vida = {c: float(np.mean([r["vida"] for r in v])) for c, v in R.items()}
    ant = {c: float(np.mean([r["pred_real_acierto"] for r in v])) for c, v in R.items()}
    chequeos = {
        "techo_vive": vida["e"] >= crit["techo_vida_min_frac"] * H,
        "techo_anticipa": ant["e"] >= crit["techo_anticipacion_min"],
        "tabla1_falla_anticipacion": ant["e1"] <= crit["tabla1_anticipacion_max"],
        "tabla1_falla_vida": vida["e1"] <= crit["tabla1_vida_max_frac_del_techo"] * vida["e"],
        "reservorio_debajo_anticipacion": ant["d"] <= ant["e"] - crit["reservorio_brecha_anticipacion_min"],
        "reservorio_debajo_vida": vida["d"] <= crit["reservorio_vida_max_frac_del_techo"] * vida["e"],
    }
    return {"vida_media": vida, "anticipacion": ant, "chequeos": chequeos, "valido": all(chequeos.values())}


def main(argv):
    cmd = argv[0]
    if cmd == "vida":
        r = vida(argv[1], int(argv[2]))
        print(json.dumps({k: v for k, v in r.items() if k != "serie_E_cada_100"}, indent=1, default=float))
    elif cmd == "correr":
        correr(argv[1].split(","), _semillas(argv[2]), *(argv[3:4] or []))
    elif cmd == "resumen":
        print(json.dumps(tabla(_semillas(argv[1]), *(argv[2:3] or [])), indent=1))
    elif cmd == "veredicto":
        veredicto(*(argv[1:2] or []))
    elif cmd == "potencia":
        print(json.dumps(potencia(), indent=1))
    elif cmd == "calibrar":
        # calibrar <parametro> <v1,v2,...> <condición>
        r = calibrar_compuerta(argv[1], [float(x) for x in argv[2].split(",")], argv[3])
        _guardar(f"{PREFIJO}_calibracion_{argv[1]}", r)
        print(json.dumps(r, indent=1))
    elif cmd == "validar":
        print(json.dumps(validar(argv[1]), indent=1, default=float))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
