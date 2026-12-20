"""Etapa 7, necesidad 1: el cerebro de dos compartimentos aprende a anticipar sólo cuando lo necesita.

Un agente vive en el mundo digital (bioelastic/mundo) con uno de seis cerebros (mismo agente, mismas
señales internas, mismos reflejos, mismo costo por spike y por sinapsis):

  a  necesidad   CerebroDendritico: la presentación de aprender ocurre con probabilidad N = hambre
  b  siempre     el mismo aprendizaje en cada paso con objetivo, sin compuerta
  c  congelado   la misma red sin plasticidad
  d  reservorio  ocultas fijas al azar; salida y lecturas plásticas con la compuerta de necesidad
  e  lif         el aprendiz mínimo LIF con la tabla del modelo del mundo (referencia)
  f  azar        el mismo aprendizaje con probabilidad fija = la necesidad media de (a) en los pilotos

Mundo de la prueba (results/mundo/criterios_necesidad_1.json): el de las fases 1 a 3 sin memoria
explícita (capacidad 0: lo que no aprende el cerebro no se sabe) y con crianza (el mundo, como
progenitor, paga una ración que decrece hasta 0 al destete). La vida se mide hasta el horizonte H.

Uso (nice y un hilo; caché reanudable por semilla en results/mundo/necesidad_1/):
    python experiments/exp_necesidad.py vida a 100            una vida (piloto o medición)
    python experiments/exp_necesidad.py correr a,b,c 0-9      todas las vidas que falten
    python experiments/exp_necesidad.py resumen 0-9           tabla por condición
    python experiments/exp_necesidad.py veredicto             aplica los criterios preinscritos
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
from bioelastic.mundo.cerebro import CerebroDendritico, params_cerebro  # noqa: E402

SALIDA = pathlib.Path(os.environ.get("NECESIDAD_SALIDA", RAIZ / "results" / "mundo" / "necesidad_1"))
CRITERIOS = RAIZ / "results" / "mundo" / "criterios_necesidad_1.json"

CONDICIONES = {"a": "necesidad", "b": "siempre", "c": "congelado", "d": "reservorio", "e": "lif",
               "f": "azar"}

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
    if CRITERIOS.exists():
        return json.loads(CRITERIOS.read_text())["diseno"]
    return DISENO


def _guardar(nombre: str, datos: dict):
    SALIDA.mkdir(parents=True, exist_ok=True)
    tmp = SALIDA / (nombre + ".tmp")
    tmp.write_text(json.dumps(datos, indent=1, default=float))
    os.replace(tmp, SALIDA / (nombre + ".json"))


def _hecho(nombre: str):
    f = SALIDA / (nombre + ".json")
    return json.loads(f.read_text()) if f.exists() else None


def fabrica(cond: str, semilla: int, d: dict, K: int):
    modo = CONDICIONES[cond]
    if modo == "lif":
        return None
    p = params_cerebro(**d["red"])

    def f(n_in, n_acc, g, rng):
        return CerebroDendritico(n_in, n_acc, g, rng, modo=modo, ocultas=tuple(d["ocultas"]),
                                 por_clase=d["por_clase"], params=p, semilla=20_000 + semilla,
                                 p_azar=d.get("p_azar") or 0.0, sentidos=indices_sentidos(K))
    return f


def vida(cond: str, semilla: int, d: dict | None = None, registrar: bool = False) -> dict:
    """Una vida completa. Devuelve vida, energía, aprendizaje y desempeño en las fuentes."""
    d = d or diseno()
    mk = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d["mundo"].items()}
    m = Mundo(config(**mk), semilla=semilla)
    cfg = m.cfg
    ag = Agente(semilla=10_000 + semilla, K=cfg.K, aprendiz=fabrica(cond, semilla, d, cfg.K))
    i = m.agregar_agente(ag)
    Nc, E_cria, r_max, H = (d["crianza"]["pasos"], d["crianza"]["E_cria"], d["crianza"]["racion_max"],
                            d["horizonte"])
    gasto = racion = ingreso = 0.0
    spikes = sinapsis = 0
    n_pred = n_pred_ok = 0           # predicciones del próximo símbolo de una fuente real
    apuestas = {"real": [0, 0], "falsa": [0, 0], "toxica": [0, 0]}
    t_real = 0
    serie_E = []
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
            n_pred_ok += int(np.argmax(ag._pred) == m.simbolo[k])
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
           "frac_tiempo_real": t_real / max(vivio, 1),
           "apuestas": apuestas, "serie_E_cada_100": serie_E,
           "cpu_s": time.process_time() - t0}
    por_spike, por_sin = cfg.por_spike, cfg.por_sinapsis
    if isinstance(ag.red, CerebroDendritico):
        c = ag.red.cuenta
        out.update({k: c[k] for k in ("spk_percibir", "spk_aprender", "syn_red", "syn_lectura", "eventos",
                                      "validos")})
        out["necesidad_media"] = c["necesidad"] / max(c["pasos"], 1)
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


def correr(conds, semillas, prefijo="n1"):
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


def tabla(semillas, prefijo="n1", conds="abcdef"):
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


def veredicto(prefijo="n1"):
    crit = json.loads(CRITERIOS.read_text())
    semillas = crit["semillas_medicion"]
    R = {c: [_hecho(f"{prefijo}_{c}_s{s}") for s in semillas] for c in CONDICIONES}
    faltan = {c: sum(r is None for r in v) for c, v in R.items() if any(r is None for r in v)}
    if faltan:
        print("faltan vidas:", faltan)
        return None
    out = {"semillas": semillas, "tabla": tabla(semillas, prefijo)}
    cmp_ = {f"{x}-{y}": comparar(R[x], R[y]) for x, y in (("a", "c"), ("a", "d"), ("a", "b"), ("a", "e"),
                                                          ("a", "f"), ("b", "c"), ("b", "d"))}
    cmp_["energia_aprender_a-b"] = comparar(R["a"], R["b"], "energia_aprender_por_paso")
    out["comparaciones"] = cmp_
    principal = gana(cmp_["a-c"]) and gana(cmp_["a-d"])
    e_ab = cmp_["energia_aprender_a-b"]
    h2 = no_peor(cmp_["a-b"]) and e_ab["ic95"][1] < 0
    out["criterio_principal_cumple"] = principal
    out["hipotesis_necesidad_cumple"] = h2
    out["compuerta_por_el_momento"] = gana(cmp_["a-f"])
    out["reemplaza_al_aprendiz_minimo"] = no_peor(cmp_["a-e"]) and principal and h2
    _guardar(f"{prefijo}_veredicto", out)
    print(json.dumps(out, indent=1, default=float))
    return out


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
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
