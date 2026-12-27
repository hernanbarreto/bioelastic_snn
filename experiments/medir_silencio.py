"""Medición del silencio de la vida con la regla 9 de README 2.5 (`silencio_medicion.json`, preinscripta).

    PIEZA=sil python experiments/medir_silencio.py correr      # primera tanda, los siete mundos en orden
    PIEZA=sil python experiments/medir_silencio.py ampliar     # los mundos en duda, según la regla
    PIEZA=sil python experiments/medir_silencio.py controles   # en los mundos que gane
    PIEZA=sil python experiments/medir_silencio.py informe

Con FORMA=sus, la forma corregida, que explora solo si lo que sabe no la sustenta (`sustento_medicion.json`): los mismos
comandos y la misma regla, con sus semillas. Ahí W4 va primero y, si daña, no se corre lo demás.
"""
from __future__ import annotations

import json
import os
import sys

import con_nucleo  # noqa: E402

if __name__ == "__main__":
    con_nucleo.preparar_entorno()       # las vidas van al núcleo en Rust, que repite la referencia bit a bit

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

os.environ["PIEZA"] = "sil"
import exp_progreso as P  # noqa: E402
from bioelastic.mundo.cerebro import SUENO_DEFECTO  # noqa: E402
from bioelastic.mundo.pong import base_anterior  # noqa: E402
from exp_bateria import comparar  # noqa: E402

C = P.C
FORMA = os.environ.get("FORMA", "sil")
CR = json.loads((P.RAIZ / "experiments" / {"sil": "silencio_medicion.json", "sus": "sustento_medicion.json"}[FORMA]).read_text())
ORDEN, SEM = CR["orden"], CR["semillas"]
W4_BASE = {"sil": "vm", "sus": "base"}[FORMA]
ESCASOS = ("montana", "acrobot")
PASOS2 = {"montana": "pasos_hasta", "acrobot": "pasos_hasta", "pong8": "pasos_criterio", "carro": "pasos_hasta",
          "atrapar": "pasos_hasta", "breakout": "pasos_hasta"}


def correr(mundo: str, tanda: str, conds=("default", FORMA)) -> None:
    s = range(*SEM[mundo][tanda])
    if mundo == "w4" and FORMA == "sus":          # contra el default de 0.3.0, que duerme
        P.w4(["base" if c == "default" else c for c in conds], s, sueno=SUENO_DEFECTO)
    elif mundo == "w4":
        P.w4(["vm" if c == "default" else c for c in conds], s)
    else:
        P.correr(mundo, conds, s, "medicion")


def vidas(mundo: str, cond: str) -> dict:
    out = {}
    for tanda in ("primera", "ampliacion"):
        for s in range(*SEM[mundo][tanda]):
            if mundo == "w4":
                N = C._necesidad()
                r = N._hecho(f"{N.PREFIJO}_{W4_BASE if cond == 'default' else cond}_s{s}")
                if r:
                    out[s] = {"vida": float(r["vida"]), "anticipacion": float(r["pred_real_acierto"]), "murio": bool(r["murio"])}
            else:
                f = P.SALIDA / mundo / "medicion" / cond / f"s{s}.json"
                if f.exists():
                    r = json.loads(f.read_text())
                    m = C.metricas(mundo, r)
                    if mundo == "atrapar":
                        m["atrapadas"] = (m["final"] + 1) / 2
                    if mundo in ESCASOS:
                        m["tras"] = P.tras_la_primera(r)
                    out[s] = m
    return out


def ic(d: np.ndarray, conf: float) -> list[float]:
    n, h = len(d), 0.0
    if n > 1:
        h = float(stats.t.ppf(0.5 + conf / 2, n - 1) * d.std(ddof=1) / np.sqrt(n))
    return [float(d.mean() - h), float(d.mean() + h)]


def medida(a, b, signo: int, piso: float | None = None) -> dict:
    """Diferencia pareada sil - default, con más alto es mejor, y su estado según la regla."""
    a, b = signo * np.asarray(a, float), signo * np.asarray(b, float)
    d, ref = a - b, abs(float(b.mean()))
    i = ic(d, 0.975)
    if piso is not None and b.max() <= piso:
        e = "no hay qué dañar"
    elif i[1] < 0 and d.mean() <= -0.1 * ref:
        e = "daña"
    elif i[0] > -0.1 * ref:
        e = "no daña"
    else:
        e = "duda"
    return {"n": len(d), "sil": float(signo * a.mean()), "default": float(signo * b.mean()), "dif": float(d.mean()),
            "ic975": i, "ic9875": ic(d, 0.9875), "ic95": ic(d, 0.95), "margen": 0.1 * ref, "estado": e,
            "gana_9875": bool(ic(d, 0.9875)[0] > 0)}


PROPORCIONES = ("anticipacion", "tasa_final", "atrapadas")


def techo(x: dict) -> dict:
    """La regla 9 vigente cerca del techo, que entró después de esta preinscripción: también es daño que la parte que falla crezca la
    mitad. Se informa aparte; con duda, el mundo se amplía hasta su máximo fijado."""
    m = min(x["margen"], 0.5 * (1.0 - x["default"]))
    i = x["ic975"]
    return {"margen": m, "estado": "daña" if i[1] < 0 and x["dif"] <= -m else "no daña" if i[0] > -m else "duda"}


def analizar(mundo: str) -> dict:
    A, B = vidas(mundo, FORMA), vidas(mundo, "default")
    ss = sorted(set(A) & set(B))
    if len(ss) < 2:
        return {}
    g = lambda M, k: [float(M[s][k]) for s in ss]  # noqa: E731
    piso = {"montana": -200.0, "acrobot": -500.0}.get(mundo)
    out = {"n": len(ss), "nivel_1": {k: medida(g(A, k), g(B, k), 1, piso) for k in CR["medidas"]["nivel_1"][mundo]}}
    out["techo"] = {k: techo(v) for k, v in out["nivel_1"].items() if k in PROPORCIONES}
    if mundo in PASOS2:
        out["nivel_2"] = {PASOS2[mundo]: medida(g(A, PASOS2[mundo]), g(B, PASOS2[mundo]), -1)}
        out["spikes"] = [float(np.mean(g(M, "spikes_fija" if mundo == "pong8" else "spikes"))) for M in (A, B)]
    z = np.zeros(len(ss))
    if mundo == "pong8":
        x, y = (np.array(g(M, "tasa_final")) < P.C.criterios()["calibracion"]["trabada"] for M in (A, B))
    elif mundo == "w4":
        x, y = (np.array(g(M, "murio"), bool) for M in (A, B))
    else:
        x, y = (np.array([bool(M[s]["llega"]) for s in ss]) for M in (A, B))
    q = comparar(z, z, x, y)
    out["binario"] = {"que": {"pong8": "trabadas", "w4": "mueren antes del horizonte"}.get(mundo, "cumplen el criterio"),
                      "sil": int(x.sum()), "default": int(y.sum()), "solo_sil": q["mcnemar_solo_a"], "solo_default": q["mcnemar_solo_b"],
                      "p_mas_en_sil": q["p_a_mejor"], "p_mas_en_default": q["p_b_mejor"]}
    if mundo == "w4":
        d = np.array(g(A, "vida")) - 0.9 * np.array(g(B, "vida"))
        t = [np.array([M[s]["vida"] < 8000 for s in ss]) for M in (A, B)]
        q = comparar(z, z, *t)
        out["tempranas"] = {"que": "mueren antes del paso 8 000", "pieza": int(t[0].sum()), "default": int(t[1].sum()),
                            "solo_pieza": q["mcnemar_solo_a"], "solo_default": q["mcnemar_solo_b"], "p_mas_en_pieza": q["p_a_mejor"]}
        out["regla_8"] = {"vida-0.9default": ic(d, 0.975), "anticipacion": out["nivel_1"]["anticipacion"]["ic975"],
                          "cumple": bool(ic(d, 0.975)[0] > 0 and out["nivel_1"]["anticipacion"]["ic975"][0] > -0.03)}
    if mundo in ESCASOS:
        for c, M in (("pieza", A), ("default", B)):
            T = [M[s]["tras"] for s in ss if M[s]["tras"]["primera"]]
            out[f"tras_{c}"] = {"llegan": len(T), **({k: float(np.mean([t[k] for t in T if t[k] is not None])) for k in
                                ("primera", "siguientes_100", "ultimos_100", "hueco_maximo")} if T else {})}
    return out


def en_duda(mundo: str, a: dict) -> bool:
    if mundo in ESCASOS and not a["nivel_1"]["final"]["gana_9875"]:
        return True
    # en silencio_medicion.json el texto amplía solo lo que está en duda y el código ampliaba además W4 si no cumplía la
    # regla 8; vale el texto (enmienda 1 de ese archivo)
    return any(v["estado"] == "duda" for v in [*a["nivel_1"].values(), *(a["techo"].values() if FORMA == "sus" else ())])


def informe() -> dict:
    out = {m: analizar(m) for m in ORDEN}
    out = {m: a for m, a in out.items() if a}
    gana = [m for m in ESCASOS if m in out and out[m]["nivel_1"]["final"]["gana_9875"]]
    dana = [f"{m}:{k}" for m, a in out.items() for n in ("nivel_1", "nivel_2") for k, v in a.get(n, {}).items() if v["estado"] == "daña"]
    duda = [f"{m}:{k}" for m, a in out.items() for n in ("nivel_1", "nivel_2") for k, v in a.get(n, {}).items() if v["estado"] == "duda"]
    completo = len(out) == len(ORDEN)
    r8 = out.get("w4", {}).get("regla_8", {}).get("cumple")
    v = ("daña" if dana else "entra" if gana and completo and r8 else "faltan vidas") if completo else "en curso"
    res = {"resultado": v, "gana_en": gana, "dana_en": dana, "en_duda": duda, "w4_regla_8": r8, "mundos": out}
    C._guardar(P.SALIDA / {"sil": "medicion_silencio.json", "sus": "medicion_sustento.json"}[FORMA], res)
    for m, a in out.items():
        print(f"\n{m} n={a['n']} (sil = la pieza)  {a['binario']}")
        for n in ("nivel_1", "nivel_2"):
            for k, x in a.get(n, {}).items():
                print(f"   {k}: sil {x['sil']:.3f} default {x['default']:.3f} dif {x['dif']:+.3f} IC97.5 [{x['ic975'][0]:+.3f}, "
                      f"{x['ic975'][1]:+.3f}] margen {x['margen']:.3f} -> {x['estado']}{' · GANA' if x['gana_9875'] else ''}")
        for k in ("regla_8", "tempranas", "tras_pieza", "tras_default", "spikes", "techo"):
            if k in a:
                print("   ", k, a[k])
    print("\n", {k: res[k] for k in res if k != "mundos"})
    return res


if __name__ == "__main__":
    cmd = sys.argv[1]
    if FORMA == "sil":
        base_anterior()     # medición cerrada: su «default» es el de entonces, sin sueño (README 6.26)
    if cmd == "correr":
        for m in ORDEN:
            correr(m, "primera")
            if FORMA == "sus" and m == "w4" and any(v["estado"] == "daña" for v in analizar(m)["nivel_1"].values()):
                print("W4 daña: no se corre lo demás", flush=True)
                break
        informe()
    elif cmd == "ampliar":
        A = {m: analizar(m) for m in ORDEN}
        for m in ORDEN:
            if not A[m]:
                continue
            n = SEM[m]["primera"]
            if (A[m]["n"] > n[1] - n[0]) or en_duda(m, A[m]):
                print("amplía", m, flush=True)
                correr(m, "ampliacion")
        informe()
    elif cmd == "controles":
        for m in informe()["gana_en"]:
            for t in ("primera", "ampliacion"):
                if (P.SALIDA / m / "medicion" / FORMA / f"s{SEM[m][t][0]}.json").exists():
                    correr(m, t, (f"{FORMA}_azar", "grande", "sil" if FORMA == "sus" else "exp_1000"))
    else:
        informe()
