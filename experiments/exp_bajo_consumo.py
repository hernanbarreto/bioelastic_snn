"""Modo de bajo consumo (CerebroTasas(bajo_consumo=...)): la deuda sostenida sube el umbral de las ocultas.
Calibración, controles, medición y veredicto. Criterios en experiments/bajo_consumo_criterios.json.

    python experiments/exp_bajo_consumo.py calibrar | elegir | igualar
    python experiments/exp_bajo_consumo.py medir COND,COND [juegos|w4|pong+carro]
    python experiments/exp_bajo_consumo.py analizar
    python experiments/exp_bajo_consumo.py confirmar | veredicto_confirmacion     una vez, si los controles lo habilitan

Condiciones: «default»; «bc<kappa>» (tau 1 000); «fijo<kappa>» (el mismo umbral, sin mirar la energía);
«chico<n>» (el default con dos ocultas de n unidades). Caché por vida en results/bajo_consumo/<etapa>/. El default
se corre en la misma máquina que las demás condiciones, semilla por semilla.
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "experiments"))

import examen as EX  # noqa: E402
from bioelastic.mundo.pong import VERSIONES  # noqa: E402

CRIT = RAIZ / "experiments" / "bajo_consumo_criterios.json"
DIR = RAIZ / "results" / "bajo_consumo"
JUEGOS = ("pong", "breakout", "carro", "montana")


def cerebro(n: str) -> dict:
    if n == "default":
        return {}
    if n.startswith("bc"):
        return {"bajo_consumo": {"kappa": float(n[2:]), "tau": 1000.0}}
    if n.startswith("fijo"):
        return {"bajo_consumo": {"kappa": float(n[4:]), "fijo": True}}
    if n.startswith("chico"):
        return {"ocultas": (int(n[5:]), int(n[5:]))}
    raise KeyError(n)


def maquina() -> str:
    for x in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
        if x.startswith(("model name", "Model")):
            return x.split(":", 1)[1].strip()
    return "?"


def _deuda(serie, k) -> float:
    return float(np.mean([v[k] < 0 for v in serie])) if serie else 0.0


def vida(etapa: str, n: str, mundo: str, s: int) -> dict:
    f = DIR / etapa / n / mundo / f"s{s}.json"
    if f.exists():
        return json.loads(f.read_text())
    cr = EX.criterios()
    VERSIONES[n] = cerebro(n)
    t0 = time.process_time()
    if mundo == "pong":
        import exp_pong as XP
        pc = json.loads((RAIZ / "experiments" / "pong_criterios.json").read_text())
        p = cr["pong"]
        r = XP.una_vida(n, s, p["pasos_vida_evolucion"], pc["pasos_sesion"], False, desde=p["evolucion_desde"],
                        fija=p["pasos_vida"])
        u = pc["criterio_tasa"]
        out = {"pong_sesion": r["sesion"]["resto"]["largo_medio"], "pong_vida": r["vida"]["resto"]["tasa_golpe"],
               "pong_mundo": float(r["evolucion"].get("nivel_final", 0)), "llega": XP.llega(r, u),
               "llega_mundo": r["evolucion"].get("nivel_final", 0) >= pc["nivel_binario"],
               "pasos_hasta": XP.pasos_hasta_criterio(r, u), "deuda": _deuda(r["serie"], 4),
               "spikes": r["spikes_por_paso"], "sinapsis": r["sinapsis_por_paso"], "E_final": r["E_final"]}
    elif mundo == "w4":
        import exp_necesidad as XN
        reg = []
        orig = XN.vida
        XN.vida = lambda *a, **k: (reg.append(orig(*a, **k)), reg[-1])[1]
        try:
            q = EX._w4({"nombre": n, "cerebro": cerebro(n)}, s, cr)
        finally:
            XN.vida = orig
        r = reg[-1]
        out = {"vida": q["w4_vida"]["valor"], "anticipacion": q["w4_anticipacion"]["valor"],
               "balance": q["w4_balance"]["valor"], "vive": q["w4_vida"]["binario"], "causa": r["causa"],
               "flujos": r["flujos"], "energia_aprender_por_paso": r["energia_aprender_por_paso"],
               "spikes": r["spikes"] / max(r["vida"], 1), "sinapsis": r["sinapsis"] / max(r["vida"], 1)}
    else:
        import exp_bateria as XB
        cb = XB._criterios()
        r = XB.una_vida(mundo, n, s, cb[mundo]["pasos_vida"])
        m = XB.metricas_vida(mundo, r, cb)
        out = {mundo: m["final"], "llega": bool(m["llega"]), "pasos_hasta": m["pasos_hasta"],
               "deuda": _deuda(r["serie"], 2), "spikes": r["spikes_por_paso"], "sinapsis": r["sinapsis_por_paso"],
               "E_final": r["E_final"]}
        if "cuenta" in r:
            out["modo_bajo"] = r["cuenta"].get("modo_bajo", 0.0) / max(r["cuenta"]["pasos"], 1)
    out.update(maquina=maquina(), codigo=EX._codigo(), cpu_s=time.process_time() - t0)
    EX._guardar(f, out)
    print(etapa, n, mundo, s, {k: round(v, 3) if isinstance(v, float) else v for k, v in out.items()
                               if k not in ("maquina", "codigo", "flujos")}, flush=True)
    return out


MEDIDAS = {"pong_vida": "pong", "pong_mundo": "pong", "breakout": "breakout", "carro": "carro"}


def _x(etapa, n, mundo, ss, k):
    return np.array([vida(etapa, n, mundo, s)[k] for s in ss], float)


def gasto(etapa, n, ss, mundos=("pong", "breakout", "carro")) -> float:
    """Gasto variable por paso (spikes y sinapsis, sin el basal), media de los mundos."""
    return float(np.mean([_x(etapa, n, m, ss, "spikes") * 1e-6 + _x(etapa, n, m, ss, "sinapsis") * 4e-8 for m in mundos]))


def calibrar():
    c = json.loads(CRIT.read_text())["calibracion"]
    for s in c["semillas"]:
        for n in ["default", *c["grilla"]]:
            for m in ("pong", "breakout", "carro"):
                vida("piloto", n, m, s)


def elegir() -> dict:
    c = json.loads(CRIT.read_text())["calibracion"]
    ss = c["semillas"]
    out = {}
    for n in ["default", *c["grilla"]]:
        z = {}
        for k, m in MEDIDAS.items():
            b = _x("piloto", "default", m, ss, k)
            z[k] = float((_x("piloto", n, m, ss, k) - b).mean() / b.std(ddof=1))
        out[n] = {"puntaje": float(np.mean(list(z.values()))), "z": z, "gasto_por_paso": gasto("piloto", n, ss),
                  "medias": {k: float(_x("piloto", n, m, ss, k).mean()) for k, m in MEDIDAS.items()},
                  "deuda": {m: float(_x("piloto", n, m, ss, "deuda").mean()) for m in ("pong", "breakout", "carro")}}
    ok = [n for n in c["grilla"] if out[n]["puntaje"] >= c["piso"]]
    out["elegida"] = min(ok, key=lambda n: out[n]["gasto_por_paso"]) if ok else None
    (DIR / "piloto" / "eleccion.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


def igualar() -> dict:
    """El ancho del control chico cuyo gasto variable iguala al de la configuración elegida."""
    c = json.loads(CRIT.read_text())["calibracion"]
    ss = c["semillas"][:3]
    n = json.loads((DIR / "piloto" / "eleccion.json").read_text())["elegida"]
    y = gasto("piloto", n, ss)
    X = [16, 24, 32]
    G = [gasto("piloto", "default" if x == 32 else f"chico{x}", ss) for x in X]
    ancho = int(round(float(np.interp(y, G, X))))
    out = {"elegida": n, "gasto": y, "anchos": dict(zip(map(str, X), G)), "ancho": ancho}
    (DIR / "piloto" / "igualar.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


def medir(conds: str, que: str = "juegos"):
    c = json.loads(CRIT.read_text())["medicion"]
    if que == "w4":
        for s in range(c["w4"][0], c["w4"][1] + 1):
            for n in conds.split(","):
                vida("medicion", n, "w4", s)
        return
    for s in range(7000, 7020):
        for m in (JUEGOS if que == "juegos" else que.split("+")):
            if m == "montana" and s >= 7000 + c["semillas_montana"]:
                continue
            for n in conds.split(","):
                vida("medicion", n, m, s)


# ------------------------------------------------------------------ veredicto
def par(A, B, bA=None, bB=None) -> dict:
    """Regla simétrica pareada (más alto es mejor)."""
    a = {i: {"valor": float(x), "binario": None if bA is None else bool(bA[i])} for i, x in enumerate(A)}
    b = {i: {"valor": float(x), "binario": None if bB is None else bool(bB[i])} for i, x in enumerate(B)}
    return EX.comparar_pareado(a, b)


def comparar(cand: str, base: str) -> dict:
    out = {}
    d = DIR / "medicion"
    for m in (*JUEGOS, "w4"):
        ss = sorted(int(f.stem[1:]) for f in (d / cand / m).glob("s*.json") if (d / base / m / f.name).exists())
        if len(ss) < 5:
            continue
        A, B = ([vida("medicion", n, m, s) for s in ss] for n in (cand, base))
        assert all(x["maquina"] == y["maquina"] for x, y in zip(A, B)), "par de dos máquinas distintas"
        g = lambda R, k: np.array([r[k] for r in R], float)
        if m == "w4":
            niv = {"vida": par(g(A, "vida"), g(B, "vida"), g(A, "vive"), g(B, "vive")),
                   "vida_menos_0.9": par(g(A, "vida"), 0.9 * g(B, "vida")),
                   "anticipacion": par(g(A, "anticipacion"), g(B, "anticipacion")),
                   "balance": par(g(A, "balance"), g(B, "balance"))}
            no_inf = niv["vida_menos_0.9"]["ic95"][0] > 0 and niv["anticipacion"]["ic95"][0] > -0.03
            claves = ("vida", "anticipacion")
        else:
            med = {"pong": (("pong_sesion", None), ("pong_vida", "llega"), ("pong_mundo", "llega_mundo"))}.get(m, ((m, "llega"),))
            niv = {k: par(g(A, k), g(B, k), g(A, b) if b else None, g(B, b) if b else None) for k, b in med}
            no_inf = all(niv[k]["ic95"][0] > -g(B, k).std(ddof=1) or np.allclose(g(A, k), g(B, k)) for k, _ in med)
            claves = [k for k, _ in med]
            niv["pasos_hasta"] = par(-g(A, "pasos_hasta"), -g(B, "pasos_hasta"))
            niv["fraccion_en_deuda"] = par(-g(A, "deuda"), -g(B, "deuda"))
        niv["spikes"] = par(-g(A, "spikes"), -g(B, "spikes"))
        v1 = [niv[k]["veredicto"] for k in claves]
        nivel, v = 1, "empeora" if "empeora" in v1 else "mejora" if "mejora" in v1 else "empata"
        if v == "empata" and "pasos_hasta" in niv:
            nivel, v = 2, niv["pasos_hasta"]["veredicto"]
        if v == "empata":
            nivel, v = 3, niv["spikes"]["veredicto"]
            if v == "mejora" and not no_inf:
                v = "no concluyente"
        out[m] = {"n": len(ss), "no_inferior": bool(no_inf), "nivel": nivel, "veredicto": v, "medidas": niv}
    return out


def distingue() -> dict:
    """La condición de la confirmación (enmienda 3): contra cada control, gana el rendimiento (nivel 1) en al menos un
    juego y no lo pierde en ninguno."""
    out = {}
    for b in ("chico25", "fijo1"):
        r = comparar("bc1", b)
        v = {m: [x["veredicto"] for k, x in q["medidas"].items() if k not in ("pasos_hasta", "fraccion_en_deuda", "spikes")]
             for m, q in r.items()}
        out[b] = {"medidas": v, "distingue": any("mejora" in x and "empeora" not in x for x in v.values()) and
                  not any("empeora" in x for x in v.values())}
    out["confirma"] = all(out[b]["distingue"] for b in ("chico25", "fijo1"))
    return out


def confirmar():
    if not distingue()["confirma"]:
        print("los controles no habilitan la confirmación")
        return
    a, b = json.loads(CRIT.read_text())["enmienda_3"]["confirmacion"]["semillas"]
    for s in range(a, b + 1):
        for n in ("default", "bc1"):
            vida("confirmacion", n, "pong", s)


def veredicto_confirmacion() -> dict:
    c = json.loads(CRIT.read_text())["enmienda_3"]["confirmacion"]
    ss = range(c["semillas"][0], c["semillas"][1] + 1)
    A, B = ([vida("confirmacion", n, "pong", s) for s in ss] for n in ("bc1", "default"))
    assert all(x["maquina"] == y["maquina"] for x, y in zip(A, B))
    out = {}
    for k, b in (("pong_sesion", None), ("pong_vida", "llega"), ("pong_mundo", "llega_mundo")):
        g = lambda R, q: [r[q] for r in R]
        out[k] = par(g(A, k), g(B, k), g(A, b) if b else None, g(B, b) if b else None)
        out[k]["margen"] = c["margenes"][k]
        out[k]["no_inferior"] = out[k]["ic95"][0] > -c["margenes"][k]
    for k in ("deuda", "spikes"):
        out[k] = par([-r[k] for r in A], [-r[k] for r in B])
    out["pasa"] = all(out[k]["no_inferior"] and out[k]["veredicto"] != "empeora" for k in c["margenes"])
    (DIR / "confirmacion" / "veredicto.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))
    return out


def analizar() -> dict:
    d = DIR / "medicion"
    conds = [x.name for x in d.iterdir() if x.is_dir()] if d.exists() else []
    cand = [c for c in conds if c.startswith("bc")]
    out = {f"{c} - {b}": comparar(c, b) for c in cand for b in conds if b != c}
    out.update({f"{b} - default": comparar(b, "default") for b in conds if b != "default" and b not in cand})
    (d / "resumen.json").write_text(json.dumps(out, indent=1, default=float))
    for k, v in out.items():
        print("==", k)
        for m, r in v.items():
            print(f"  {m} n={r['n']} nivel {r['nivel']}: {r['veredicto']}, no inferior {r['no_inferior']}")
            for q, x in r["medidas"].items():
                print(f"     {q}: {x['candidato']:.4g} contra {x['default']:.4g}, {x['diferencia']:.3g} "
                      f"[{x['ic95'][0]:.3g}, {x['ic95'][1]:.3g}] McN {x['mcnemar_solo_candidato']}-{x['mcnemar_solo_default']} {x['veredicto']}")
    return out


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior()         # medición cerrada: su «default» es el de entonces, sin sueño (README 6.26)
    {"calibrar": calibrar, "elegir": elegir, "igualar": igualar, "medir": medir, "analizar": analizar,
     "distingue": lambda: print(json.dumps(distingue(), indent=1)), "confirmar": confirmar,
     "veredicto_confirmacion": veredicto_confirmacion}[sys.argv[1]](*sys.argv[2:])
