"""La forma que sigue: ramas que reconocen, con mantenimiento, contra la red vigente (experiments/forma_criterios.json; README 6.36).

    python experiments/exp_forma.py igualdad            # cada condición, en Python y en Rust
    python experiments/exp_forma.py correr [mundo]      # lo que falta, por semilla; retoma. Con BIOELASTIC_NUCLEO=1
    python experiments/exp_forma.py leer
"""
from __future__ import annotations

import json
import os
import sys
import time

import exp_desafios as X
import exp_necesaria as N
import exp_pong as XP
import exp_repaso as R
import exp_version as XV
import numpy as np

CRIT = X.RAIZ / "experiments" / "forma_criterios.json"
SALIDA = X.RAIZ / "results" / "forma"


def criterios() -> dict:
    return json.loads(CRIT.read_text())


def vida_pong(cond: str, s: int, pasos: int | None = None) -> dict:
    """La vida de Pong del examen: 50 000 pasos fijos y el mundo que evoluciona hasta los 150 000. En Rust si BIOELASTIC_NUCLEO=1."""
    XV.PIEZAS[f"forma_{cond}"] = kw = X.CONDICIONES[cond]
    if os.environ.get("BIOELASTIC_NUCLEO") != "1":
        r = XV.vida_pong(f"forma_{cond}", s, pasos)
    else:
        from bioelastic.mundo import nucleo
        pc, t0 = XP._criterios(), time.time()
        de_siempre = XP.jugar

        def jugar(ag, cfg, semilla, n, serie=0, **_):
            return nucleo.vida("pong", semilla, n, cerebro=kw, cfg=cfg, serie=serie)
        XP.jugar = jugar
        try:
            r = XP.una_vida(XV.version(f"forma_{cond}"), s, pasos or pc["pasos_vida_evolucion"], pc["pasos_sesion"], False,
                            desde=pc["evolucion_desde"], fija=pc["pasos_vida"])
        finally:
            XP.jugar = de_siempre
        r["segundos"] = time.time() - t0
    return {k: v for k, v in r.items() if k not in ("cond", "cuenta", "codigo")}


def vida(mundo: str, cond: str, s: int, pasos: int | None = None) -> dict:
    return vida_pong(cond, s, pasos) if mundo == "pong" else N.vida_w4(X.con_cuerpo(X.CONDICIONES[cond], "w4"), s)


def rango(C: dict, mundo: str) -> list:
    return [v for k, v in C["semillas"][mundo].items() if k in C["tandas"]]


def correr(solo: str | None = None) -> None:
    C = criterios()
    for mundo in C["semillas"]:
        if solo in (None, mundo):
            for a, b in rango(C, mundo):
                conds = [c for c in C["condiciones"] if mundo in C["mundos_de"].get(c, C["semillas"])]
                if mundo not in ("w4", "pong"):
                    X.correr(mundo, conds, range(a, b))
                    continue
                for s in range(a, b):
                    for c in conds:
                        f = SALIDA / mundo / c / f"s{s}.json"
                        if not f.exists():
                            R._guardar(f, vida(mundo, c, s))
                print(mundo, a, b, "listo", flush=True)


def igualdad(semilla: str = "10000") -> None:
    s, malas, fuera = int(semilla), [], ("segundos", "cpu_s", "motor", "codigo")
    C = criterios()
    for c in C["condiciones"]:
        for mundo in ("w4", "pong"):
            if mundo not in C["mundos_de"].get(c, C["semillas"]):
                continue
            r = []
            for m in ("0", "1"):
                os.environ["BIOELASTIC_NUCLEO"] = m
                r.append(json.loads(json.dumps({k: v for k, v in vida(mundo, c, s, 60_000).items() if k not in fuera})))
            d = [k for k in r[0] if r[0][k] != r[1].get(k) and str(r[0][k]) != str(r[1].get(k))]          # str: dos nan son iguales
            print(mundo, c, "igual" if not d else d, flush=True)
            malas += [(mundo, c)] * bool(d)
    if malas:
        sys.exit(f"distintas: {malas}")


def pong(r: dict) -> dict:
    e = XV.XF.medidas("pong", r) if hasattr(XV, "XF") else __import__("exp_factorial").medidas("pong", r)
    return {"nivel": e["pong_mundo"][0], "tasa_final": e["pong_vida"][0]}


def medidas(mundo: str, L, C: dict) -> dict[str, tuple]:
    """nombre: (valor por semilla, signo, es una proporción). L: semilla -> vida."""
    f = lambda g: {s: float(g(r)) for s, r in L.items()}  # noqa: E731
    if mundo == "w4":
        return {"vida": (f(lambda r: r["vida"]), 1, False), "anticipacion": (f(lambda r: r["pred_real_acierto"]), 1, True)}
    if mundo == "pong":
        return {k: (f(lambda r, k=k: pong(r)[k]), 1, k == "tasa_final") for k in ("nivel", "tasa_final")}
    if mundo.startswith("quietud"):
        return {"acierto": (f(lambda r: r["fases"][1]["acierto"]), 1, True)}
    if mundo == "calle":
        return {"dominar_el_cruce": (f(lambda r: X.hasta_dominar(r["fases"][1], C)), -1, False),
                "primeros_40_al_volver": (f(lambda r: np.mean(r["fases"][2]["primeros"])), 1, True),
                "volver_a_dominar": (f(lambda r: X.hasta_dominar(r["fases"][2], C)), -1, False)}
    out = {}
    for x in ("carro", "bajo", "alto"):
        out[f"visitas_{x}"] = (f(lambda r, x=x: np.mean([q["acierto"] for q in r["fases"][5:] if q["nombre"] == x])), 1, True)
        out[f"final_{x}"] = (f(lambda r, x=x: r["sabe_final"][x]["acierto"]), 1, True)
        out[f"dominar_{x}"] = (f(lambda r, x=x: X.hasta_dominar(X.fase(r, x), C)), -1, False)
    out["carro_tras_los_nuevos"] = (f(lambda r: X.fase(r, "alto")["sabe"]["carro"]["acierto"]), 1, True)
    out["energia_de_aprender_en_visitas"] = (f(lambda r: sum(q["energia_aprender"] for q in r["fases"][5:])), -1, False)
    return out


def leer() -> dict:
    C, K, out = criterios(), X.criterios(), {}
    for mundo in C["semillas"]:
        D = SALIDA if mundo in ("w4", "pong") else X.SALIDA
        M = {}
        for c in C["condiciones"]:
            L = {int(f.stem[1:]): json.loads(f.read_text()) for f in (D / mundo / c).glob("s*.json")}
            L = {s: r for s, r in L.items() if any(a <= s < b for a, b in rango(C, mundo))}
            if L:
                M[c] = medidas(mundo, L, K)
        for a, b in C["comparaciones"]:
            if a in M and b in M:
                o = out.setdefault(f"{a} contra {b}", {}).setdefault(mundo, {})
                for k, (x, signo, prop) in M[a].items():
                    y = M[b][k][0]
                    S = sorted(s for s in set(x) & set(y) if np.isfinite(x[s]) and np.isfinite(y[s]))
                    if len(S) > 1:
                        o[k] = X.comparar([x[s] for s in S], [y[s] for s in S], signo, techo=prop)
    for q in out.values():
        q["resumen"] = {e: [f"{m}: {k}" for m, z in q.items() if m != "resumen" for k, v in z.items() if v["estado"] == e] for e in ("gana", "daña", "duda")}
    SALIDA.mkdir(parents=True, exist_ok=True)
    (SALIDA / "informe.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(X._redondo(out), indent=1, ensure_ascii=False))
    return out


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior("0.3.0")      # medido contra ese default (README 6.37)
    {"igualdad": igualdad, "correr": correr, "leer": leer}[sys.argv[1]](*sys.argv[2:])
