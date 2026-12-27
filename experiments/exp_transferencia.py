"""¿Usa lo que sabe en un problema que nunca vio? (README, «Lo que sigue» 23). Preinscripción en transferencia_criterios.json.

Vidas cortas de dos desafíos. El segundo es siempre el mismo mundo, con la misma semilla, para todos los pasados:
  nueva        recién nacida
  pong         aprendió Pong bajo: el mismo tipo de problema, ir adonde va a caer la pelota
  carro        aprendió CartPole: la misma experiencia, sin relación
y el segundo es atrapar, o el espejo: atrapar visto exactamente igual, con izquierda y derecha cambiadas. Al espejo se llega desde Pong y
desde atrapar. Todas las llegadas parten de una copia de la misma red, así que comparten el pasado.

Uso: exp_transferencia.py correr <ojo> <condición,condición> 18000-18020 | leer | costo
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time

import exp_desafios as X
import numpy as np

from bioelastic.mundo import desafios as D

CRIT = X.RAIZ / "experiments" / "transferencia_criterios.json"
SALIDA = X.RAIZ / "results" / "transferencia"


def criterios() -> dict:
    return json.loads(CRIT.read_text())


def sinapsis(ag) -> float:
    c = ag.red.cuenta
    return float(c["syn_red"] + c["syn_lectura"] + c.get("syn_ramas", 0.0))


def llegar(ag, d: dict, semilla: int, E0: float, ojo: str, C: dict):
    """La red llega a un desafío y vive en él hasta dominarlo (y lo que se queda) o hasta el tope. Devuelve la fase, la red y su energía."""
    out = {"desafio": d["nombre"], "sabe_al_llegar": X.examinar(ag, d, semilla, C["examen"], ojo)["acierto"]}
    m = D.MundoDesafios([d], semilla, ojo, E0)
    o, f = m.observar(), m.fases[0]
    s0, t0 = sinapsis(ag), ag.red.suf.t if ag.red.suf is not None else 0
    sabia = ag.red.sabe
    while not m.fin:
        a = ag.paso(o)
        o = m.paso(a, ag.spikes, ag.sinapsis)
        if "sinapsis" not in out and f["domina"]:
            out["sinapsis"] = sinapsis(ag) - s0
    I = [r for _, r in f["intentos"]]
    out.update(domina=f["domina"], pasos=f["t_domina"] - f["t0"] if f["domina"] else d["tope"], sinapsis=out.get("sinapsis", sinapsis(ag) - s0),
               primeros=I[:40], acierto=float(np.mean(I)), E=o.E)
    if ag.red.suf is not None:          # el juicio: ¿llegó creyendo que le alcanzaba, y cuándo dijo que no?
        out["llega_en_reposo"] = bool(sabia)
        out["dice_que_no"] = next((t - t0 for t, c in ag.red.suf.cambios if t > t0 and not c), None)
        out["sabe_al_salir"] = bool(ag.red.sabe)
    if ag.red.ram is not None:
        out["ramas"] = [(t, q, i) for t, q, i in ag.red.ram.historia if t >= ag.red.ram.t - m.t]
    return out, ag, o.E


def una(cond: str, ojo: str, s: int, C: dict | None = None) -> dict:
    C = C or criterios()
    X.PG.VERSIONES["transferencia: " + cond] = X.CONDICIONES[cond]
    dd = {k: dict(v, nombre=k) for k, v in C["desafios"].items()}
    t0, out = time.time(), {"cond": cond, "ojo": ojo, "semilla": s, "llegadas": {}, "pasado": {}}
    nueva = lambda: (D.agente(s, "transferencia: " + cond, ojo), 0.5)  # noqa: E731
    redes = {"nueva": nueva()}
    for p, x in (("pong", "bajo"), ("carro", "carro")):
        ag, E = nueva()
        r, ag, E = llegar(ag, dd[x], s + 100_000, E, ojo, C)
        out["pasado"][p], redes[p] = r, (ag, E)
    for p, x in C["llegadas"][ojo]:
        ag, E = copy.deepcopy(redes[p])
        r, ag, E = llegar(ag, dd[x], s + 200_000 + (x == "espejo") * 100_000, E, ojo, C)
        out["llegadas"][f"{p}->{x}"] = r
        if p == "nueva":
            redes["atrapar"] = ag, E
    out["segundos"] = round(time.time() - t0, 1)
    return out


def una_nucleo(cond: str, ojo: str, s: int, C: dict | None = None) -> dict:
    """La misma prueba en Rust (README 4.6), bit a bit. nucleo.SinNucleo si la condición tiene una pieza que no está."""
    from bioelastic.mundo import nucleo
    C, t0 = C or criterios(), time.time()
    dd = {k: dict(v, nombre=k) for k, v in C["desafios"].items()}
    pasado = [dict(de="nueva", guarda=p, desafio=dd[x], semilla=s + 100_000) for p, x in (("pong", "bajo"), ("carro", "carro"))]
    sigue = [dict(de=p, guarda="atrapar" if p == "nueva" else None, desafio=dd[x], semilla=s + 200_000 + (x == "espejo") * 100_000)
             for p, x in C["llegadas"][ojo]]
    R = nucleo.cadenas([nucleo.pedido_cadena(pasado + sigue, s, cerebro=X.CONDICIONES[cond], ojo=ojo, examen=C["examen"])])[0]
    return {"cond": cond, "ojo": ojo, "semilla": s, "llegadas": {f"{p}->{x}": r for (p, x), r in zip(C["llegadas"][ojo], R[2:])},
            "pasado": {"pong": R[0], "carro": R[1]}, "motor": "rust", "segundos": round(time.time() - t0, 1)}


def una_motor(cond: str, ojo: str, s: int, C: dict | None = None) -> dict:
    """Con BIOELASTIC_NUCLEO=1, en Rust; si la condición tiene una pieza que el núcleo no tiene, la referencia."""
    if os.environ.get("BIOELASTIC_NUCLEO") == "1":
        from bioelastic.mundo import nucleo
        try:
            return una_nucleo(cond, ojo, s, C)
        except nucleo.SinNucleo as e:
            print("   en Python:", e, flush=True)
    return una(cond, ojo, s, C)


def correr(ojo: str, conds: str, a: int, b: int) -> None:
    for s in range(a, b):
        for c in conds.split(","):
            f = SALIDA / ojo / c / f"s{s}.json"
            if f.exists():
                continue
            r = una_motor(c, ojo, s)
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(r, ensure_ascii=False))
            print(ojo, c, s, {k: (round(v["sabe_al_llegar"], 2), round(float(np.mean(v["primeros"][:20])), 2), v["pasos"]) for k, v in r["llegadas"].items()},
                  r["segundos"], "s", flush=True)


MEDIDAS = {"sabe_al_llegar": 1, "primeros_20": 1, "pasos": -1, "sinapsis": -1}


def medida(r: dict, k: str) -> float:
    return float(np.mean(r["primeros"][:20])) if k == "primeros_20" else float(r[k])


def leer() -> dict:
    C, out = criterios(), {}
    T = C["alcanza"]
    for ojo in C["llegadas"]:
        R = {c: {int(f.stem[1:]): json.loads(f.read_text())["llegadas"] for f in (SALIDA / ojo / c).glob("s*.json")} for c in C["condiciones"]}
        R = {c: {s: v for s, v in q.items() if any(a <= s < b for a, b in C["semillas"]["medicion"].values())} for c, q in R.items()}
        for c, q in R.items():
            S = sorted(q)
            if len(S) < 2:
                continue
            o = out[f"{ojo} {c}"] = {"n": len(S)}
            v = lambda p, k: [medida(q[s][p], k) for s in S]  # noqa: E731, B023
            for a, b in C["comparaciones"]:
                if a in q[S[0]] and b in q[S[0]]:
                    o[f"{a} contra {b}"] = {k: X.comparar(v(a, k), v(b, k), g, techo=k in ("sabe_al_llegar", "primeros_20")) for k, g in MEDIDAS.items()}
            J = [q[s][p] for s in S for p in q[s] if p != "nueva->atrapar" and "dice_que_no" in q[s][p] and q[s][p]["llega_en_reposo"]]
            if J:                       # la verdad es el acierto de la copia congelada al llegar; el juicio, si dice que no antes de dominar
                no = [z for z in J if z["sabe_al_llegar"] < T]
                si = [z for z in J if z["sabe_al_llegar"] >= T]
                d = [z["dice_que_no"] for z in no if z["dice_que_no"] is not None]
                o["juicio"] = {"no_alcanzaba": len(no), "y_lo_dijo": len(d), "pasos_mediana": float(np.median(d)) if d else None,
                               "alcanzaba": len(si), "y_dijo_que_no": sum(z["dice_que_no"] is not None for z in si)}
        for a, b in C["entre_condiciones"]:         # ¿transfiere más una forma que otra? La ventaja de venir de Pong y no de CartPole
            S = sorted(set(R.get(a, {})) & set(R.get(b, {})))
            if len(S) > 1:
                g = lambda c, k, z: [z * (medida(R[c][s]["pong->atrapar"], k) - medida(R[c][s]["carro->atrapar"], k)) for s in S]  # noqa: E731, B023
                out[f"{ojo}: ventaja de {a} menos la de {b}"] = {k: {"diferencia": float(np.mean(np.subtract(g(a, k, z), g(b, k, z)))),
                                                                     "ic": X.ic(np.subtract(g(a, k, z), g(b, k, z)))} for k, z in MEDIDAS.items()}
    SALIDA.mkdir(parents=True, exist_ok=True)
    (SALIDA / "informe.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(X._redondo(out), indent=1, ensure_ascii=False))
    return out


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior("0.3.0")      # medido contra ese default (README 6.37)
    if sys.argv[1] == "leer":
        leer()
    else:
        correr(sys.argv[2], sys.argv[3], *map(int, sys.argv[4].split("-")))
