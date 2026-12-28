"""Sondeo de diseño: ¿alcanza la corteza compartida cuando la red duerme? (README 6.36, ramas solo en la acción).

  python experiments/diag_convivencia.py injerto 10000 10008     el default que duerme aprende CartPole, Pong bajo y Pong alto; se le
                                                                 devuelve la acción vieja, o la corteza vieja, y se la examina en CartPole
  python experiments/diag_convivencia.py injerto 10000 10008 default        lo mismo con el default 0.2, que no duerme
  python experiments/diag_convivencia.py ramas 10000 10004       ramas solo en la acción, la secuencia entera sin visitas: lo que
                                                                 elige cada rama guardada, al guardarla y al final, sobre lo mismo
  python experiments/diag_convivencia.py ramas 10000 10005 sin_sueno     lo mismo con el sueño apagado
Semillas de diseño: nada de acá entra en la medición.
"""
from __future__ import annotations

import copy
import json
import sys

import numpy as np

import exp_desafios as X
from bioelastic.mundo import desafios as D
from bioelastic.mundo.cerebro import SUENO_DEFECTO  # noqa: F401  (diag_restituir.py)

DESTINO = X.SALIDA / "sondeo_convivencia"


def _guardar(f, r):
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(r, indent=1, ensure_ascii=False))


def injerto(a: int, b: int, cond: str = "duerme") -> None:
    C = X.criterios()
    C["guiones"]["sondeo"] = {"fases": ["carro", "bajo", "alto"], "examen": 4000, "injerto": True, "politica": True}
    for s in range(a, b):
        f = DESTINO / ("injerto" if cond == "duerme" else f"injerto_{cond}") / f"s{s}.json"
        if not f.exists():
            _guardar(f, X.vivir("sondeo", cond, s, C))
        v = json.loads(f.read_text())["fases"]
        n, h = v[2]["sabe"]["carro"]["acierto"], v[0]["sabe"]["carro"]["acierto"]
        print(s, "CartPole al dominarlo", round(h, 3), "después", round(n, 3), "acción vieja",
              round(v[2]["injerto"]["accion"]["acierto"], 3), "corteza vieja", round(v[2]["injerto"]["corteza"]["acierto"], 3),
              "repasos", [round(x["repasos"]) for x in v], flush=True)


def ramas(a: int, b: int, version: str = "") -> None:
    """Para cada rama completa: su acierto recién guardada y al final de la vida, sola y con la corteza de ese momento."""
    C = X.criterios()
    X.PG.VERSIONES["suf_acc"] = {**X.CONDICIONES["suf_acc"], **(dict(sueno=None) if version == "sin_sueno" else {})}
    for s in range(a, b):
        f = DESTINO / (f"ramas_{version}" if version else "ramas") / f"s{s}.json"
        if not f.exists():
            G = [dict(C["desafios"][x], nombre=x) for x in ("carro", "bajo", "alto", "carro", "bajo")]
            m, ag = D.MundoDesafios(G, s), D.agente(s, "suf_acc")
            o, R, vistas = m.observar(), [], set()

            def solo(r, d):
                q = copy.deepcopy(ag)
                q.red.ram._abrir(q.red.ram.R[next(i for i, z in enumerate(ag.red.ram.R) if z is r)])
                q.red.ram = q.red.suf = None
                return X.examinar(q, C["desafios"][d], s, 4000)["acierto"]
            while not m.fin:
                a_ = ag.paso(o)
                k = len(m.fases) - 1
                for r in ag.red.ram.R:
                    if r.alcanza and id(r) not in vistas:
                        vistas.add(id(r))
                        R.append({"rama": r, "desafio": G[k]["nombre"], "t": m.t, "recien": solo(r, G[k]["nombre"])})
                o = m.paso(a_, ag.spikes, ag.sinapsis)
            for x in R:
                r = x.pop("rama")
                x["final"] = solo(r, x["desafio"]) if any(r is z for z in ag.red.ram.R) else None
            _guardar(f, {"semilla": s, "ramas": R, "guardadas": len(ag.red.ram.R), "repasos": ag.red.cuenta["repasos"],
                         "pasos_dormido": ag.red.cuenta["pasos_dormido"], "historia": ag.red.ram.historia,
                         "fases": [{"nombre": G[i]["nombre"], "domina": z["domina"], "pasos": z["t1"] - z["t0"],
                                    "acierto": float(np.mean([q for _, q in z["intentos"]]))} for i, z in enumerate(m.fases)]})
        v = json.loads(f.read_text())
        print(s, [(x["desafio"], round(x["recien"], 3), x["final"] and round(x["final"], 3)) for x in v["ramas"]], "repasos", v["repasos"],
              "guardadas", v["guardadas"], [(z["nombre"], z["domina"], z["pasos"], round(z["acierto"], 2)) for z in v["fases"]], flush=True)


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior("0.3.0")      # medido contra ese default (README 6.37)
    {"injerto": injerto, "ramas": ramas}[sys.argv[1]](int(sys.argv[2]), int(sys.argv[3]), *sys.argv[4:])
