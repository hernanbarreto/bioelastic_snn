"""El tomógrafo: por qué el candidato no nota que volvieron sus actos de siempre. Atrapar, se dan vuelta los controles y después vuelven.

    TOMOGRAFO_RAIZ=<carpeta con el código del candidato> nice -n 15 python experiments/tomografo_lectura.py 161052    # graba las tres vidas y arma la página
    python experiments/tomografo_lectura.py --pagina

Tres vidas con la misma semilla: el candidato como está, el mismo cambiando una sola cosa (abrir otra rama no le borra qué líneas son de cosas distintas, desde
12 pasos antes de que vuelvan los actos) y la 0.7.0. Los ganchos solo leen. La primera y la última se comparan enteras con el núcleo; la del medio es la primera
hasta ese paso, y de ahí en más existe solo en la referencia en Python.
lectura_siete.json: las siete vidas en que el candidato falla, como están y con el arreglo.
"""
from __future__ import annotations

import json
import sys
from math import log
from pathlib import Path

import tomografo as T
import numpy as np

X, SALIDA, AQUI = T.X, T.SALIDA, Path(__file__).resolve().parent
ANTES, LARGO = 12, 181
LECTURA = json.loads((AQUI / "tomografo_lectura.json").read_text()) if (AQUI / "tomografo_lectura.json").exists() else []


def vida(brazo: str, s: int):
    import diag_cuerpo                          # noqa: F401  (anota los brazos cu_*)
    import exp_actos as EA
    K, at = X.criterios(), {"juego": "atrapar", "racha": 40, "tope": 40000, "quedarse": 10000}
    K["desafios"].update(propio=at, cambiado={**at, "tope": 20000, **EA.CAMBIO["espejo"]})
    K["guiones"]["cambio"] = {"fases": ["propio", "cambiado", "propio"], "examen": 4000}
    X.CONDICIONES["_lectura"] = dict(X.CONDICIONES[brazo])
    T.NOMBRES.update(propio="Atrapar", cambiado="El contrario")
    return T.VidaDesafios("cambio", s, None, red="_lectura", criterios=K)


def grabar(brazo: str, s: int, arreglo: bool = False) -> dict:
    v = vida(brazo, s)
    t0, ag, o = v.medida["fases"][2]["t0"], v.agente(), v.m.observar()
    ram, E = ag.red.ram, ag.red.ejes
    A, paso, S = ram.actos, {}, []
    vive, reasigna = A.vive, A._reasigna

    def mira_vive(l, a, c, p):
        r = vive(l, a, c, p)
        paso["anota"] = [int(l), int(a), int(c)]
        return r

    def mira_reasigna(S_):
        q = max(range(len(S_)), key=lambda k: S_[k][0])
        m = list(A.mapa)
        for b, j in enumerate(A.otras[q]):
            m[j] = A.mapa[b]
        vara = log(20) if m == A.otro else max(log(20 * A.total), 5 * A.marca[q])
        paso["ve"] = [round(float(S_[q][0]), 1), round(float(vara), 1), round(float(S_[q][1]), 1), m, S_[q][2]]
        return reasigna(S_)

    A.vive, A._reasigna = mira_vive, mira_reasigna
    h, F, paleta, I = len(ram.historia), [], None, []
    while v.m.t < t0 + LARGO or (len(I) < 40 if arreglo else not v.fin()):
        t = v.m.t
        if arreglo and t == t0 - ANTES:
            E.otra_situacion = lambda: setattr(E, "antes", None)
        x = v.intento(o)
        paso.clear()
        dentro = t0 <= t < t0 + LARGO
        j = v.m.j.o
        cuadro, mapa = v.cuadro() if dentro else None, list(A.mapa)
        p0, paleta = paleta, int(j.paleta)
        if x >= 0 and t > t0:
            I.append(int(x))
        a = ag.paso(o)
        if dentro:
            F.append({"cuadro": cuadro, "intento": int(x) if t > t0 else -1, "hace": int(a), "mapa": mapa, "queda": list(A.mapa), "movio": None if x >= 0 or t == t0 else paleta - p0,
                      "pares": int(E.juntas.sum()) // 2, "prueba": A.prueba is not None, "hechos": [[q, int(n)] for _, q, n in ram.historia[h:]], **paso})
        h = len(ram.historia)
        o = v.m.paso(a, ag.spikes, ag.sinapsis)
    if not arreglo:
        A.vive, A._reasigna = vive, reasigna
        mal = v.comprobar(ag, [])
        if mal:
            raise SystemExit(f"{brazo}: la vida grabada no es la medida: {mal[:6]}")
    print("  ", brazo, arreglo, s, "t0", t0, "primeros 40:", sum(I[:40]), "medido", v.medida["fases"][2]["intentos"][:40].count("1"), "idéntica" if not arreglo else "", flush=True)
    return {"t0": t0, "T": len(F), "pasos": F, "de40": None if len(I) < 40 else sum(I[:40])}


def pagina() -> Path:
    d = json.loads((SALIDA / "lectura.json").read_text())
    q = SALIDA / "lectura_siete.json"
    d["siete"], d["lectura"] = json.loads(q.read_text()) if q.exists() else None, LECTURA
    madre, base = (AQUI / "tomografo.html").read_text(), (AQUI / "tomografo_lectura.html").read_text()
    for z in ("estilo", "comun"):
        base = base.replace(f"/*{z.upper()}*/", "".join(x.split(f"/*</{z}>*/")[0] for x in madre.split(f"/*<{z}>*/")[1:]))
    f = SALIDA / "lectura.html"
    f.write_text(base.replace("/*DATOS*/null", json.dumps(d, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")))
    print(f, f"{f.stat().st_size / 1e6:.2f} MB", flush=True)
    return f


if __name__ == "__main__":
    if sys.argv[1] != "--pagina":
        s = int(sys.argv[1])
        d = {"semilla": s, "nombres": ["Como está", "Con el arreglo", "0.7.0"], "vidas": [grabar("cu_Z", s), grabar("cu_Z", s, True), grabar("cu_base", s)]}
        (SALIDA / "lectura.json").write_text(json.dumps(d, ensure_ascii=False, separators=(",", ":")))
    if (AQUI / "tomografo_lectura.html").exists():
        pagina()
