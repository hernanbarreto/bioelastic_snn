"""El tomógrafo: por qué una red se conforma. Acrobot, la misma semilla sin la cuna y con la cuna (exp_cuna.py).

    TOMOGRAFO_RAIZ=<carpeta con el código de la cuna> nice -n 15 python experiments/tomografo_hamaca.py 475000       # graba las dos vidas y arma la página
    python experiments/tomografo_hamaca.py --pagina

Las dos vidas enteras se graban con la referencia en Python, con ganchos que solo leen, y cada paso se compara con el núcleo.
La cuna es la segunda forma: termina para siempre cuando la red ya vive de lo que hace. hamaca_nuevas.json: las 300 vidas nuevas con que se confirmó.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import tomografo as T
import tomografo_dos as Q
import numpy as np

SALIDA, b64, AQUI = T.SALIDA, T.b64, Path(__file__).resolve().parent
PASOS = 200_000
F_LEC = AQUI / "tomografo_hamaca.json"


def grabar(brazo: str, s: int) -> dict:
    import exp_cuna as C
    v = T.VidaSuelta("acrobot", s, PASOS, C.X.con_cuerpo(C.B[brazo], "acrobot"))
    E = [[e[0], e[3], int(e[4])] for e in v.r["episodios"]]
    llega = next(i for i, e in enumerate(E) if e[2])
    tarde = [e for e in E if e[0] >= 150_000]
    tipico = min(tarde, key=lambda e: abs(e[1] - np.median([x[1] for x in tarde])))
    V_ = [("Antes de llegar nunca", 300, 700), ("La primera vez que llega", max(E[llega][0], E[llega][0] + E[llega][1] - 250), E[llega][0] + E[llega][1] + 1), ("Un intento cualquiera, al final", tipico[0], tipico[0] + tipico[1] + 1)]
    ag, o, R, F = v.agente(), v.m.observar(), v.r["registro"], {}
    tm, r, quien, sale = T.Tomografo(ag), ag.red, [], None
    lo_de = {"cuna": np.zeros(3)}
    mecer = r._mecer

    def mira(logit):
        q = logit.copy()
        mecer(logit)
        lo_de["cuna"] = logit - q
    r._mecer = mira
    while not v.fin():
        t = v.m.t
        dentro = [n for n, a, b in V_ if a <= t < b]
        cuadro, x = (v.cuadro(), -1 if not (o.fin or o.corte) else int(o.fin)) if dentro else (None, -1)
        lo_de["cuna"] = np.zeros(3)
        a = ag.paso(o)
        if t < 8_000:                                                   # cuánto empuja a la derecha más que a la izquierda cada cosa
            sabe = r.W_a.w @ r.phi
            quien.append([sabe[2] - sabe[0], r.sesgo_exp[2] - r.sesgo_exp[0], lo_de["cuna"][2] - lo_de["cuna"][0]])
        if sale is None and brazo == "cuna" and not r.cuna:
            sale = t
        for n in dentro:
            if n not in F:
                F[n] = Q.Ventana(v, t)
            F[n].anotar(tm, a, o, x, cuadro)
        o = v.m.paso(a, ag.spikes, ag.sinapsis)
        if tuple(R[t]) != (a, float(ag.spikes), float(ag.sinapsis), float(o.E), float(ag.red.valor)):
            raise SystemExit(f"{brazo}: en el paso {t + 1} la vida no es la del núcleo")
        if v.m.t % 20_000 == 0:
            print("  ", brazo, v.m.t, flush=True)
    A = np.array([x[0] for x in R])
    uso = [[round(float((A[i:i + 250] == k).mean()), 3) for k in range(3)] for i in range(0, 20_000, 250)]
    return {"intentos": E, "uso": uso, "final": [round(float((A[-PASOS // 3:] == k).mean()), 3) for k in range(3)], "primera": E[llega][0] + E[llega][1], "quien": np.round([np.mean(quien[i:i + 250], 0) for i in range(0, 8_000, 250)], 3).tolist(), "sale": sale, "cierra": next((c[0] for c in v.r["suficiencia"]["cambios"] if c[1]), None),
            "mediana": float(np.median([e[1] for e in tarde])), "ventanas": {n: w.cerrar() for n, w in F.items()}}


def pagina() -> Path:
    d = json.loads((SALIDA / "hamaca.json").read_text())
    d["lectura"] = json.loads(F_LEC.read_text()) if F_LEC.exists() else []
    d["nuevas"] = json.loads((SALIDA / "hamaca_nuevas.json").read_text())        # las 300 vidas de la confirmación (cuna2_criterios.json)
    madre, base = (AQUI / "tomografo.html").read_text(), (AQUI / "tomografo_hamaca.html").read_text()
    for z in ("estilo", "comun"):
        base = base.replace(f"/*{z.upper()}*/", "".join(x.split(f"/*</{z}>*/")[0] for x in madre.split(f"/*<{z}>*/")[1:]))
    f = SALIDA / "hamaca.html"
    f.write_text(base.replace("/*DATOS*/null", json.dumps(d, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")))
    print(f, f"{f.stat().st_size / 1e6:.2f} MB", flush=True)
    return f


if __name__ == "__main__":
    if sys.argv[1] != "--pagina":
        s = int(sys.argv[1])
        d = {"semilla": s, "pasos": PASOS, "actos": T.LADO3, "nombres": ["Sin la cuna", "Con la cuna"], "vidas": [grabar("sale", s), grabar("cuna", s)]}
        (SALIDA / "hamaca.json").write_text(json.dumps(d, ensure_ascii=False, separators=(",", ":")))
    pagina()
