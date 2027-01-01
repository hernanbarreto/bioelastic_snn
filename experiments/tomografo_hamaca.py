"""El tomógrafo: por qué una red se conforma. Acrobot, la misma semilla sin la cuna y con la cuna (exp_cuna.py).

    TOMOGRAFO_RAIZ=<carpeta con el código de la cuna> nice -n 15 python experiments/tomografo_hamaca.py 470074       # graba las dos vidas y arma la página
    python experiments/tomografo_hamaca.py --pagina

Las dos vidas enteras se graban con la referencia en Python, con ganchos que solo leen, y cada paso se compara con el núcleo.
hamaca_cuando.json: la misma semilla con la cuna encendida solo entre dos pasos, medida en una copia del núcleo con esa sola prueba.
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
LECTURA = [
    ("Para llegar hay que hamacarse: empujar a un lado y después al otro. Esta red empuja solo a la izquierda y descansa. Llega igual, pero tarda 166 pasos; la misma con la cuna tarda 100.", 2),
    ("El vicio nace antes de haber cobrado nunca. Las ganas de explorar, que tendrían que hacerla probar de todo, la empujan siempre para el mismo lado: entre los pasos 500 y 2 000 empuja a la derecha una sola vez. No siempre empieza así: de otras 25 semillas que se traban, en 16 el lado que les falta al final ya era el menos usado antes de cobrar; en las demás el vicio aparece después.", 0),
    ("En el paso 2 394 llega por primera vez, empujando a la izquierda. Aprende de lo que hizo, y desde ahí la que empuja a la izquierda es ella.", 1),
    ("No sabe que hay algo mejor: la derecha casi no la prueba. En el paso 17 080 da por sabido lo que sabe y deja de aprender. Se conforma.", None),
    ("La cuna compensa ese empujón parejo mientras nunca supo nada. La misma semilla prueba los dos lados, llega en el paso 1 183 y aprende a alternarlos.", None),
    ("Sacarle las ganas de explorar no es el arreglo: sin ellas, en esta semilla no llega ni una vez en 200 000 pasos.", None)]


def grabar(brazo: str, s: int) -> dict:
    import exp_cuna as C
    v = T.VidaSuelta("acrobot", s, PASOS, C.X.con_cuerpo(C.B[brazo], "acrobot"))
    E = [[e[0], e[3], int(e[4])] for e in v.r["episodios"]]
    llega = next(i for i, e in enumerate(E) if e[2])
    tarde = [e for e in E if e[0] >= 150_000]
    tipico = min(tarde, key=lambda e: abs(e[1] - np.median([x[1] for x in tarde])))
    W = [("Antes de llegar nunca", 300, 700), ("La primera vez que llega", max(E[llega][0], E[llega][0] + E[llega][1] - 250), E[llega][0] + E[llega][1] + 1), ("Un intento cualquiera, al final", tipico[0], tipico[0] + tipico[1] + 1)]
    ag, o, R, F = v.agente(), v.m.observar(), v.r["registro"], {}
    tm = T.Tomografo(ag)
    while not v.fin():
        t = v.m.t
        dentro = [n for n, a, b in W if a <= t < b]
        cuadro, x = (v.cuadro(), -1 if not (o.fin or o.corte) else int(o.fin)) if dentro else (None, -1)
        a = ag.paso(o)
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
    return {"intentos": E, "uso": uso, "final": [round(float((A[-PASOS // 3:] == k).mean()), 3) for k in range(3)], "primera": E[llega][0] + E[llega][1], "cierra": next((c[0] for c in v.r["suficiencia"]["cambios"] if c[1]), None),
            "mediana": float(np.median([e[1] for e in tarde])), "ventanas": {n: w.cerrar() for n, w in F.items()}}


def pagina() -> Path:
    d = json.loads((SALIDA / "hamaca.json").read_text())
    q = SALIDA / "hamaca_cuando.json"
    d["cuando"] = json.loads(q.read_text()) if q.exists() else None
    d["quien"] = json.loads((SALIDA / "hamaca_quien.json").read_text())       # de cada paso, lo que suma cada pieza a la preferencia
    d["lectura"] = LECTURA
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
