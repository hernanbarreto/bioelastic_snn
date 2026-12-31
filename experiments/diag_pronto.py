"""Diseño: examinarse antes (mejorando, ya) y qué les pasa a las vidas de CartPole que aun así se caen. Guarda cada vida en results/pronto/<mundo>/<brazo>/.

    BIOELASTIC_NUCLEO=1 python experiments/diag_pronto.py correr|leer mundo desde hasta brazo,...      brazos: los de diag_cuerpo.py (base, Q, QMS, QMSA) y los de NUEVOS
"""
import json
import os
import sys

os.environ["BIOELASTIC_MODOS"] = "1"
import diag_cuerpo as C  # noqa: E402,I001
import diag_memoria as D  # noqa: E402
import exp_version07 as V  # noqa: E402
import numpy as np  # noqa: E402
from bioelastic.mundo import nucleo  # noqa: E402

SAL = D.J.N.RAIZ / "results" / "pronto"
K = V.X.CONDICIONES
MODOS = ("aprende", "se examina", "reposo con azar", "reposo sin azar", "practica", "a prueba")
NUEVOS: dict = {}
D.brazo = D.J.brazo = V.A.brazo = V.A.J.brazo = lambda b: dict(NUEVOS[b] if b in NUEVOS else K[f"cu_{b}"])


def vida(m: str, b: str, s: int) -> dict:
    """La medida de siempre y, de cada juego suelto, los intentos con su estado al terminar, el modo en que estaba y cuándo se dio por sabida."""
    visto, de_siempre = [], nucleo.vida

    def mira(*a, **k):
        visto.append(de_siempre(*a, **k))
        return visto[-1]
    nucleo.vida = mira
    try:
        out = {"medidas": D.vida(m, b, s)}
    finally:
        nucleo.vida = de_siempre
    if visto:
        r = visto[0]
        q = np.array(r.get("modos", []), int)
        n = len(q)
        cortes = [0, *(np.flatnonzero(np.diff(q)) + 1).tolist()] if n else []
        out.update(episodios=[[e[1], e[3], bool(e[4])] for e in r["episodios"]], finales=[[round(x, 3) for x in f] for f in r.get("finales", [])],
                   modos=[[c, int(q[c])] for c in cortes], suficiencia=r["suficiencia"]["cambios"], ramas=[e[:2] for e in r.get("ramas", [])])
    return out


def leer(m, S, B):
    R = {b: {s: json.loads((SAL / m / b / f"s{s}.json").read_text()) for s in S} for b in B}
    print(f"\n== {m}, {len(S)} vidas por brazo, ± al 97.5 %")
    for q in R[B[0]][S[0]]["medidas"]:
        y, f = np.array([R[B[0]][s]["medidas"][q] for s in S], float), []
        for b in B:
            x = np.array([R[b][s]["medidas"][q] for s in S], float)
            d = x - y
            e = 2.28 * np.nanstd(d, ddof=1) / len(S) ** 0.5
            f.append(f"{b} {np.nanmean(x):.4g}" + ("" if b == B[0] else f" ({np.nanmean(d):+.3g} ± {e:.2g}{'*' if abs(np.nanmean(d)) > e else ''})"))
        print(f"   {q:22s}", "  ".join(f))
    if m == "acrobot":
        print("   trabadas", {b: sum(R[b][s]["medidas"]["retorno"] < -130 for s in S) for b in B})
    if m != "carro":
        return
    for b in B:
        L, t = [], np.zeros(6)
        for s in S:
            r = R[b][s]
            c, q = np.array([x[0] for x in r["modos"]]), [x[1] for x in r["modos"]]
            for i, k in enumerate(q):
                f = r["modos"][i + 1][0] if i + 1 < len(q) else 50000
                t[k] += max(0, f - max(r["modos"][i][0], 40000))
            for e, x in zip(r["episodios"], r["finales"]):
                if e[2] and e[0] > 40000:
                    L.append((s, q[int(np.searchsorted(c, e[0] - 1, side="right")) - 1], abs(x[0]) > 2.4, np.sign(x[0]), e[1], e[0], any(k == 3 and a < e[0] for a, k in r["modos"])))
        print(f"   {b}: {len(L)} caídas después de 40 000, en {len({x[0] for x in L})} vidas; por el borde {sum(x[2] for x in L)}; en vidas que ya habían aprobado {sum(x[6] for x in L)}")
        print("      caídas por modo", {MODOS[k]: sum(x[1] == k for x in L) for k in range(6)}, "| parte del tiempo", dict(zip(MODOS, (t / t.sum()).round(3).tolist())))
        ap = [next((a for a, k in R[b][s]["modos"] if k == 3), None) for s in S]
        print("      aprueban", sum(a is not None for a in ap), "de", len(S), "; mediana", np.median([a for a in ap if a is not None] or [np.nan]), "; exámenes por vida", np.mean([sum(k == 1 for _, k in R[b][s]["modos"]) for s in S]),
              "; vuelven a aprender después de aprobar", sum(any(k == 0 and a > p for a, k in R[b][s]["modos"]) for s, p in zip(S, ap) if p is not None))


if __name__ == "__main__":
    m_, S_, B_ = sys.argv[2], list(range(int(sys.argv[3]), int(sys.argv[4]))), sys.argv[5].split(",")
    if sys.argv[1] == "correr":
        for s_ in S_:
            for b_ in B_:
                f_ = SAL / m_ / b_ / f"s{s_}.json"
                if not f_.exists():
                    D.J.N.XF._guardar(f_, vida(m_, b_, s_))
    leer(m_, S_, B_)
