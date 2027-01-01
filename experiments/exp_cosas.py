"""Confirmación de las dos piezas de «qué líneas son de la misma cosa» sobre la 0.8.0 (experiments/cosas_criterios.json; registro 6.49).

    BIOELASTIC_NUCLEO=1 python experiments/exp_cosas.py correr mundo,... [ampliacion] | leer mundo,... [ampliacion] | igualdad

Una vida por archivo, en results/cosas/<mundo>/<brazo>/; retoma. Solo se lee la tanda completa, una vez; la ampliación se lee junto con la primera.
"""
from __future__ import annotations

import json
import sys

import exp_candidato as E  # noqa: I001  primero: prepara el entorno del núcleo antes de NumPy
import numpy as np
from scipy.stats import binomtest

M, X = E.M, E.M.X
CR = json.loads((X.RAIZ / "experiments" / "cosas_criterios.json").read_text())
SAL = E.SAL = X.RAIZ / "results" / "cosas"
DOS = {"marco_grupo": True, "marco_duda": True}
M.CONDICIONES.update(base=M.CONDICIONES["0.8.0"], dos={**M.CONDICIONES["0.8.0"], **DOS}, duda={**M.CONDICIONES["0.8.0"], "marco_duda": True})
MALAS = ("caidas", "domina", "pasos", "volver", "falla", "fallos", "gasto")                  # lo que conviene que baje


def espejo(c: str, s: int) -> dict:
    """Atrapar, se invierten los controles y vuelven: lo de cambio_espejo, y las caídas con el juego ya dominado."""
    K = X.criterios()
    at = {"juego": "atrapar", "racha": 40, "tope": 40000, "quedarse": 10000}
    K["desafios"].update(propio=at, cambiado={**at, "tope": 20000, **M.CAMBIO["espejo"]})
    K["guiones"]["cambio"] = {"fases": ["propio", "cambiado", "propio"], "examen": 4000, "examen_anota": True}
    r, out, todas = X.vivir_motor("cambio", c, s, K), {}, 0
    for n, f in zip(("primera", "cambio", "volver"), r["fases"]):
        ii = f["intentos"]
        d = ii.find("1" * 40)
        fin = ii[d + 40:] if d >= 0 else ""
        k = sum(fin[i:i + 40].count("1") < 34 for i in range(0, len(fin) - 39, 40))
        todas += k
        out.update({f"{n}_40": ii[:40].count("1") / 40, f"{n}_caidas": k, f"{n}_acierto_despues": fin.count("1") / len(fin) if fin else float("nan"), f"{n}_domina": float(X.hasta_dominar(f, K))})
    return {"caidas": todas, **out, **{"sabe_" + k: v["acierto"] for k, v in r["sabe_final"].items()}}


M.SUELTOS["espejo"] = espejo
M.PROPORCION |= {"primera_40", "primera_acierto_despues", "cambio_acierto_despues", "volver_acierto_despues"}


def semillas(m: str, amplia: bool) -> list[int]:
    q = CR["mundos"][m]
    return [s for t in ("semillas", *(["ampliacion"] if amplia else [])) for s in range(*q[t])]


def brazos(m: str) -> list[str]:
    return CR["mundos"][m].get("brazos", ["base", "dos"])


def leer(m: str, amplia: bool) -> None:
    S, B = semillas(m, amplia), brazos(m)
    R = {b: M.datos(m, b, S, SAL) for b in B}
    if any(len(r) < len(S) for r in R.values()):
        raise SystemExit(f"{m}: falta completar la tanda {({b: len(r) for b, r in R.items()})}")
    Q = {b: M.medidas(m, r) for b, r in R.items()}
    for b in B[1:]:
        T = {k: [np.array([Q[a][k][0][s] for s in S], float) for a in ("base", b)] for k in Q["base"]}
        igual = sum(all(np.array_equal(u[i], w[i], equal_nan=True) for u, w in T.values()) for i in range(len(S)))
        print(f"\n== {m}, {len(S)} pares, {b} contra la 0.8.0. 97.5 %; * excluye el 0; D: del lado malo y de tamaño de daño. Con todas las medidas iguales, {igual}")
        for k, (u, w) in T.items():
            d = (w - u)[np.isfinite(w - u)]
            if len(d) < 3 or not d.any():
                print(f"   {k:50s} {np.nanmean(u):.5g} igual")
                continue
            i, a, z = X.ic(d), float(np.nanmean(u)), float(np.nanmean(w))
            baja = any(q in k for q in MALAS) and not k.endswith("_40") and "ya dominado" not in k
            prop = not baja and 0 <= min(np.nanmin(u), np.nanmin(w)) and max(np.nanmax(u), np.nanmax(w)) <= 1
            peor = z > a if baja else z < a
            tam = peor and ((1 - z >= 1.5 * (1 - a) if prop else False) or abs(z - a) >= 0.1 * abs(a))
            print(f"   {k:50s} {a:.5g} a {z:.5g}  {d.mean():+.4g} [{i[0]:+.4g}, {i[1]:+.4g}]{'*' if i[0] * i[1] > 0 else ''}{' D' if tam else ''}")
            if k.endswith("_40") or k.endswith("primeros 40"):                      # las que no lo notaron
                x, y = u < 0.7, w < 0.7
                n, e = int((y & ~x).sum()), int((x & ~y).sum())
                print(f"   {'':50s} menos del 70 %: {int(x.sum())} a {int(y.sum())}; entran {n}, salen {e}; más, p = {binomtest(n, n + e, alternative='greater').pvalue if n + e else 1:.3g}")


def w4_cien() -> None:
    """Las piezas prendidas y apagadas, 100 vidas de W4 enteras: todo lo que devuelve el motor, no solo las medidas."""
    import exp_necesidad as XN
    q = lambda c, s: repr({k: v for k, v in XN.vida("mundo_w4", s, M.EX.condicion_w4({"cerebro": M.cerebro(c, "w4")}, "mundo_w4")).items() if k != "cpu_s"})  # noqa: E731
    S = range(310000, 310100)                                                            # ya leídas
    print("w4, vidas enteras idénticas", sum(q("dos", s) == q("base", s) for s in S), "de", len(S), flush=True)


def igualdad() -> None:
    """Apagadas, la 0.8.0: en W4 y en cada mundo, con las piezas escritas en falso y, en W4, también prendidas."""
    M.CONDICIONES["apagadas"] = {**M.CONDICIONES["0.8.0"], "marco_grupo": False, "marco_duda": False}
    q = lambda r: json.loads(json.dumps({k: v for k, v in r.items() if k not in ("segundos", "codigo", "cond", "motor", "pasos_por_segundo")}, default=float))  # noqa: E731
    for m, c in (("w4", "dos"), ("w4", "apagadas"), ("espejo", "apagadas")):
        S = range(310000, 310010) if m == "w4" else range(161000, 161010)                 # ya leídas
        print(m, c, "idénticas", sum(q(M.vida(m, c, s)) == q(M.vida(m, "base", s)) for s in S), "de", len(S), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "igualdad":
        w4_cien() if "w4" in sys.argv else igualdad()
        sys.exit()
    amplia = "ampliacion" in sys.argv[3:]
    if sys.argv[1] == "correr":
        E.firmar()
    for m_ in sys.argv[2].split(","):
        M.correr(m_, semillas(m_, amplia), brazos(m_), SAL) if sys.argv[1] == "correr" else leer(m_, amplia)
