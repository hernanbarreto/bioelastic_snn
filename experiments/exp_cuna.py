"""La cuna (cuna de cerebro.py), segunda forma: al nacer y mientras vive a pérdida, la red empuja hacia los actos que menos usó; sobre el candidato que sigue.

    BIOELASTIC_NUCLEO=1 python experiments/exp_cuna.py correr|leer|ampliar|conjunto mundo,... [brazo,...] [desde hasta] [carpeta]

Brazos: sale (el candidato), cuna (con ella), vieja y vieja_cuna (la 0.7.0 sin y con ella). La primera forma empujaba hasta la primera vez que lo que sabía
alcanzaba, entre actos opuestos o entre todos: destrababa Acrobot y dañaba Atrapar con viento (commit 71247d5c, cuna_criterios.json; registro 6.45).
Mundos: los de diag_memoria.py; acrobot, con lo que le costó cada llegada en la vida entera; atrapar_viento, el caso difícil: el viento corre la paleta a
la izquierda un paso de cada dos, y hay que ir a la derecha muchas más veces que a la izquierda; w4.
Una vida por archivo; retoma. Sin semillas ni carpeta, lo preinscripto en cuna2_criterios.json, y se lee solo completo.
"""
from __future__ import annotations

import json
import sys
from math import comb

import diag_cuerpo as C  # noqa: I001  primero: prepara el entorno del núcleo antes de NumPy
import diag_memoria as D
import exp_version07 as V
import numpy as np

RAIZ, X, L = D.J.N.RAIZ, V.X, D.J.L
F_CR = RAIZ / "experiments" / "cuna2_criterios.json"
CR = json.loads(F_CR.read_text()) if F_CR.exists() else {}
SALE, VIEJA = X.CONDICIONES["cu_ZL"], X.CONDICIONES["hr_todo"]
B = {"sale": SALE, "cuna": {**SALE, "cuna": True}, "vieja": VIEJA, "vieja_cuna": {**VIEJA, "cuna": True}}
D.brazo = D.J.brazo = V.A.brazo = V.A.J.brazo = lambda b: dict(B[b])
MALAS = ("trabada", "pasos_por_llegada", "fallos", "fallos_10000", "alcanza", "domina", "gasto", "muere", "muere_temprano", "muere_al_destete", "falla_despues")


def una(m: str, b: str, s: int) -> dict:
    if m not in ("acrobot", "atrapar_viento"):
        return D.vida(m, b, s)
    from bioelastic.mundo import atrapar, nucleo
    j = m.removesuffix("_viento")
    T, cfg = L.JUEGOS[j][0], atrapar.ConfigAtrapar(viento=2) if m == "atrapar_viento" else None
    r = nucleo.vida(j, s, T, cerebro=X.con_cuerpo(B[b], j), cfg=cfg, examen=L.EXAMEN[j], registrar=True)
    E, c = r["episodios"], r["suficiencia"]["cambios"]
    A = np.array([x[0] for x in r["registro"]])
    out = {**L.dominio(L.aciertos(j, r, r["cfg"]), [e[1] for e in E], T, L.JUEGOS[j][1]), "alcanza": float(c[0][0] if c else T), "gasto": float(r["gasto"]) / T if "gasto" in r else 0.0,
           "sabe": float(np.mean(L.aciertos(j, r["examen"]["mejor"], r["cfg"]) or [0.0])), "usa_0": float((A[-T // 3:] == 0).mean()), "usa_1": float((A[-T // 3:] == 1).mean()), "usa_2": float((A[-T // 3:] == 2).mean())}
    if j == "acrobot":
        u = np.array([e[4] for e in E], bool)
        n, t = np.array([e[3] for e in E], float), np.array([e[0] for e in E])
        ult = n[u & (t >= 2 * T // 3)]
        med = float(np.median(ult)) if len(ult) else float(r["cfg"]["limite"] if isinstance(r["cfg"], dict) else r["cfg"].limite)
        out |= {"trabada": float(med > 130), "mediana": med, "pasos_por_llegada": float(n.sum() / max(u.sum(), 1)), "fallos": float((~u).sum()), "fallos_10000": float((~u[t < 10_000]).sum()),
                "retorno": float(np.mean([e[2] for e in E[-100:]]))}
    return {k: float(v) for k, v in out.items()}


def correr(m: str, bs: list, S, sal) -> None:
    for s in S:
        for b in bs:
            f = sal / m / b / f"s{s}.json"
            if not f.exists():
                D.J.N.XF._guardar(f, una(m, b, s))


def leer(m: str, bs: list, S, sal, parcial: bool) -> None:
    R = {b: {s: json.loads(f.read_text()) for s in S if (f := sal / m / b / f"s{s}.json").exists()} for b in bs}
    if not parcial and any(len(r) < len(S) for r in R.values()):
        raise SystemExit(f"{m}: falta completar la tanda {({b: len(r) for b, r in R.items()})}")
    S = [s for s in S if all(s in r for r in R.values())]
    print(f"\n== {m}, {len(S)} vidas por brazo; {bs[0]} es la base. Entre corchetes, 97.5 %; * excluye el 0; E: lo que falla crece la mitad o más")
    for a0, b in [(bs[0], b) for b in bs[1:]]:
        print(f"-- {b} contra {a0}: {sum(R[b][s] == R[a0][s] for s in S)} vidas idénticas")
        for k in R[b][S[0]]:
            v, w = (np.array([R[q][s].get(k, np.nan) for s in S], float) for q in (a0, b))
            d = (w - v)[np.isfinite(w - v)]
            if len(d) < 3 or not d.any():
                continue
            i = D.J.N.XV.ic(d, 0.975)
            e = k not in MALAS and 0 <= np.nanmin(v) and max(np.nanmax(v), np.nanmax(w)) <= 1 and 1 - np.nanmean(w) >= 1.5 * (1 - np.nanmean(v))
            print(f"   {k:34s} {np.nanmean(v):.5g} a {np.nanmean(w):.5g}  {d.mean():+.4g} [{i[0]:+.4g}, {i[1]:+.4g}]{'*' if i[0] * i[1] > 0 else ''}{' E' if e else ''}")
        for k, mala in (("trabada", lambda r: r["trabada"] > 0), ("alcanza", lambda r: r["alcanza"] >= L.JUEGOS[m.removesuffix("_viento")][0])):
            if k in R[b][S[0]]:
                q = [(mala(R[a0][s]), mala(R[b][s])) for s in S]
                n, peor = sum(x != y for x, y in q), sum(x < y for x, y in q)
                cola = lambda c: sum(comb(n, i) for i in range(c + 1)) / 2 ** n  # noqa: E731
                print(f"   {'trabadas' if k == 'trabada' else 'nunca lo dan por sabido'}: {sum(x for x, _ in q)} a {sum(y for _, y in q)}; salen {n - peor}, entran {peor}; signo, una cola: menos p = {cola(peor):.2g}, más p = {cola(n - peor):.2g}")


def juntos(sal) -> None:
    """«sostiene» en todos los mundos a la vez: la media de las diferencias de cada mundo, todos con el mismo peso."""
    T = {}
    for m in CR["juntos"]["mundos"]:
        q = CR["mundos"][m]
        d = [[json.loads((sal / m / b / f"s{s}.json").read_text())["sostiene"] for s in range(*q["semillas"])] for b in ("sale", "cuna")]
        T[m] = np.array(d[1]) - np.array(d[0])
        print(f"   {m:16s} {T[m].mean():+.3f}   ganan {int((T[m] > 0).sum())}, pierden {int((T[m] < 0).sum())}")
    u = np.mean([d.mean() for d in T.values()])
    e = 2.24 * sum(d.var(ddof=1) / len(d) for d in T.values()) ** 0.5 / len(T)
    print(f"== sostiene, los {len(T)} juntos: {u:+.4f} [{u - e:+.4f}, {u + e:+.4f}]")


if __name__ == "__main__":
    if sys.argv[1] == "juntos":
        juntos(RAIZ / "results" / "cuna2")
        raise SystemExit
    for m_ in sys.argv[2].split(","):
        q = CR.get("mundos", {}).get(m_, {})
        bs_ = sys.argv[3].split(",") if len(sys.argv) > 3 else q["brazos"]
        S_ = range(int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else range(*q["semillas"])
        if sys.argv[1] == "ampliar":                     # la segunda mirada: la tanda y su ampliación juntas
            correr(m_, q["brazos"], range(*q["ampliacion"]), RAIZ / "results" / "cuna2")
            continue
        if sys.argv[1] == "conjunto":
            S_ = [*S_, *range(*q["ampliacion"])]
        sal_ = C.Path(sys.argv[6]) if len(sys.argv) > 6 else RAIZ / "results" / "cuna2"
        correr(m_, bs_, S_, sal_) if sys.argv[1] == "correr" else leer(m_, bs_, S_, sal_, len(sys.argv) > 6)
