"""El examen, los mapas de cada rama y no aprender del final de un intento, juntos, sobre version07 (experiments/examen_mapa_criterios.json).

    BIOELASTIC_NUCLEO=1 python experiments/exp_examen_mapa.py correr|leer w4|mundo,...

Una vida por archivo, en results/examen_mapa/<mundo>/<brazo>/; retoma. Solo se lee la tanda completa. En los mundos de semillas compartidas, base y
Q son las vidas de exp_examen_sabe.py (agent/memoria07b): ahí se corren solo los brazos nuevos.
"""
from __future__ import annotations

import json
import sys

import diag_cuerpo as C  # noqa: I001  primero: prepara el entorno del núcleo antes de NumPy
import diag_memoria as D
import exp_version07 as V
import numpy as np

RAIZ = D.J.N.RAIZ
CR = json.loads((RAIZ / "experiments" / "examen_mapa_criterios.json").read_text())
SAL = RAIZ / "results" / "examen_mapa"
OTRA = RAIZ.parent / "memoria07b" / "results" / "examen_sabe"                 # las vidas de base y de Q (QELD) en las semillas compartidas
B = {"base": "cu_base", "Q": "cu_Q", **CR["brazos_nuevos"]}
D.brazo = D.J.brazo = V.A.brazo = V.A.J.brazo = lambda b: dict(V.X.CONDICIONES[B.get(b, b)])
VUELTAS = (*C.PROPIOS, "cambio_espejo", "cambio_ciclo", "cambio_par", "elegir")


def semillas(m: str) -> list[int]:
    return list(range(*(CR["propias"].get(m) or CR["compartidas"][m])["semillas"]))


def propios(m: str) -> list[str]:
    """Los brazos que se corren acá."""
    de_alla = [] if m in CR["propias"] else [b for b in ("base", "Q") if len(datos_de_alla(m, b, semillas(m))) == len(semillas(m))]
    return [b for b in [*CR["primero"], *CR["despues"].get(m, [])] if b not in de_alla]


def datos_de_alla(m: str, b: str, S: list[int]) -> dict:
    """base y Q (QELD) de la otra confirmación."""
    if m == "elegir":
        f = OTRA / m / {"base": "sabe_base.jsonl", "Q": "sabe_QELD.jsonl"}[b]
        R = {r["semilla"]: r["R"] for r in map(json.loads, f.read_text().splitlines())} if f.exists() else {}
        return {s: R[s] for s in S if s in R}
    d = OTRA / m / {"base": "base", "Q": "QELD"}[b]
    return {s: json.loads(f.read_text()) for s in S if (f := d / f"s{s}.json").exists()}


def una(m: str, b: str, s: int) -> dict:
    if m not in ("acrobot", "montana", "montana_lenta"):
        return D.vida(m, b, s)
    from bioelastic.mundo import nucleo                                      # igual que exp_examen_sabe.py: el paso en que llega por primera vez
    visto, de_siempre = [], nucleo.vida

    def mira(*a, **k):
        visto.append(de_siempre(*a, **k))
        return visto[-1]
    nucleo.vida = mira
    try:
        out = D.vida(m, b, s)
    finally:
        nucleo.vida = de_siempre
    return {**out, "primera": float(next((e[1] for e in visto[0]["episodios"] if e[4]), visto[0]["pasos"]))}


def correr(m: str) -> None:
    S = semillas(m)
    if m in VUELTAS:
        C.correr(m, S, [B[b] for b in propios(m)], SAL)
        return
    for s in S:
        for b in propios(m):
            f = SAL / m / B[b] / f"s{s}.json"
            if not f.exists():
                D.J.N.XF._guardar(f, una(m, b, s))


def datos(m: str, b: str, S: list[int]) -> dict:
    if b not in propios(m):
        return datos_de_alla(m, b, S)
    if m == "elegir":
        return V.datos(m, B[b], S, SAL)
    return {s: json.loads(f.read_text()) for s in S if (f := SAL / m / B[b] / f"s{s}.json").exists()}


def tabla(m: str, R: dict) -> dict:
    """medida: {brazo: valores por semilla}."""
    S = sorted(next(iter(R.values())))
    if m in VUELTAS:
        Q = {b: C.medidas(m, r) for b, r in R.items()}
        return {k: {b: np.array([Q[b][k][0][s] for s in S], float) for b in R} for k in Q["base"]}
    return {k: {b: np.array([r[s][k] for s in S], float) for b, r in R.items()} for k in R["base"][S[0]]}


def leer(m: str) -> None:
    S = semillas(m)
    bs = [b for b in B if b in propios(m) or (m in CR["compartidas"] and b in ("base", "Q") and len(datos_de_alla(m, b, S)) == len(S))]
    R = {b: datos(m, b, S) for b in bs}
    if any(len(r) < len(S) for r in R.values()):
        raise SystemExit(f"{m}: falta completar la tanda {({b: len(r) for b, r in R.items()})}")
    T = tabla(m, R)
    print(f"\n== {m}, {len(S)} vidas por brazo. Entre corchetes, 97.5 %; * lo excluye el 0, ** también al {CR['nivel_ganancia']:.1%}. En una proporción, E: la parte que falla crece la mitad o más")
    for b in [x for x in CR["brazos_nuevos"] if x in bs]:
        for a in bs[:bs.index(b)]:
            n = sum(all(np.array_equal(T[k][b][i], T[k][a][i], equal_nan=True) for k in T) for i in range(len(S)))
            print(f"-- {b} contra {a}: {n} vidas con todas las medidas iguales")
            for k, v in T.items():
                x = v[b] - v[a]
                x = x[np.isfinite(x)]
                if len(x) < 3 or not x.any():
                    continue
                i, g, u, w = D.J.N.XV.ic(x, 0.975), D.J.N.XV.ic(x, CR['nivel_ganancia']), np.nanmean(v[a]), np.nanmean(v[b])
                e = 0 <= min(v[a].min(), v[b].min()) and max(v[a].max(), v[b].max()) <= 1 and 1 - w >= 1.5 * (1 - u)
                print(f"   {k:48s} {u:.5g} a {w:.5g}  {x.mean():+.4g} [{i[0]:+.4g}, {i[1]:+.4g}]{'*' if i[0] * i[1] > 0 else ''}{'*' if g[0] * g[1] > 0 else ''}{' E' if e else ''}")
    peor = lambda x, k: np.nanpercentile(x, 90 if any(q in k for q in ("domina", "pasos")) else 10)  # noqa: E731
    print("   décimo peor", {k: {b: round(float(peor(v[b], k)), 3) for b in bs} for k, v in T.items() if k in CR["decimo_peor"]})
    if m == "acrobot":
        print("   trabadas", {b: int((T["retorno"][b] < -130).sum()) for b in bs})
    if "llega" in T:
        print("   no lo dominan", {b: int((T["llega"][b] < 1).sum()) for b in bs})


def w4(correr_: bool) -> None:
    """QMS: sus piezas del mapa no actúan en W4, así que cada vida tiene que ser la del examen ya confirmado. QMSA: sus propias vidas, contra base."""
    def lee(b, s):
        f = SAL / "w4" / B[b] / f"s{s}.json"
        if correr_ and not f.exists():
            D.J.N.XF._guardar(f, D.vida("w4", b, s))
        return json.loads(f.read_text())
    otra = lambda b, s: json.loads((OTRA / "w4" / b / f"s{s}.json").read_text())  # noqa: E731
    mal = [s for s in range(*CR["w4"]["semillas"]) if lee("QMS", s) != otra("QELD", s)]
    print("w4, QMS:", "vidas idénticas a las del examen confirmado" if not mal else f"{len(mal)} DISTINTAS: {mal[:10]}. Se detiene", flush=True)
    if mal:
        raise SystemExit(1)
    for q in ("QMSA", "QMSAVC"):
        S = list(range(*CR["w4"][q]["semillas"]))
        a_, b_ = {s: otra("base", s) for s in S}, {s: lee(q, s) for s in S}
        if correr_:
            continue
        print(f"w4, {q} contra base, {len(S)} pares, 97.5 %")
        for k in a_[S[0]]:
            a, b = (np.array([R[s][k] for s in S], float) for R in (a_, b_))
            d = (b - a)[np.isfinite(b - a)]
            i = D.J.N.XV.ic(d, 0.975)
            print(f"   {k:30s} base {np.nanmean(a):.5g}  {q} {np.nanmean(b):.5g}  {d.mean():+.4g} [{i[0]:+.4g}, {i[1]:+.4g}]")


if __name__ == "__main__":
    for m_ in sys.argv[2].split(","):
        if m_ == "w4":
            w4(sys.argv[1] == "correr")
        else:
            (correr if sys.argv[1] == "correr" else leer)(m_)
