"""¿Mis actos hacen lo que espero? (ramas.py, actos), sobre la red de la 0.5.0 o la de la 0.6.0. Criterios: experiments/version07_criterios.json, que se corre con exp_version07.py.

    python experiments/exp_actos.py correr <etapa> [mundo,...] | leer <etapa>

Brazos: v05; hr, la 0.5.0 con separa, horizonte y repaso (escalón 1 de conjunta_criterios.json); v06, el paquete de cuatro piezas; y cada una con la pieza, <base>_actos, y con la
pieza y el tanteo, <base>_tantea. cambio_<cual> es atrapar, atrapar con los actos cambiados y otra vez
atrapar; pong_<cual>, lo mismo en Pong; un_eje, cinco actos y dos ejes con uno invertido (diag_actos.py, en Python); las demás vidas y medidas son las de exp_conjunta. `cambios` cuenta cuántas veces en la vida la red cambió qué acto hace cada cosa.
Una vida por archivo, en results/actos/<mundo>/<brazo>/s<semilla>.json; retoma.
"""
from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import con_nucleo  # noqa: E402

if __name__ == "__main__":
    con_nucleo.preparar_entorno()

import exp_conjunta as J  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

N, X = J.N, J.X
F = N.RAIZ / "experiments" / "actos_criterios.json"
C = json.loads(F.read_text()) if F.exists() else {}
SAL, de_antes = N.RAIZ / "results" / "actos", J.brazo
CAMBIO = {"espejo": {"actos": [2, 1, 0]}, "par": {"actos": [1, 0, 2]}, "ciclo": {"actos": [1, 2, 0]}, "muerto": {"actos": [1, 1, 2]}, "doble": {"doble": True}}


def brazo(b: str) -> dict:
    base = b.split("_")[0]
    k = dict(de_antes({"v06": "todo"}.get(base, base)))
    return {**k, "ramas": {**k["ramas"], "actos": True, **({"tantea": True} if b.endswith("_tantea") else {})}} if b != base else k


J.brazo = brazo


def cambio(b: str, juego: str, cual: str, s: int) -> dict:
    K = X.criterios()
    at = {"juego": "atrapar", "racha": 40, "tope": 40000, "quedarse": 10000} if juego == "cambio" else {**K["desafios"]["bajo"], "tope": 40000}
    K["desafios"].update(propio=at, cambiado={**at, "tope": at["tope"] // 2, **CAMBIO[cual]})
    K["guiones"]["cambio"] = {"fases": ["propio", "cambiado", "propio"], "examen": 4000}
    X.CONDICIONES["actos_" + b] = brazo(b)
    r = X.vivir_motor("cambio", "actos_" + b, s, K)
    P = r["fases"]
    prim = [float(np.mean([int(x) for x in p["intentos"][:40]])) for p in P]
    return {"primera_40": prim[0], "cambio_40": prim[1], "cambio_final": float(np.mean([int(x) for x in P[1]["intentos"][-200:]])), "domina_cambio": float(X.hasta_dominar(P[1], K)),
            "volver_40": prim[2], "volver": float(X.hasta_dominar(P[2], K)), **{"sabe_" + k: v["acierto"] for k, v in r["sabe_final"].items()}}


def vida(m: str, b: str, s: int) -> dict:
    """Las medidas, y cuántas veces cambió de actos."""
    if m == "un_eje":
        from diag_actos import un_eje
        return un_eje(s, b)
    from bioelastic.mundo import nucleo
    visto, antes = [], (X.vivir_motor, nucleo.vida)

    def mirar(f):
        def g(*a, **k):
            visto.append(f(*a, **k))
            return visto[-1]
        return g
    X.vivir_motor, nucleo.vida = map(mirar, antes)
    try:
        d = cambio(b, *m.split("_"), s) if m.split("_")[-1] in CAMBIO and m != "familia_espejo" else J.vida(m, b, s)
    finally:
        X.vivir_motor, nucleo.vida = antes
    h = [x[1] for r in visto for x in (r.get("ramas") or ())]
    return {**d, "cambios": h.count("actos"), "tanteos": h.count("tantea")}


def correr(sal: pathlib.Path, mundos: dict, brazos) -> None:
    for m, (a, z) in mundos.items():
        for s in range(a, z):
            for b in brazos:
                f = sal / m / b / f"s{s}.json"
                if not f.exists():
                    N.XF._guardar(f, vida(m, b, s))
        print(m, "completo", flush=True)


def leer(sal: pathlib.Path, mundos: dict, brazos, confianza: float = 0.975) -> dict:
    """Cada brazo con la pieza contra su base."""
    def ic(e):
        return float(stats.t.ppf((1 + confianza) / 2, len(e) - 1) * e.std(ddof=1) / np.sqrt(len(e))) if len(e) > 2 else float("nan")
    out = {}
    for m, (a, z) in mundos.items():
        V = {b: {s: json.loads(f.read_text()) for s in range(a, z) if (f := sal / m / b / f"s{s}.json").exists()} for b in brazos}
        for con, base in [(b, b.split("_")[0]) for b in brazos if "_" in b] + [(b, b.replace("_tantea", "_actos")) for b in brazos if b.endswith("_tantea")]:
            if base not in V:
                continue
            A, B = V[con], V[base]
            S = sorted(set(A) & set(B))
            if len(S) < 3:
                continue
            n, q = (np.array([A[s].get(k, 0) for s in S]) for k in ("cambios", "tanteos"))
            print(f"== {m}, {con} contra {base}: {len(S)} pares de {z - a}; por vida: cambios de actos {n.mean():.2f} (vidas {int((n > 0).sum())}), tanteos {q.mean():.2f} (vidas {int((q > 0).sum())}, máximo {q.max()})")
            n = n + q
            for k in B[S[0]]:
                x, y = (np.array([q[s][k] for s in S], float) for q in (A, B))
                if k in ("cambios", "tanteos") or not np.isfinite(x - y).all():
                    continue
                d, c = x - y, (x - y)[n > 0]
                out[f"{m}/{con} contra {base}/{k}"] = dict(n=len(d), con=x.mean(), base=y.mean(), dif=d.mean(), ic=[d.mean() - ic(d), d.mean() + ic(d)], distintas=int((d != 0).sum()),
                                             con_cambio=dict(n=len(c), dif=c.mean() if len(c) else None, mas=ic(c)))
                print(f"  {k:15s} {x.mean():10.5g} contra {y.mean():10.5g}  {d.mean():+.4g} ±{ic(d):.3g}  distintas {int((d != 0).sum())}"
                      + (f" | con cambio ({len(c)}) {c.mean():+.4g} ±{ic(c):.3g}" if 0 < len(c) < len(d) else ""))
    return out


if __name__ == "__main__":
    M = {m: S[sys.argv[2]] for m, S in C["semillas"].items() if len(sys.argv) < 4 or m in sys.argv[3].split(",")}
    if sys.argv[1] == "correr":
        correr(SAL, M, C["brazos"])
    else:
        if sys.argv[2] == "ampliacion":                    # las dos tandas juntas
            M = {m: (C["semillas"][m]["primera"][0], z) for m, (_, z) in M.items()}
        (SAL / f"informe_{sys.argv[2]}.json").write_text(json.dumps(leer(SAL, M, C["brazos"]), indent=1, default=float))
