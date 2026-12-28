"""La 0.4.0 con recuerdos contra la red vigente y contra la 0.4.0 sola (experiments/recuerdos_criterios.json; bioelastic/mundo/ramas.py).

    python experiments/exp_recuerdos.py correr mundo      # lo que falta, por semilla; retoma. Con BIOELASTIC_NUCLEO=1
    python experiments/exp_recuerdos.py leer mundo        # solo con la tanda completa; escribe results/recuerdos/informe_<mundo>.json
"""
from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("PRUEBA", "sus")            # los juegos, con los pasos y las medidas de version04.py
import exp_desafios as X
import exp_forma as F
import exp_ver as V
import numpy as np

TANDA = os.environ.get("RECUERDOS", "recuerdos")            # maximo: la red entera que practica mientras mejore
CRIT = X.RAIZ / "experiments" / f"{TANDA}_criterios.json"
SALIDA = X.RAIZ / "results" / TANDA
JUEGOS = ("carro", "atrapar", "acrobot", "montana")
VISTA = ("calle", "espejo", "quietud", "quietud_carro")


def criterios() -> tuple[dict, dict]:
    C, K = json.loads(CRIT.read_text()), X.criterios()
    K["desafios"] = {**K["desafios"], **C["desafios"]}
    K["guiones"] = {**K["guiones"], **C["guiones"]}
    for g in K["guiones"].values():
        g.pop("fotos", None)
    return C, K


def condiciones(C: dict, mundo: str) -> list[str]:
    return [c for c in C["condiciones"] if mundo in C.get("mundos_de", {}).get(c, C["semillas"])]


def semillas(C: dict, mundo: str) -> list[int]:
    return [s for t in C["tandas"][mundo] for s in range(*C["semillas"][mundo][t])]


def vida(mundo: str, c: str, s: int) -> dict:
    if mundo in JUEGOS:
        import juegos_capas as J
        return {k: float(v) for k, v in J.una(mundo, X.con_cuerpo(X.CONDICIONES[c], mundo), s).items()}
    return F.vida(mundo, c, s)


def correr(mundo: str) -> None:
    C, K = criterios()
    if mundo in K["guiones"]:
        X.SALIDA = SALIDA
        return X.correr(mundo, condiciones(C, mundo), semillas(C, mundo), K)
    for s in semillas(C, mundo):
        for c in condiciones(C, mundo):
            f = SALIDA / mundo / c / f"s{s}.json"
            if not f.exists():
                f.parent.mkdir(parents=True, exist_ok=True)
                f.with_suffix(".tmp").write_text(json.dumps(vida(mundo, c, s)))
                f.with_suffix(".tmp").rename(f)


def balance(r: dict, K: dict) -> dict[str, tuple[float, int, bool]]:
    """La vida entera de la secuencia, en el orden en que decide: medida, signo y si es una proporción."""
    G = r["fases"]
    I = "".join(q["intentos"] for q in G)
    return {"pasos_hasta_dominar_las_cinco": (sum(X.hasta_dominar(q, K) for q in G[:5]), -1, False),
            "acierto_en_la_vida": (I.count("1") / len(I), 1, True),
            "sabe_al_final": (float(np.mean([v["acierto"] for v in r["sabe_final"].values()])), 1, True),
            "gasto_de_aprender": (sum(q["energia_aprender"] for q in G), -1, False),
            "acierto_en_las_visitas": (float(np.mean([q["acierto"] for q in G[5:]])), 1, True)}


def primera_pelota(r: dict) -> float:
    """En las visitas de CartPole a Pong bajo, qué parte pierde la primera pelota."""
    G = r["fases"]
    v = [q["intentos"][0] == "0" for p, q in zip(G[4:], G[5:]) if (p["nombre"], q["nombre"]) == ("carro", "bajo") and q["intentos"]]
    return float(np.mean(v)) if v else float("nan")


def medidas(mundo: str, L: dict, K: dict) -> dict[str, tuple]:
    if mundo in JUEGOS:
        return {k: ({s: r[k] for s, r in L.items()}, -1 if k == "gasto" else 1, False) for k in ("final", "media", "gasto")}
    out = {}
    if mundo == "secuencia":
        B = {s: balance(r, K) for s, r in L.items()}
        out = {k: ({s: float(b[k][0]) for s, b in B.items()}, signo, prop) for k, (_, signo, prop) in next(iter(B.values())).items()}
    return {**out, **V.medidas(mundo, L, K)}


def leer(mundo: str) -> dict:
    C, K = criterios()
    S, M, out = semillas(C, mundo), {}, {}
    for c in condiciones(C, mundo):
        L = {s: json.loads(f.read_text()) for s in S if (f := SALIDA / mundo / c / f"s{s}.json").exists()}
        if len(L) < len(S):
            sys.exit(f"{mundo}, {c}: {len(L)} de {len(S)}. La tanda no está completa, no se mira")
        M[c] = medidas(mundo, L, K)
        if mundo == "secuencia":
            out.setdefault("pierde_cartpole", {})[c] = float(np.mean([X.fase(r, "alto")["sabe"]["carro"]["acierto"] < 0.5 for r in L.values()]))
            out.setdefault("primera_pelota", {})[c] = float(np.nanmean([primera_pelota(r) for r in L.values()]))
        if mundo in VISTA and X.CONDICIONES[c].get("ramas"):
            out.setdefault("cambios_por_la_vista", {})[c] = float(np.mean([V.por_la_vista(r, 1) for r in L.values()]))
    for a, b in C["comparaciones"]:
        if a not in M or b not in M:
            continue
        o = out[f"{a} contra {b}"] = {}
        for k, (x, signo, prop) in M[a].items():
            y = M[b][k][0]
            T = [s for s in S if np.isfinite(x[s]) and np.isfinite(y[s])]
            if len(T) > 1:
                o[k] = X.comparar([x[s] for s in T], [y[s] for s in T], signo, techo=prop)
    SALIDA.mkdir(parents=True, exist_ok=True)
    (SALIDA / f"informe_{mundo}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for t, q in out.items():
        print("##", t)
        for k, v in q.items():
            print(f"  {k:32s}", v if not isinstance(v, dict) else
                  f"n{v['n']} {v['pieza']:.4g} contra {v['default']:.4g}  mejora {v['mejora']:.4g} [{v['ic'][0]:.4g}, {v['ic'][1]:.4g}] {v['estado']}")
    return out


if __name__ == "__main__":
    {"correr": correr, "leer": leer}[sys.argv[1]](*sys.argv[2:])
