"""La red entera, 0.4.0 + recuerdos + soltar + marco, contra la vigente, la 0.4.0 y los recuerdos (experiments/entera_criterios.json; README 6.41).

    exp_entera.py correr mundo|guion [ampliacion]     # con BIOELASTIC_NUCLEO=1; retoma
    exp_entera.py traer <results/recuerdos>           # las vidas compartidas, después de repetir dos por mundo
    exp_entera.py leer mundo|guion
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import diag_transferencia as G
import exp_desafios as X
import exp_recuerdos as Q
import numpy as np

E = json.loads((X.RAIZ / "experiments" / "entera_criterios.json").read_text())
SALIDA = Q.SALIDA = X.RAIZ / "results" / "entera"
CRITERIOS = Q.criterios
VIEJAS = ("v030", "v04", "v04_ctr", "v04_ctr_got")


def criterios(que: str = "") -> tuple[dict, dict]:
    """En las familias, los desafíos de diag_transferencia.py; en los mundos compartidos, los de recuerdos_criterios.json, que llama atrapar al que
    da otro símbolo."""
    C, K = CRITERIOS()
    if que in E["guiones"]:
        K["desafios"].update({**G.MUNDOS, **{k + " mudo": dict(v, mudo=True) for k, v in G.MUNDOS.items()}})
    K["guiones"].update({k: {"fases": v, "examen": 4000} for k, v in E["guiones"].items()})
    COMUN = que in E["compartidos"]["mundos"] and que != "w4" and (SALIDA / que / "entera_comun").exists()          # enmienda 1
    C["condiciones"] = [*VIEJAS, "entera", "entera_got"] + ["entera_comun"] * COMUN
    C["comparaciones"] = [[a, b] for a in ("entera_got", "entera", *["entera_comun"] * COMUN) for b in VIEJAS] + [["entera_got", "entera"]] + [["entera_comun", "entera"]] * COMUN
    return C, K


def semillas(que: str, C: dict) -> list[int]:
    if que not in E["guiones"]:
        return Q.semillas(C, que)
    return [s for t in ("primera", "ampliacion") for s in range(*E["semillas"][t])]


def correr(que: str, tanda: str = "primera", solo: str = "") -> None:
    C, K = criterios(que)
    g = que in E["guiones"]
    S = range(*E["semillas"][tanda]) if g else Q.semillas(C, que)
    conds = E["condiciones_guiones"] if g else E["compartidos"]["corren_aca"]
    conds = solo.split(",") if solo else conds
    if que in K["guiones"]:
        X.SALIDA = SALIDA
        return X.correr(que, conds, S, K)
    for s in S:
        for c in conds:
            f = SALIDA / que / c / f"s{s}.json"
            if not f.exists():
                _guardar(f, Q.vida(que, c, s))


def _guardar(f: Path, d) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    f.with_suffix(".tmp").write_text(json.dumps(d, ensure_ascii=False))
    f.with_suffix(".tmp").replace(f)


def _limpia(r: dict) -> dict:
    return {k: v for k, v in json.loads(json.dumps(r)).items() if k not in ("segundos", "codigo", "pasos_por_segundo", "motor", "cpu_s", "cond")}


def traer(carpeta: str) -> None:
    C, K = criterios()
    for m in E["compartidos"]["mundos"]:
        S = Q.semillas(C, m)
        F = {(c, s): Path(carpeta) / m / c / f"s{s}.json" for c in VIEJAS for s in S}
        if (SALIDA / m / "v04").exists() or not all(f.exists() for f in F.values()):
            continue
        for s in S[:2]:
            r = X.vivir_nucleo(m, "v04_ctr", s, K) if m in K["guiones"] else Q.vida(m, "v04_ctr", s)
            a, b = _limpia(r), _limpia(json.loads(F["v04_ctr", s].read_text()))
            if a != b:
                raise SystemExit(f"{m} {s}: no sale igual acá en {[k for k in b if a.get(k) != b[k]]}")
        for (c, s), f in F.items():
            _guardar(SALIDA / m / c / f"s{s}.json", json.loads(f.read_text()))
        print(m, len(F), "vidas traídas, dos repetidas iguales", flush=True)


def copia_de(r: dict) -> str | None:
    """En el tercer desafío, de qué rama parte la primera vez que decide aprender: el desafío en que se guardó."""
    ini, de = np.cumsum([0] + [q["pasos"] for q in r["fases"]]), []
    for t, q, i in r["ramas"]:              # el reloj de las ramas empieza después del período crítico
        k = int(np.searchsorted(ini, t + 4000, "right") - 1)
        if q.startswith("guarda") and i > len(de):
            de.append(k)
        if q == "borra":
            return None                     # la lista cambió: no se puede decir
        if q == "aprende" and k == 2:
            return r["fases"][de[i]]["nombre"] if 0 <= i < len(de) else None
    return None


def leer(que: str) -> None:
    C, K = criterios(que)
    if que not in E["guiones"]:
        Q.criterios = lambda: (C, K)
        Q.leer(que)
        return
    M, L_ = {}, {}
    for c in E["condiciones_guiones"]:
        L = L_[c] = {s: json.loads(f.read_text()) for s in semillas(que, C) if (f := SALIDA / que / c / f"s{s}.json").exists()}
        dom = {s: [X.hasta_dominar(q, K) for q in r["fases"]] for s, r in L.items()}
        M[c] = {"pasos_los_tres": ({s: float(sum(d)) for s, d in dom.items()}, -1, False),
                "pasos_el_tercero": ({s: float(d[2]) for s, d in dom.items()}, -1, False),
                "p100_el_tercero": ({s: float(np.mean(([int(i) for i in r["fases"][2]["intentos"]] + [1] * 100)[:100])) for s, r in L.items()}, 1, True),
                "sabe_al_final": ({s: float(np.mean([v["acierto"] for v in r["sabe_final"].values()])) for s, r in L.items()}, 1, True),
                "gasto_de_aprender": ({s: float(sum(q["energia_aprender"] for q in r["fases"])) for s, r in L.items()}, -1, False)}
    S = sorted(set.intersection(*(set(L) for L in L_.values())))
    out = {"n": len(S), "domina": {c: np.round([np.mean([L[s]["fases"][i]["domina"] for s in S]) for i in range(3)], 3).tolist() for c, L in L_.items()}}
    print(que, out)
    for a, b in [*([a, b] for a in ("entera_got", "entera") for b in VIEJAS), ["entera_got", "entera"], ["entera", "v04_ctr_soltar"],
                 ["v04_ctr_soltar", "v04_ctr"], ["entera", "entera_comun"]]:
        o = out[f"{a} contra {b}"] = {}
        print("##", a, "contra", b)
        for k, (x, signo, prop) in M[a].items():
            v = o[k] = X.comparar([x[s] for s in S], [M[b][k][0][s] for s in S], signo, techo=prop)
            print(f"  {k:20s} {v['pieza']:.4g} contra {v['default']:.4g}  mejora {v['mejora']:.4g} [{v['ic'][0]:.4g}, {v['ic'][1]:.4g}] {v['estado']}")
    for c in ("v04_ctr", "v04_ctr_soltar", "entera", "entera_got", "entera_comun"):
        P = collections.defaultdict(list)
        for s in S:
            P[copia_de(L_[c][s])].append(M[c]["pasos_el_tercero"][0][s])
        out[f"copia de, {c}"] = {str(k): [len(v), float(np.mean(v)), float(np.std(v))] for k, v in P.items()}
        print("copia de,", c, {k: (len(v), round(float(np.mean(v)))) for k, v in P.items()})
    _guardar(SALIDA / f"informe_{que}.json", out)


if __name__ == "__main__":
    {"correr": correr, "traer": traer, "leer": leer}[sys.argv[1]](*sys.argv[2:])
