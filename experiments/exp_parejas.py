"""Qué actos se oponen: dicho por el cuerpo, aprendido de lo que hacen, o mal dicho (parejas.py; registro 6.44).

    exp_parejas.py correr|leer mundo[,mundo] a b [base]        base: hr, hr_actos (guiones, permutados y juegos sueltos) o hr_nunca (elegir)
    exp_parejas.py dos correr|leer a b [base]                  buscar.py, cinco actos y dos ejes: 30 000 pasos y después 6 000 en otras líneas (en el núcleo)

Brazos: <base>, dado; <base>_apr, aprendido; <base>_mal, uno de los dos pares equivocados de tres actos, (0, 1) con semilla par y (1, 2) con impar;
<base>_cor y <base>_cormal, dado bien y dado mal pero corregible con lo que hacen los actos. Diseño: no decide nada.
"""
from __future__ import annotations

import collections
import json
import sys

import exp_ejes as J
import exp_version07 as V
import numpy as np

from bioelastic.mundo import buscar as B
from bioelastic.mundo import nucleo as N

SAL, X = V.X.RAIZ / "results" / "parejas", V.X
_datos, _medidas = V.datos, V.medidas


def datos(m, c, S, sal=SAL):
    return {s: r for s in S for r in [_datos(m, c + str(s % 2) if c.endswith("mal") else c, [s], sal).get(s)] if r}


def medidas(m, D):
    out = _medidas(m, D)
    if m.startswith("familia"):                 # lo que sabe al final de cada juego, y si lo recuerda
        out.update({f"sabe_al_final, {n}": ({s: r["sabe_final"][n]["acierto"] for s, r in D.items()}, 1, True) for n in next(iter(D.values()))["sabe_final"]})
        out.update({f"primeros 40, {f['nombre']}": ({s: float(np.mean([int(x) for x in r["fases"][i]["intentos"][:40]])) if "intentos" in r["fases"][i] else float(np.mean(r["fases"][i]["primeros"][:40]))
                                                     for s, r in D.items()}, 1, True) for i, f in enumerate(next(iter(D.values()))["fases"])})
    return out


# dos ejes: el par correcto es (1, 2) y (3, 4); mal dados, los dos repartos que cruzan los ejes, uno con semilla par y otro con impar
MAL = (((1, 3), (2, 4)), ((1, 4), (2, 3)))


def leer_dos(f) -> dict:
    return {(r["c"], r["semilla"]): r for r in map(json.loads, f.read_text().splitlines())} if f.exists() else {}


def medidas_dos(D: dict) -> dict:
    M = {"primeros 1000 intentos": lambda r: r["pasado"][:1000], "final de los 30 000 pasos": lambda r: r["pasado"][-400:], "al llegar, 200": lambda r: r["llega"][:200],
         "recién nacida, 200": lambda r: r["nueva"][:200], "al llegar, final": lambda r: r["llega"][-200:]}
    out = {n: ({s: float(np.mean(m(r))) for s, r in D.items()}, 1, True) for n, m in M.items()}
    out["ventaja al llegar"] = ({s: out["al llegar, 200"][0][s] - out["recién nacida, 200"][0][s] for s in D}, 1, False)
    return out


def dos(que: str, S, base: str = "hr", brazos=("", "_apr", "_mal", "_cor", "_cormal"), f=SAL / "dos.jsonl") -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    R = leer_dos(f)
    if que == "correr":
        for s in S:
            for c in brazos:
                if (base + c, s) in R:
                    continue
                X.CONDICIONES["_dos"] = {**X.CONDICIONES[base], "marco_ejes": MAL[s % 2] if c.endswith("mal") else None if c == "_apr" else B.Interfaz.OPUESTOS,
                                        "marco_aprende": c in ("_apr", "_cor", "_cormal")}
                k = X.CONDICIONES["_dos"]
                r = N.vida("buscar", s, 36000, cerebro=k, cfg=B.ConfigBuscar(semilla=s + 100000, luego=(30000, 44, s + 200000)))
                n = N.vida("buscar", s, 6000, cerebro=k, cfg=B.ConfigBuscar(desde=44, semilla=s + 200000))
                pasado, llega, nace = ([int(e[2] > 0) for e in q["episodios"] if x < e[1] <= y] for q, x, y in ((r, 0, 30000), (r, 30000, 36000), (n, 0, 6000)))
                ejes = r.get("parejas") or [list(e) for e in k["marco_ejes"]]
                with f.open("a") as h:
                    h.write(json.dumps({"c": base + c, "semilla": s, "ejes": ejes, "pasado": pasado, "llega": llega, "nueva": nace}) + "\n")
        return
    D = {c: {s: R[base + c, s] for s in S} for c in brazos}
    for c in brazos:
        print(f"## dos ejes, {base + c}, parejas al final:", dict(collections.Counter(str(sorted(map(sorted, r["ejes"]))) for r in D[c].values())))
    print("## dado bien y corregible contra dado, vidas idénticas:", sum(all(D["_cor"][s][k] == D[""][s][k] for k in ("pasado", "llega", "nueva")) for s in S), "de", len(S))
    M = {c: medidas_dos(v) for c, v in D.items()}
    for a, b in (("_apr", ""), ("_mal", ""), ("_cormal", ""), ("_cormal", "_mal"), ("_cormal", "_apr")):
        for n, (x, _, techo) in M[a].items():
            y = M[b][n][0]
            r = X.comparar([x[s] for s in S], [y[s] for s in S], 1, techo=techo)
            print(f"  {n}: {base + a} contra {base + b}  {r['pieza']:.4f} contra {r['default']:.4f}  {r['mejora']:+.4f} {[round(float(z), 4) for z in r['ic']]} {r['estado']}")


V.datos, V.medidas = datos, medidas
if __name__ == "__main__" and sys.argv[1] == "dos":
    dos(sys.argv[2], range(int(sys.argv[3]), int(sys.argv[4])), *sys.argv[5:6])
elif __name__ == "__main__":
    base = sys.argv[5] if len(sys.argv) > 5 else "hr"
    S = list(range(int(sys.argv[3]), int(sys.argv[4])))
    for m in sys.argv[2].split(","):
        if sys.argv[1] == "correr":
            V.correr(m, S, [base, base + "_apr"] + [base + "_cor"] * (m != "w4"), SAL)          # en W4 el cuerpo no dice nada: _cor es _apr
            if m != "w4":
                for i in (0, 1):
                    V.correr(m, [s for s in S if s % 2 == i], [f"{base}_mal{i}", f"{base}_cormal{i}"], SAL)
        else:
            Q = [base, base + "_apr"] + ([f"{base}_{x}" for x in ("mal", "cor", "cormal")] if m != "w4" else [])
            V.leer(m, S, Q, [(b, base) for b in Q[1:]] + ([(Q[4], Q[2]), (Q[4], Q[1])] if len(Q) > 2 else []), SAL)
