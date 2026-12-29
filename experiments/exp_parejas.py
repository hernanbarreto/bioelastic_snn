"""Qué actos se oponen: dicho por el cuerpo, aprendido de lo que hacen, o mal dicho (parejas.py; registro 6.44).

    exp_parejas.py correr|leer mundo[,mundo] a b [base]        base: hr, hr_actos (guiones, permutados y juegos sueltos) o hr_nunca (elegir)
    exp_parejas.py dos correr|leer a b                         buscar.py, cinco actos y dos ejes: 30 000 pasos y después 6 000 en otras líneas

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
from bioelastic.mundo import pong as PG
from bioelastic.mundo.juegos import AgenteCerebro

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


def dos(que: str, S) -> None:
    f = SAL / "dos.jsonl"
    f.parent.mkdir(parents=True, exist_ok=True)
    R = {(r["c"], r["semilla"]): r for r in map(json.loads, f.read_text().splitlines())} if f.exists() else {}
    B_ = ("hr", "hr_apr", "hr_mal", "hr_cor", "hr_cormal")
    if que == "correr":
        for s in S:
            for c in B_:
                if (c, s) in R:
                    continue
                k = {**X.CONDICIONES["hr"], "marco_ejes": MAL[s % 2] if c.endswith("mal") else None if c == "hr_apr" else B.Interfaz.OPUESTOS, "marco_aprende": c in ("hr_apr", "hr_cor", "hr_cormal")}
                PG.VERSIONES["_dos"] = k
                sabe, nueva = AgenteCerebro(B.Interfaz, s, "_dos"), AgenteCerebro(B.Interfaz, s, "_dos")
                pasado, E = J.fase(sabe, 0.5, s + 100000, 0, 30000)
                ejes = [list(e) for e in sabe.red.ejes.ejes if e != (0, 0)]
                llega, nace = J.fase(sabe, E, s + 200000, 44, 6000)[0], J.fase(nueva, 0.5, s + 200000, 44, 6000)[0]
                with f.open("a") as h:
                    h.write(json.dumps({"c": c, "semilla": s, "ejes": ejes, "pasado": pasado, "llega": llega, "nueva": nace}) + "\n")
        return
    print("## dos ejes, parejas halladas:", collections.Counter(str(sorted(map(sorted, R["hr_apr", s]["ejes"]))) for s in S))
    M = {"primeros 1000 intentos": lambda r: r["pasado"][:1000], "final de los 30 000 pasos": lambda r: r["pasado"][-400:], "al llegar, 200": lambda r: r["llega"][:200],
         "recién nacida, 200": lambda r: r["nueva"][:200], "al llegar, final": lambda r: r["llega"][-200:]}
    v = {c: {n: [float(np.mean(m(R[c, s]))) for s in S] for n, m in M.items()} for c in B_}
    for c in B_:
        v[c]["ventaja al llegar"] = [a - b for a, b in zip(v[c]["al llegar, 200"], v[c]["recién nacida, 200"])]
    print("## dos ejes, dado mal y corregible, parejas al final:", collections.Counter(str(sorted(map(sorted, R["hr_cormal", s]["ejes"]))) for s in S))
    print("## dado bien y corregible contra dado, vidas idénticas:", sum(all(R["hr_cor", s][k] == R["hr", s][k] for k in ("pasado", "llega", "nueva")) for s in S), "de", len(S))
    for a, b in (("hr_apr", "hr"), ("hr_mal", "hr"), ("hr_cor", "hr"), ("hr_cormal", "hr"), ("hr_cormal", "hr_mal"), ("hr_cormal", "hr_apr")):
        for n in v[a]:
            r = X.comparar(v[a][n], v[b][n], 1, techo=n != "ventaja al llegar")
            print(f"  {n}: {a} contra {b}  {np.mean(v[a][n]):.4f} contra {np.mean(v[b][n]):.4f}  {np.subtract(v[a][n], v[b][n]).mean():+.4f} {[round(x, 4) for x in r['ic']]} {r.get('veredicto', r.get('estado', ''))}")


V.datos, V.medidas = datos, medidas
if __name__ == "__main__" and sys.argv[1] == "dos":
    dos(sys.argv[2], range(int(sys.argv[3]), int(sys.argv[4])))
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
