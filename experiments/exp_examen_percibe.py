"""El examen que sigue percibiendo (examen_percibe_criterios.json): las vidas de la 0.7.0 y de la 0.6.0, otra vez, con la copia examinada anotando qué líneas se encienden
juntas. La vida tiene que ser la guardada, paso a paso; solo cambian los exámenes.

    BIOELASTIC_NUCLEO=1 python experiments/exp_examen_percibe.py correr|leer
"""
from __future__ import annotations

import json
import sys

import exp_version07 as V  # noqa: I001  primero: prepara el entorno del núcleo antes de NumPy
import numpy as np

CR = json.loads((V.X.RAIZ / "experiments" / "examen_percibe_criterios.json").read_text())
SAL = V.X.RAIZ / "results" / "examen_percibe"
OPUESTOS = ("atrapar mudo", "atrapar espejo mudo")


def sin_examen(r: dict) -> dict:
    """La vida, sin lo que dicen las copias."""
    r = {k: v for k, v in V.EN._limpia(r).items() if k != "sabe_final"}
    return {**r, "fases": [{k: v for k, v in f.items() if k != "sabe"} for f in r["fases"]]}


def vida(m: str, c: str, s: int, K: dict) -> dict:
    r = V.X.vivir_motor(m, c, s, K)
    return json.loads(json.dumps(r))


def correr() -> None:
    for m in CR["mundos"]:
        K = V.criterios(m)
        K["guiones"][m] = {**K["guiones"][m], "examen_anota": True}
        for s in V.semillas(m):
            for c in CR["brazos"]:
                f = SAL / m / c / f"s{s}.json"
                if f.exists():
                    continue
                de_antes, r = json.loads((V.SALIDA / m / c / f"s{s}.json").read_text()), vida(m, c, s, K)
                if sin_examen(r) != sin_examen(de_antes):
                    raise SystemExit(f"{m}, {c}, {s}: la vida cambió. Se detiene")
                V.EN._guardar(f, {"sabe": [x.get("sabe") for x in r["fases"]], "sabe_final": r["sabe_final"]})


def leer() -> None:
    out = {}
    for m in CR["mundos"]:
        S = V.semillas(m)
        J = {c: {s: json.loads((SAL / m / c / f"s{s}.json").read_text()) for s in S} for c in CR["brazos"]}
        A = {c: V.datos(m, c, S) for c in CR["brazos"]}
        lee = {("corregido", c): (lambda s, x, c=c: J[c][s]["sabe_final"][x]["acierto"]) for c in J} | \
              {("siempre", c): (lambda s, x, c=c: A[c][s]["sabe_final"][x]["acierto"]) for c in J}
        print(f"## {m}, {len(S)} pares")
        for x in J["hr"][S[0]]["sabe_final"]:
            v = {k: np.array([g(s, x) for s in S]) for k, g in lee.items()}
            for q in ("siempre", "corregido"):
                d = out[f"{m}: {x}, {q}: juntas contra la 0.6.0"] = V.X.comparar(list(v[q, "hr_todo"]), list(v[q, "hr"]), 1, techo=True)
                print(f"  {x:20s} {q:10s} 0.6.0 {v[q, 'hr'].mean():.3f}  juntas {v[q, 'hr_todo'].mean():.3f}  {d['mejora']:+.3f} [{d['ic'][0]:+.3f}, {d['ic'][1]:+.3f}]"
                      f"  menos de 0.5: {int((v[q, 'hr'] < .5).sum())} y {int((v[q, 'hr_todo'] < .5).sum())}  0.8 o más: {int((v[q, 'hr'] >= .8).sum())} y {int((v[q, 'hr_todo'] >= .8).sum())}")
            for c in J:
                d = out[f"{m}: {x}, {c}: corregido contra el de siempre"] = V.X.comparar(list(v["corregido", c]), list(v["siempre", c]), 1, techo=True)
                print(f"  {x:20s} {c:8s} corregido menos el de siempre {d['mejora']:+.3f} [{d['ic'][0]:+.3f}, {d['ic'][1]:+.3f}]")
        if "espejo" in m:
            for (q, c), g in lee.items():
                n = out[f"{m}: saben los dos opuestos, {q}, {c}"] = sum(all(g(s, x) >= .8 for x in OPUESTOS) for s in S)
                print(f"  saben los dos opuestos, {q}, {c}: {n} de {len(S)}")
        if m == V.VUELVE:
            for c in J:
                y = [float(np.mean([int(i) for i in A[c][s]["fases"][3]["intentos"][:40]])) for s in S]
                for q, e in (("siempre", [A[c][s]["fases"][2]["sabe"] for s in S]), ("corregido", [J[c][s]["sabe"][2] for s in S])):
                    z = [k["atrapar mudo"]["acierto"] for k in e]
                    r = out[f"{m}: examen al cerrar la tercera, {q}, {c}"] = {"media": float(np.mean(z)), "correlacion con volver_40": float(np.corrcoef(z, y)[0, 1])}
                    print(f"  examen de Atrapar al cerrar la tercera, {q}, {c}: {r['media']:.3f}, correlación con volver_40 {r['correlacion con volver_40']:.2f}")
    V.EN._guardar(SAL / "informe.json", out)


if __name__ == "__main__":
    {"correr": correr, "leer": leer}[sys.argv[1]]()
