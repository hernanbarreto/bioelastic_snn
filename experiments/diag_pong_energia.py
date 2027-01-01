"""Por qué más vidas de Pong terminan en deuda cuando la dificultad sube (pong_energia_criterios.json, registro 6.48).

    BIOELASTIC_NUCLEO=1 python experiments/diag_pong_energia.py correr carpeta 0.7.0,0.8.0,sin_llena,...
    python experiments/diag_pong_energia.py leer [carpeta]      sin carpeta: lo que quedó en results/version08/pong_energia.json

sin_X: la 0.8.0 sin esa pieza del examen; sin_reparte_sabe, sin repartir el azar. `pobre` y `siempre` (examinarse en deuda) no están en el código: sus vidas se
corrieron con una copia y acá queda lo que dieron.
"""
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
GUARDADO = RAIZ / "results" / "version08" / "pong_energia.json"
SEMILLAS, RAMPA = range(518750, 518950), 50_000
MODOS = ("aprende", "se examina", "en reposo con azar", "en reposo sin azar", "practica", "a prueba")


def correr(sal: Path, conds: list[str]) -> None:
    os.environ["BIOELASTIC_MODOS"] = "1"
    import mundos as M
    from bioelastic.mundo import cerebro, nucleo
    from bioelastic.mundo.pong import ConfigPong
    entero = dict(cerebro.EXAMEN)
    for c in conds:
        kw = dict(M.cerebro("0.7.0" if c == "0.7.0" else "0.8.0", "pong"))
        cerebro.EXAMEN.clear()
        cerebro.EXAMEN.update(entero)
        if c == "sin_reparte_sabe":
            kw["reparte_sabe"] = False
        elif c.startswith("sin_"):
            cerebro.EXAMEN[c[4:]] = False
        (sal / c).mkdir(parents=True, exist_ok=True)
        for s in SEMILLAS:
            f = sal / c / f"s{s}.json"
            if f.exists():
                continue
            r = nucleo.vida("pong", s, 150_000, cerebro=kw, cfg=replace(ConfigPong(), evolucion_desde=RAMPA), serie=1000)
            fijo = [e for e in r["eventos"] if e[0] <= RAMPA]
            q = M.dominio([e[1] == 1 for e in fijo], [e[0] for e in fijo], RAMPA, 60)
            f.write_text(json.dumps({"E": r["E_final"], "nivel": r["nivel_final"], "sostiene": q["sostiene"], "serie": r["serie"],
                                     "modos": [np.bincount(x, minlength=6).tolist() for x in np.array(r["modos"]).reshape(150, -1)]}))


def resumir(r: dict) -> dict:
    """Golpes, errores y energía de cada ventana de 1 000 pasos; cae: la primera de la rampa por debajo de −1."""
    S = np.array(r["serie"], float)
    R, m = S[S[:, 0] > RAMPA], np.array(r["modos"])[S[:, 0] > RAMPA]
    k = next((i for i, e in enumerate(R[:, 4]) if e < -1), None)
    return {"E": r["E"], "acierto_en_la_rampa": R[:, 1].sum() / R[:, 1:3].sum(), "nivel": r["nivel"], "sostiene": r["sostiene"], "cae": k is not None,
            "sale": None if k is None else bool((R[k:, 4] >= 0).any()), "se_examina_despues": None if k is None else bool(m[k:, 1].any()),
            "modos_al_caer": None if k is None else m[max(0, k - 5):k + 1].sum(0).tolist()}


def leer(T: dict) -> None:
    from scipy import stats
    for c, V in T.items():
        v = list(V.values())
        al = np.sum([x["modos_al_caer"] for x in v if x["cae"]], 0)
        print(f"\n{c}, {len(v)} vidas: energía {np.mean([x['E'] for x in v]):.2f}; bajo −5, {sum(x['E'] < -5 for x in v)}; bajo −20, {sum(x['E'] < -20 for x in v)}; "
              f"acierto en la rampa {np.mean([x['acierto_en_la_rampa'] for x in v]):.4f}; caen {sum(x['cae'] for x in v)}, salen {sum(bool(x['sale']) for x in v)}, "
              f"se examinan después {sum(bool(x['se_examina_despues']) for x in v)}; al caer " + ", ".join(f"{n} {100 * a / al.sum():.1f} %" for n, a in zip(MODOS, al) if a))
        for o in ("0.7.0", "0.8.0"):
            if o != c:
                for k in ("E", "acierto_en_la_rampa", "nivel", "sostiene"):
                    x = np.array([V[s][k] - T[o][s][k] for s in V], float)
                    h = stats.t.ppf(0.9875, len(x) - 1) * x.std(ddof=1) / len(x) ** 0.5
                    print(f"   menos la {o}, {k:20s} {x.mean():+.4f} [{x.mean() - h:+.4f}, {x.mean() + h:+.4f}]")


if __name__ == "__main__":
    if sys.argv[1] == "correr":
        correr(Path(sys.argv[2]), sys.argv[3].split(","))
    elif len(sys.argv) > 2:
        d = Path(sys.argv[2])
        T = {c.name: {f.stem[1:]: resumir(json.loads(f.read_text())) for f in sorted(c.glob("s*.json"))} for c in sorted(d.iterdir())}
        GUARDADO.write_text(json.dumps(T, default=float))
        leer(T)
    else:
        leer(json.loads(GUARDADO.read_text()))
