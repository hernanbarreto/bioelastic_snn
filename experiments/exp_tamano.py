"""La curva de tamaño: ¿con más neuronas aprende más rápido sin tocar ningún número? (experiments/tamano_criterios.json)

La red vigente entera, cambiando solo cuántas ocultas tiene. Vidas ya leídas de la 0.7.0, las mismas para todos los tamaños. En los juegos donde las ocultas trabajan.
«a precio parejo»: cada disparo y cada sinapsis cuestan menos en la red grande, en la proporción en que tiene más. Es el único número que se toca, y se informa aparte.

    python experiments/exp_tamano.py piloto | correr | leer
"""
from __future__ import annotations

import json
import sys
import time

import exp_version07 as V  # noqa: I001  primero: prepara el entorno del núcleo antes de NumPy
import numpy as np

from exp_bateria import _criterios, metricas_vida

X, J, L = V.X, V.A.J, V.L
F = X.RAIZ / "experiments" / "tamano_criterios.json"
SAL = X.RAIZ / "results" / "tamano"
TAM = {"16-16": (16, 16), "32-32": (32, 32), "64-64": (64, 64), "128-128": (128, 128), "64": (64,), "128": (128,), "256-256": (256, 256), "512-512": (512, 512), "32-32-32": (32, 32, 32), "96": (96,)}
PRIMERA = ["16-16", "32-32", "64-64", "128-128", "64", "128", "32-32-32", "96", "64-64 a precio parejo", "128-128 a precio parejo"]
GRANDES = ["256-256", "256-256 a precio parejo", "128-128 a precio parejo, 9 modos", "256-256 a precio parejo, 9 modos", "256-256 a precio parejo, 32 modos"]      # enmienda 1
VISTAZO = ["512-512 a precio parejo", "512-512 a precio parejo, 9 modos", "512-512"]
BRAZOS = [*PRIMERA, *GRANDES, *VISTAZO]
JUEGOS = {"carro": 141400, "acrobot": 141600, "montana": 142000, "breakout": 140300}      # la primera semilla de las ya leídas


def una(m: str, b: str, s: int) -> dict:
    from bioelastic.mundo import nucleo
    n = TAM[b.split()[0]]
    k = {**X.con_cuerpo(dict(X.CONDICIONES["hr_todo"]), m), "ocultas": n} if m != "breakout" else {"ocultas": n}
    if "modos" in b:
        k["modos_tope"] = int(b.split(", ")[1].split()[0])
    visto, antes = {}, nucleo.vida

    def vida(*a, **q):
        if "parejo" in b:
            f = 64 / sum(n)
            c = q.get("cfg") or nucleo._mundo(m)[0]()
            q["cfg"] = type(c)(**{**c.__dict__, "por_spike": c.por_spike * f, "por_sinapsis": c.por_sinapsis * f * f})
            q["cerebro"] = {**q["cerebro"], "precios": (c.basal, q["cfg"].por_spike, q["cfg"].por_sinapsis)}
        t = time.process_time()
        r = antes(*a, **q)
        visto.update({"cpu": time.process_time() - t, "gasto_real": r["gasto"] / r["pasos"], "sinapsis": r["sinapsis_por_paso"], "disparos": r["spikes_por_paso"], "sin_energia": r["t_sin_energia"],
                      "E": r["E_final"], "desvio": r["desvio"], "pasos": r["pasos"]})
        return r
    nucleo.vida = vida
    try:
        if m == "breakout":
            r = nucleo.vida("breakout", s, 200_000, cerebro=k, examen=30_000)
            q = metricas_vida("breakout", r, _criterios())
            out = {"domina": q["pasos_hasta"], "llega": float(q["llega"]), "ladrillos": q["final"], "sabe": float(np.mean([e[2] for e in r["examen"]["mejor"]["episodios"]] or [np.nan])),
                   "sabe_azar": float(np.mean([e[2] for e in r["examen"]["azar"]["episodios"]] or [np.nan]))}
        else:
            out = J.vida_juego(m, k, s)
    finally:
        nucleo.vida = antes
    return {**out, **visto}


def correr(S: dict, sal, brazos=tuple(PRIMERA)) -> None:
    for i in range(max(map(len, S.values()))):
        for m, ss in S.items():
            for b in brazos if i < len(ss) else ():
                f = sal / m / b.replace(" ", "_") / f"s{ss[i]}.json"
                if not f.exists():
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.write_text(json.dumps(una(m, b, ss[i])))
                    print(m, b, ss[i], flush=True)


def leer(S: dict, sal) -> dict:
    """Cada tamaño contra 32-32, y dos capas contra una con las mismas neuronas, en las mismas vidas. Intervalo del 98.75 % (cuatro juegos) por remuestreo de las parejas."""
    out = {}
    for m, ss in S.items():
        R = {b: {s: json.loads(f.read_text()) for s in ss if (f := sal / m / b.replace(" ", "_") / f"s{s}.json").exists()} for b in BRAZOS}
        ks = ("domina", "llega", "ladrillos", "sabe", "sabe_azar") if m == "breakout" else ("domina", "llega", "acierto_final", "sostiene", "sabe", "retorno")
        for b, a in [(b, "32-32") for b in BRAZOS] + [("96", "32-32-32"), ("128", "64-64"), ("128-128", "64-64"), ("256-256", "128-128"), ("256-256 a precio parejo", "128-128 a precio parejo"), ("128-128 a precio parejo, 9 modos", "128-128 a precio parejo"), ("256-256 a precio parejo, 9 modos", "256-256 a precio parejo"), ("256-256 a precio parejo, 32 modos", "256-256 a precio parejo"), ("512-512 a precio parejo, 9 modos", "512-512 a precio parejo")]:
            C = [s for s in R[b] if s in R[a]]
            if not C:
                continue
            fila = []
            for k in (*ks, "gasto_real", "sinapsis", "cpu", "sin_energia"):
                v = lambda q: np.array([np.nan if (x := R[q][s].get(k)) is None else float(x) for s in C])  # noqa: B023, E731
                if np.isnan(v(b)).all():
                    continue
                d = v(b) - v(a)
                d = d[~np.isnan(d)]
                q = d[np.random.default_rng(0).integers(len(d), size=(10_000, len(d)))].mean(1) if len(d) else [np.nan]
                e = out[f"{m}, {b} contra {a}, {k}"] = {"media": float(np.nanmean(v(b))), "dif": float(d.mean()) if len(d) else None, "ic": [float(x) for x in np.percentile(q, (0.625, 99.375))], "n": len(C)}
                fila.append(f"{k} {e['media']:.4g}" + (f" ({e['dif']:+.3g} [{e['ic'][0]:+.3g}, {e['ic'][1]:+.3g}])" if b != a and len(C) > 2 else ""))
            print(f"{m:8s} {b + ' contra ' + a:38s} n{len(C):3d} " + " | ".join(fila))
    return out


if __name__ == "__main__":
    if sys.argv[1] == "piloto":
        S = {m: [a] for m, a in JUEGOS.items()}
        correr(S, SAL / "piloto")
        leer(S, SAL / "piloto")
    else:
        Q = json.loads(F.read_text())
        de = lambda V: {m: list(range(JUEGOS[m] + 1, JUEGOS[m] + 1 + n)) for m, n in V.items()}  # noqa: E731
        S = de(Q["vidas"])
        {"correr": lambda: correr(S, SAL), "grandes": lambda: correr(de(Q["enmienda_1"]["vidas"]), SAL, GRANDES), "vistazo": lambda: correr(de(Q["enmienda_1"]["vistazo"]), SAL, VISTAZO)}.get(sys.argv[1], lambda: None)()
        if sys.argv[1] == "leer":
            (SAL / "lectura.json").write_text(json.dumps(leer(S, SAL), ensure_ascii=False, indent=1))
