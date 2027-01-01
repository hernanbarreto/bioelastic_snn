"""Pac-Man chico (J1) con la 0.7.0 tal cual: cómo le va y por qué. Diseño: semillas 540000 a 544999; un piloto no confirma nada.

    python experiments/diag_pacman.py correr "condición;..." desde hasta [pasos] | sin_red desde hasta [pasos] | leer [pasos]
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.update(OPENBLAS_CORETYPE="Haswell", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", BIOELASTIC_NUCLEO="1")
import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RAIZ), str(RAIZ / "experiments")]
from bioelastic.mundo import juegos, nucleo
from bioelastic.mundo import pacman as P

SAL = RAIZ / "results" / "diag" / "pacman"
CRUDO = Path("/tmp/pac_crudo")          # acto, gasto y energía de cada paso: con eso el mundo se repite igual. No va al repositorio
T0 = 200_000
# condición: (cerebro, mundo)
C = {"base": ({}, {}), "sin marco": ({"marco": 0.0}, {}), "sin averiguar": ({"averigua": 0.0}, {}),
     # una causa por vez: ¿le alcanza con comer y morir?, ¿la muerte es barata?, ¿sabría elegir si en cada paso le dijeran si el acto era bueno?
     "cobrar siempre premia": ({"logro": {"piso": 1.0}}, {}), "muerte cara": ({}, {"costo_atrapado": 0.5}),
     "acierto como premio": ({}, {}, {"senal": 1}), "acierto como error": ({}, {}, {"senal": 2}),
     # ser atrapada la lleva a un tablero nuevo, que vale: ¿y si un golpe cierra la cuenta?
     "el golpe corta": ({}, {}, {"golpe_corta": True}), "el golpe corta, sin marco": ({"marco": 0.0}, {}, {"golpe_corta": True}),
     # «muerte cara» deja a la red siempre en deuda, y ahí cada consecuencia pesa más: ¿es el precio o es el tamaño del paso?
     "elige x10": ({"genes": {"eta_actor": 0.2}}, {}), "el golpe corta, elige x10": ({"genes": {"eta_actor": 0.2}}, {}, {"golpe_corta": True})}


def vida(c: str, s: int, T: int, registro: bool = False) -> dict:
    k, mu, *op = C[c]
    p = {**nucleo.pedido("pacman", s, T, cerebro=dict(k), cfg=P.ConfigPacman(**mu), examen=10_000, serie=T // 10, registrar=registro, estado=registro), **(op[0] if op else {})}
    r = nucleo.vidas([p])[0]
    n = len(P.Laberinto(P.J1.mapa).bolitas)
    E = r["episodios"]
    out = {"curva": [P.resumen([e for e in E if i * T / 10 < e[1] <= (i + 1) * T / 10], n) for i in range(10)], "final": P.resumen([e for e in E if e[1] > 0.8 * T], n),
           "vida": P.resumen(E, n), **{q: P.resumen(r["examen"][q]["episodios"], n) for q in ("azar", "mejor")}, "E": [v[2] for v in r["serie"]], "spikes": r["spikes_por_paso"],
           "sinapsis": r["sinapsis_por_paso"], "ramas": r.get("ramas"), "suficiencia": r.get("suficiencia")}
    if registro:
        out["crudo"] = r
    return out


def ruta(c: str, T: int) -> Path:
    return SAL / f"{T // 1000}k" / c.replace(" ", "-")


def correr(conds: list[str], a: int, b: int, T: int) -> None:
    for s in range(a, b):
        for c in conds:
            f = ruta(c, T) / f"s{s}.json"
            if f.exists():
                continue
            t0, c0 = time.time(), time.process_time()
            r = vida(c, s, T, registro=True)
            q = r.pop("crudo")
            CRUDO.mkdir(exist_ok=True)
            R = np.array(q["registro"])
            np.savez_compressed(CRUDO / f"{c.replace(' ', '-')}_{T // 1000}k_{s}.npz", a=R[:, 0].astype(np.int8), s=R[:, 1:3], E=R[:, 3], V=R[:, 4].astype(np.float32),
                                **{k: np.array(q["estado"][k], np.float32) for k in ("W_a", "w_c")}, red=json.dumps({k: q["estado"][k] for k in ("W", "b")}))
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(r))
            print(c, s, {q: {k: round(r[q][k], 3) for k in ("come todo", "bolitas", "atrapado", "largo")} for q in ("final", "azar", "mejor")}, "curva", [round(x["bolitas"], 2) for x in r["curva"]],
                  "E", [round(x, 2) for x in r["E"]], f"{time.time() - t0:.0f} s, {time.process_time() - c0:.0f} de máquina", flush=True)


def sin_red(a: int, b: int, T: int) -> None:
    """Los comparadores, en los mismos mundos."""
    f = SAL / "sin_red.json"
    R = json.loads(f.read_text()) if f.exists() else {}
    for q in ("azar", *P.PROGRAMAS):
        for s in range(a, b):
            if str(s) in R.setdefault(q, {}):
                continue
            m = P.MundoPacman(P.J1, s)
            ag, o = juegos.AgenteAzar(P.N_ACTOS, s) if q == "azar" else P.PROGRAMAS[q](m, s), m.observar()
            while m.t < T:
                o = m.paso(ag.paso(o))
            R[q][str(s)] = P.resumen(m.episodios, m.total)
        print(q, {k: round(float(np.mean([r[k] for r in R[q].values()])), 3) for k in next(iter(R[q].values()))}, flush=True)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(R))


def leer(T: int) -> None:
    for c in C:
        R = [json.loads(f.read_text()) for f in sorted(ruta(c, T).glob("s*.json"))]
        for q in ("final", "azar", "mejor") if R else ():
            print(f"{c:16s} n{len(R):3d} {q:6s}", "  ".join(f"{k} {np.mean([r[q][k] for r in R]):.3f}" for k in ("come todo", "bolitas", "atrapado", "tiempo", "largo")))
        if R:
            print(f"{'':16s} bolitas por intento, por décimo de vida:", " ".join(f"{np.mean([r['curva'][i]['bolitas'] for r in R]):.2f}" for i in range(10)))


if __name__ == "__main__":
    q, *r = sys.argv[1:]
    if q == "leer":
        leer(int(r[0]) if r else T0)
    elif q == "sin_red":
        sin_red(int(r[0]), int(r[1]), int(r[2]) if r[2:] else 5_000)
    else:
        correr(r[0].split(";"), int(r[1]), int(r[2]), int(r[3]) if r[3:] else T0)
