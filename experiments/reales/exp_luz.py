"""La batería con precios reales (bioelastic/mundo/bateria.py): la red y sus comparadores, y qué pasa adentro.

    python experiments/reales/exp_luz.py correr REGION[,..] AÑO[,..] SEMILLAS(A-B) QUIEN[,..] [caja|margen]    # una vida por archivo; retoma
    python experiments/reales/exp_luz.py leer [caja|margen]                                                     # la lectura de luz_criterios.json
    python experiments/reales/exp_luz.py tabla CARPETA                                                          # lo que haya, sin veredicto

QUIEN: red (la 0.7.0 sin argumentos), esperar, hora, media, perfil, azar, tablaq, ac y optimo. Los que no sortean nada se corren una sola vez por ventana.
Resultados: results/reales/luz[_margen]/<quien>/<region>_<año>_s<semilla>.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.update(OPENBLAS_CORETYPE="Haswell", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", BIOELASTIC_NUCLEO="1")
import numpy as np  # noqa: E402

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
from bioelastic.mundo import bateria as B  # noqa: E402
from bioelastic.mundo import juegos  # noqa: E402
from bioelastic.mundo.rl_juegos import AgenteACLambda  # noqa: E402

SAL = Path(os.environ.get("LUZ_SALIDA", RAIZ / "results" / "reales"))
LARGO = 2 * 365 * B.DIA                         # dos años
QUIENES = {"red": lambda m, s: juegos.AgenteCerebro(B.Interfaz, s), "esperar": lambda m, s: B.Esperar(), "hora": lambda m, s: B.HoraFija(),
           "media": lambda m, s: B.MediaMovil(m), "perfil": lambda m, s: B.Perfil(m), "azar": lambda m, s: juegos.AgenteAzar(3, s),
           "tablaq": lambda m, s: B.TablaQ(s), "ac": lambda m, s: AgenteACLambda(B.Interfaz, s), "optimo": lambda m, s: B.Optimo(m)}
SORTEAN = ("red", "azar", "tablaq", "ac")


def mundo(region: str, anio: int, cuenta: str = "caja") -> B.MundoBateria:
    largo = LARGO if region != "ELEC2" else None
    if region != "ELEC2" and anio == 1999:       # la cinta empieza en 1999: la vida, 28 días después
        largo = LARGO - B.MES
    c, i = B.leer(region, None if region == "ELEC2" or anio == 1999 else anio, largo)
    return B.MundoBateria(c, i, B.ConfigBateria(cuenta=cuenta))


def adentro(ag) -> dict:
    """Lo que la red cree al final de la vida: qué haría en cada precio y carga, cuánto cree que vale cada carga, y cómo vivió."""
    import copy
    q = copy.deepcopy(ag)
    q.red.plasticidad, q.red.capas = "congelada", []
    P, V = np.zeros((4, 3, 3)), np.zeros(B.NIVELES + 1)
    n = np.zeros(B.NIVELES + 1)
    for h in range(0, 24, 2):
        for d in range(10):
            for c in range(B.NIVELES + 1):
                x = np.zeros(B.N_SENTIDOS)
                for k, v in enumerate((h, d, 3, 2, c, 0)):
                    x[B.DESDE[k] + v] = 1.0
                x[B.N_OJO + 1] = 1.0
                V[c] += q.red.percibir(np.concatenate([x, ag._extra]), None)
                n[c] += 1
                z = q.red.W_a.w @ q.red.phi
                z = np.exp(z - z.max())
                P[min(int((d + 0.5) / 2.5), 3), 0 if c == 0 else 2 if c == B.NIVELES else 1] += z / z.sum()
    P /= P.sum(-1, keepdims=True)
    r = ag.red
    que = {}
    for h in r.ram.historia if r.ram else []:
        que[h[1]] = que.get(h[1], 0) + 1
    return {"elige": P.round(3).tolist(), "vale_la_carga": (V / n).round(4).tolist(), "ramas": que, "guardadas": len(r.ram.R) if r.ram else 0,
            "alcanza": r.suf.cambios[:200], "fallos": r.suf.fallos, "reposo": r.cuenta.get("pasos_sabe", 0), "golpes": r.cuenta.get("golpes"),
            "gamma": float(r.gamma), "intervalo": r.suf.intervalo, "mapa": None if r.ram is None or r.ram.actos is None else list(map(int, getattr(r.ram.actos, "mapa", [])))}


def medir(m: B.MundoBateria) -> dict:
    d, a, c = np.array(m.dinero), np.array(m.actos), np.array(m.cargas)
    antes = np.concatenate([[0], c[:-1]])
    dias = m.t / B.DIA
    u = d / m.c.habitual[m.i0:m.i0 + m.t]
    return {"pasos": m.t, "por_dia": float(d.sum() / dias), "por_dia_mitades": [float(x.sum() / (len(x) / B.DIA)) for x in np.array_split(d, 2)],
            "habitual_por_dia": float(u.sum() / dias), "habitual_mitades": [float(x.sum() / (len(x) / B.DIA)) for x in np.array_split(u, 2)],
            "ciclos_por_dia": float((c < antes).sum() / B.NIVELES / dias), "carga_media": float(c.mean()), "actos": np.bincount(a, minlength=3).tolist(),
            "llena": float((c == B.NIVELES).mean()), "vacia": float((c == 0).mean()), "E_final": m.E,
            "trimestres": [float(x.sum() / (len(x) / B.DIA)) for x in np.array_split(d, 8)]}


def vida(region: str, anio: int, s: int, quien: str, cuenta: str = "caja") -> dict:
    t0 = time.process_time()
    m = mundo(region, anio, cuenta)
    ag = QUIENES[quien](m, s)
    B.vivir(ag, m)
    return {"region": region, "anio": anio, "semilla": s, "quien": quien, "cuenta": cuenta, **medir(m), **({"adentro": adentro(ag)} if quien == "red" else {}),
            "cpu_s": round(time.process_time() - t0, 1)}


def archivo(region, anio, s, quien, cuenta) -> Path:
    return SAL / ("luz" if cuenta == "caja" else "luz_" + cuenta) / quien / f"{region}_{anio}_s{s if quien in SORTEAN else 0}.json"


def correr(regiones, anios, semillas, quienes, cuenta="caja") -> None:
    for a in anios:
        for r in regiones:
            for s in semillas:
                for q in quienes:
                    f = archivo(r, a, s, q, cuenta)
                    if f.exists():
                        continue
                    v = vida(r, a, s, q, cuenta)
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.with_suffix(".tmp").write_text(json.dumps(v))
                    f.with_suffix(".tmp").rename(f)
                    print(f"{r} {a} {s} {q:8s} {v['por_dia']:9.2f} por día, mitades {v['por_dia_mitades'][0]:8.2f} {v['por_dia_mitades'][1]:8.2f}; en lo habitual {v['habitual_por_dia']:6.3f}"
                          f"  ciclos {v['ciclos_por_dia']:.2f}  llena {v['llena']:.2f} vacía {v['vacia']:.2f}  E {v['E_final']:.2f}  {v['cpu_s']} s", flush=True)


def tabla(carpeta: str) -> None:
    import collections
    V = collections.defaultdict(list)
    for f in Path(carpeta).glob("*/*.json"):
        v = json.loads(f.read_text())
        V[v["quien"]].append(v)
    for q, L in sorted(V.items(), key=lambda x: np.mean([v["por_dia"] for v in x[1]])):
        print(f"{q:8s} n {len(L):3d}  por día {np.mean([v['por_dia'] for v in L]):9.2f}  segunda mitad {np.mean([v['por_dia_mitades'][1] for v in L]):9.2f}"
              f"  en lo habitual {np.mean([v['habitual_por_dia'] for v in L]):7.3f}  ciclos {np.mean([v['ciclos_por_dia'] for v in L]):.2f}")


if __name__ == "__main__":
    if sys.argv[1] == "correr":
        a, b = map(int, sys.argv[4].split("-"))
        correr(sys.argv[2].split(","), [int(x) for x in sys.argv[3].split(",")], range(a, b), sys.argv[5].split(","), *(sys.argv[6:7]))
    elif sys.argv[1] == "tabla":
        tabla(sys.argv[2])
