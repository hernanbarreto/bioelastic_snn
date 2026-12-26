"""Elegir entre la vía rápida y su promedio: ¿hay una señal propia que diga a tiempo cuál rinde más? Diagnóstico
previo, sobre una política madura de Pong; criterios en experiments/eleccion_vias_criterios.json.

La vía rápida es el actor que aprende, sin freno. La lenta es la media móvil de sus pesos (tau 30 000) y no la toca.
Las dos se turnan al azar en tramos de 500 pasos. En cada tramo se miden cuatro señales de la propia red, ninguna
dice qué mirar en el juego:

  balance   el balance de energía por paso: golpes y errores, lo que el mundo paga
  valor     el valor medio que el crítico da a los estados por los que pasa
  sorpresa  el error de TD medio: si salió mejor de lo que el crítico esperaba
  ventaja   sin esperar el turno: la ventaja estimada de actuar con la lenta en lugar de la rápida, con el error de TD
            y la razón de probabilidades de las dos vías en cada acto (diferencia de rendimiento de Kakade y Langford)

    python experiments/diag_eleccion_vias.py cuenta       llegadas y pasos que pide la tasa de golpe (datos de 6.27)
    python experiments/diag_eleccion_vias.py correr
    python experiments/diag_eleccion_vias.py resumen
"""
from __future__ import annotations

import copy
import json
import os
import pathlib
import sys

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "experiments"))

import diag_consolidacion as DC  # noqa: E402
import diag_dos_vias as DV  # noqa: E402

CRIT = RAIZ / "experiments" / "eleccion_vias_criterios.json"
SALIDA = RAIZ / "results" / "eleccion_vias"
T0, TRAMO, SALTEA = 100_000, 500, 50
K80 = (1.959964 + 0.841621) ** 2


def cuenta() -> dict:
    """Con la tasa de golpe: llegadas por vía para distinguirlas con potencia 0.8, y cuánto dura un nivel."""
    out = {}
    for m in ("pong", "pong_nivel"):
        R = [json.loads(f.read_text()) for f in sorted(DC.SALIDA.glob(f"{m}_s*.json"))]
        s = lambda b, k: sum(r["ramas"][b][k] for r in R)
        p, q = (s(b, "logros") / (s(b, "logros") + s(b, "fallas")) for b in ("vivo", "prom30k"))
        por = 20_000 * len(R) / (s("vivo", "logros") + s("vivo", "fallas"))
        n = K80 * (p * (1 - p) + q * (1 - q)) / (p - q) ** 2
        out[m] = {"rapida": p, "lenta": q, "pasos_por_llegada": por, "llegadas_por_via": n, "pasos": 2 * n * por}
    d = np.concatenate([np.diff(np.load(f)["cambios"][:, 0]) for f in sorted((DV.SALIDA / "senal").glob("pong_nivel*.npz"))])
    out["duracion_de_un_nivel"] = {"mediana": float(np.median(d)), "p25": float(np.percentile(d, 25)), "p75": float(np.percentile(d, 75))}
    SALIDA.mkdir(parents=True, exist_ok=True)
    (SALIDA / "cuenta.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


def _pi(W, red, T):
    z = W @ red.phi / max(T, 1e-3)
    p = np.exp(z - z.max())
    return p / p.sum()


def una(s: int, c: dict) -> dict:
    ag, m = DC.crear("pong", s)
    u = np.zeros_like(ag.red.W_a.w)

    def gancho(t, ag):
        u[:] += max(1.0 / 30_000, 1.0 / (t + 1)) * (ag.red.W_a.w - u)

    DC.correr(ag, m, T0, gancho)
    out = {"semilla": s, "tramos": {}}
    for cond, T1 in c["condiciones"].items():
        a2, m2, u2 = copy.deepcopy(ag), DV._mundo(m, cond, c["nivel_salto"]), u.copy()
        r = a2.red
        g = r.g
        azar = np.random.default_rng([s, 59])
        actuar, aprender = r.actuar, r.aprender
        est = {"lenta": False, "z": 0.0}
        x = dict.fromkeys(("valor", "sorpresa", "ventaja", "n", "nv"), 0.0)

        def act(sesgo, T):
            pf, pl = _pi(r.W_a.w, r, T), _pi(u2, r, T)
            if est["lenta"]:
                w = r.W_a.w.copy()
                r.W_a.w[:] = u2
                a = actuar(sesgo, T)
                r.W_a.w[:] = w
            else:
                a = actuar(sesgo, T)
            pb = pl if est["lenta"] else pf
            est["z"] = g.gamma * g.lam * est["z"] + (pl[a] - pf[a]) / max(pb[a], 0.05)
            return a

        def apr(delta, gan):
            x["ventaja"] += delta * est["z"]
            x["sorpresa"] += delta
            aprender(delta, gan)

        r.actuar, r.aprender = act, apr
        filas = []
        base = [m2.E, *DC._marca("pong", m2)]

        def paso(t, ag):
            u2[:] += (r.W_a.w - u2) / 30_000
            x["n"] += 1
            if t % TRAMO >= SALTEA:
                x["valor"] += r.valor
                x["nv"] += 1
            if (t + 1) % TRAMO == 0:
                e = [m2.E, *DC._marca("pong", m2)]
                filas.append([int(est["lenta"]), e[1] - base[1], e[2] - base[2], (e[0] - base[0]) / x["n"],
                              x["valor"] / x["nv"], x["sorpresa"] / x["n"], x["ventaja"] / x["n"], m2.nivel])
                base[:] = e
                for k in x:
                    x[k] = 0.0
                est["lenta"] = bool(azar.random() < 0.5)

        DC.correr(a2, m2, T1, paso)
        out["tramos"][cond] = filas
    return out


def correr():
    c = json.loads(CRIT.read_text())
    SALIDA.mkdir(parents=True, exist_ok=True)
    for s in range(c["semillas"][0], c["semillas"][1] + 1):
        f = SALIDA / f"s{s}.json"
        if f.exists():
            continue
        r = una(s, c)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(r))
        os.replace(tmp, f)
        print(s, {k: len(v) for k, v in r["tramos"].items()}, flush=True)


def resumen() -> dict:
    """Por señal y condición: diferencia lenta − rápida por tramo en desvíos, y los pasos que hacen falta para decidir
    con potencia 0.8. Todo se centra por vida y por tercio de la condición: la deriva común no cuenta."""
    c = json.loads(CRIT.read_text())
    R = [json.loads(f.read_text()) for f in sorted(SALIDA.glob("s*.json"))]
    verdad = {"fijo": 1, "evoluciona": -1, "salto": -1}
    out = {"n": len(R)}
    for cond in c["condiciones"]:
        o = out[cond] = {}
        X = [np.array(r["tramos"][cond], float) for r in R]
        for v, k in ((0, "rapida"), (1, "lenta")):
            g, e = (sum(x[x[:, 0] == v][:, i].sum() for x in X) for i in (1, 2))
            o[f"tasa_{k}"] = round(float(g / (g + e)), 4)
        for i, nombre in ((3, "balance"), (4, "valor"), (5, "sorpresa"), (6, "ventaja")):
            dif, res, n1, n0 = [], [], 0, 0
            for x in X:
                for y in np.array_split(x, 3):
                    q = y[:, i]
                    L, F = q[y[:, 0] == 1], q[y[:, 0] == 0]
                    if nombre == "ventaja":                       # cada tramo ya compara las dos vías
                        dif.append(q.mean())
                        res += list(q - q.mean())
                    elif len(L) > 1 and len(F) > 1:
                        dif.append(L.mean() - F.mean())
                        res += list(L - L.mean()) + list(F - F.mean())
            sd = float(np.std(res))
            d = float(np.mean(dif)) / (sd + 1e-12)
            ic = DC._ic([np.mean(dif[j:j + 3]) / (sd + 1e-12) for j in range(0, len(dif), 3)])
            pasos = (K80 / d ** 2 if nombre == "ventaja" else 4 * K80 / d ** 2) * TRAMO if d else float("inf")
            o[nombre] = {"d_por_tramo": round(d, 4), "ic95": ic, "signo_correcto": bool(ic[1] > 0 if verdad[cond] > 0 else ic[2] < 0),
                         "pasos_para_decidir": int(min(pasos, 1e9))}
    tope = c["topes_en_pasos"]
    out["alcanza"] = {n: all(out[q][n]["signo_correcto"] and out[q][n]["pasos_para_decidir"] <= tope[q] for q in c["condiciones"])
                      for n in ("balance", "valor", "sorpresa", "ventaja")}
    (SALIDA / "resumen.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior()         # medición cerrada: su «default» es el de entonces, sin sueño (README 6.26)
    {"cuenta": cuenta, "correr": correr, "resumen": resumen}[sys.argv[1]]()
