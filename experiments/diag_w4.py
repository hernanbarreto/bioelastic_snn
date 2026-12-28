"""Qué hace en W4 la pieza que explora en silencio (w4_diagnostico_hipotesis.json, H1 a H3 y H6). No cambia la medición.

    python experiments/diag_w4.py piloto            # semillas 230 a 239, registro por paso; correr con nice 19
    python experiments/diag_w4.py leer_piloto
    python experiments/diag_w4.py guardadas         # las 136 de la medición, cuando estén completas

Condiciones piloto: vm (default), sil_1000, y sil_1000_suf: el sesgo se apaga mientras la suficiencia de agent/desafios
(e09b816e) está cerrada. En vm y sil_1000 la suficiencia solo mira. El acto sin sesgo sale del mismo número al azar.
"""
from __future__ import annotations

import json
import subprocess
import sys
import types

import numpy as np

import os
os.environ.setdefault("PIEZA", "sil")
import exp_progreso as P  # noqa: E402
from exp_bateria import comparar, ic_media  # noqa: E402

SALIDA, SEM, NC = P.SALIDA / "diagnostico_w4", range(230, 240), 4000
ACTOS = ["esperar", "atender_0", "atender_1", "atender_ruido", "apostar", "guardar", "reorganizar"]
COSTO = np.array([0, 0, 0, 0, 0.0008, 0.0010, 0.0060])
FL = ("ingreso", "gasto", "penalidad", "dolor", "recorte")


def suficiencia():
    src = subprocess.run(["git", "-C", str(P.RAIZ), "show", "e09b816e:bioelastic/mundo/suficiencia.py"], capture_output=True,
                         text=True, check=True).stdout
    m = types.ModuleType("suficiencia")
    exec(src, m.__dict__)
    return m.Suficiencia()


def vida(cond: str, s: int) -> dict:
    base = "sil_1000" if cond == "sil_1000_suf" else cond
    N = P.C._necesidad()
    P.preparar(base)
    if base != "vm":
        N.CONDICIONES[base] = (*N.CONDICIONES["vm"][:2], dict(N.CONDICIONES["vm"][2], **P.VERSIONES[base]))
    suf, est, reg = suficiencia(), {"E": None}, []

    def enganchar(ag):
        red = ag.red
        act0 = red.actuar

        def actuar(sesgo, T):
            if cond == "sil_1000_suf" and suf.cerrada:
                w, red.w_exp = red.w_exp, 0.0           # apagado: elige como sin la pieza
                a = act0(sesgo, T)
                red.w_exp, red.sesgo_exp = w, np.zeros(red.n_acciones)
                est.update(a=a, a0=a, ns=0.0, b=0.0)
                return a
            u = np.random.default_rng()
            u.bit_generator.state = red.rng.bit_generator.state
            n0 = red.cuenta["necesidad_explorar"]
            a = act0(sesgo, T)
            z = (red.W_a.w @ red.phi + sesgo) / max(T, 1e-3)
            p = np.exp(z - z.max())
            a0 = int(np.searchsorted(np.cumsum(p / p.sum()), u.random() * (1 - 1e-12)))
            est.update(a=a, a0=a0, ns=red.cuenta["necesidad_explorar"] - n0, b=float(np.abs(red.sesgo_exp).max()))
            return a

        red.actuar = actuar

    def observar(t, ag, m):
        i = next(iter(m.agentes), None)
        if t == 1:
            enganchar(ag)
        if i is None:
            return
        a = m.agentes[i]
        E = float(a.vit.E)
        if est["E"] is not None:
            suf.paso(E - est["E"], float(a.registro["gasto"]))
        est["E"] = E
        k = a.fuente
        reg.append((E, est.get("ns", 0.0), est.get("b", 0.0), est.get("a", 0), est.get("a0", 0), int(suf.cerrada),
                    int(m.rol[k] == "real"), {None: -1, True: 1, False: 0}[a.registro["acierto"]]))

    r = N.vida(base, s, N.diseno(), observador=observar)
    np.savez_compressed(SALIDA / f"{cond}_s{s}.npz", reg=np.array(reg, np.float32))
    return {k: r[k] for k in ("vida", "murio", "causa", "flujos", "flujos_destete", "pred_real_acierto", "frac_tiempo_real",
                              "apuestas", "spikes", "sinapsis")}


def por_paso(r: dict) -> dict:
    """El libro desde el destete, por paso."""
    F, G = r["flujos"], r["flujos_destete"] or r["flujos"]
    n = max(r["vida"] - NC, 1)
    f = {k: 1000 * (F[k] - G[k]) / n for k in FL}
    f["neto"] = f["ingreso"] - f["gasto"] - f["penalidad"] - f["dolor"]
    return f


def ic(v, d=3):
    i = ic_media(v)
    return f"{i['media']:+.{d}f} [{i['ic95'][0]:+.{d}f}, {i['ic95'][1]:+.{d}f}]"


def libro(A: list, B: list, nombre: str) -> None:
    fa, fb = [por_paso(r) for r in A], [por_paso(r) for r in B]
    print(f"  {nombre} n={len(A)}: vida {ic([a['vida'] - b['vida'] for a, b in zip(A, B)], 0)}; mueren "
          f"{sum(a['murio'] for a in A)} contra {sum(b['murio'] for b in B)}; por paso x1000 desde el destete:")
    print("    ", "  ".join(f"{k} {ic([a[k] - b[k] for a, b in zip(fa, fb)])}" for k in (*FL, "neto")))
    for k, f in (("anticipación", lambda r: r["pred_real_acierto"]), ("tiempo en fuente real", lambda r: r["frac_tiempo_real"]),
                 ("apuestas x1000 pasos", lambda r: 1000 * r["apuestas"]["real"][0] / r["vida"]),
                 ("acierto al apostar", lambda r: r["apuestas"]["real"][1] / max(r["apuestas"]["real"][0], 1))):
        print("    ", k, ic([f(a) - f(b) for a, b in zip(A, B)], 4), "default", round(float(np.mean([f(b) for b in B])), 4))


def leer_piloto() -> None:
    R = {c: [json.loads((SALIDA / f"{c}_s{s}.json").read_text()) for s in SEM] for c in ("vm", "sil_1000", "sil_1000_suf")}
    libro(R["sil_1000"], R["vm"], "sil - default")
    libro(R["sil_1000_suf"], R["vm"], "sil con suficiencia - default")
    for c in ("sil_1000", "sil_1000_suf"):
        X = [np.load(SALIDA / f"{c}_s{s}.npz")["reg"] for s in SEM]
        q = {}
        for x, r in zip(X, R[c]):
            for fase, y in (("crianza", x[:NC]), ("después", x[NC:])):
                if not len(y):
                    continue
                E, ns, b, a, a0, cer = y[:, 0], y[:, 1], y[:, 2], y[:, 3].astype(int), y[:, 4].astype(int), y[:, 5]
                d = a != a0
                w = max(ns.sum(), 1e-9)
                v = {"necesidad N S": ns.mean(), "pasos con N S > 0.5": (ns > 0.5).mean(), "de N S, sin hambre (E >= 0.7)": ns[E >= 0.7].sum() / w,
                     "pasos sin hambre": (E >= 0.7).mean(), "sesgo máximo medio": b.mean(), "actos cambiados": d.mean(),
                     "de N S, suficiencia cerrada": ns[cer > 0].sum() / w, "suficiencia cerrada": cer.mean(),
                     "de los cambiados, sin hambre": (d & (E >= 0.7)).sum() / max(d.sum(), 1),
                     "costo de los cambiados x1000 por paso": 1000 * (COSTO[a] - COSTO[a0])[d].sum() / len(y)}
                for j, n in enumerate(ACTOS):
                    v[f"cambiados hacia {n} x1000"] = 1000 * (d & (a == j)).mean()
                for k, z in v.items():
                    q.setdefault((fase, k), []).append(float(z))
        print(f"\n{c}")
        for (fase, k), z in q.items():
            print(f"  {fase:8s} {k:42s} {ic(z)}")


def guardadas() -> None:
    N = P.C._necesidad()
    A, B = ([N._hecho(f"{N.PREFIJO}_{c}_s{s}") for s in range(5000, 5136)] for c in ("sil", "vm"))
    if any(r is None for r in A + B):
        raise SystemExit("todavía no están las 136: no se mira")
    libro(A, B, "todas")
    m = [i for i, (a, b) in enumerate(zip(A, B)) if a["murio"] and not b["murio"]]
    v = [i for i, (a, b) in enumerate(zip(A, B)) if not a["murio"] and not b["murio"]]
    for n, ii in (("muere solo con la pieza", m), ("no muere ninguna", v),
                  ("muere solo el default", [i for i, (a, b) in enumerate(zip(A, B)) if b["murio"] and not a["murio"]])):
        if len(ii) > 1:
            libro([A[i] for i in ii], [B[i] for i in ii], n)
    x, y = (np.array([r["murio"] for r in R]) for R in (A, B))
    z = np.zeros(len(x))
    q = comparar(z, z, x, y)
    print("McNemar muertes", q["mcnemar_solo_a"], "a", q["mcnemar_solo_b"], "p (más con la pieza)", round(q["p_a_mejor"], 3))
    print("techo de ganancia en vida:", ic([30000 - b["vida"] for b in B], 0), "vida del default", ic([b["vida"] for b in B], 0))


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior("0.3.0")      # medido contra ese default (README 6.37)
    if sys.argv[1] == "piloto":
        SALIDA.mkdir(parents=True, exist_ok=True)
        for s in SEM:
            for c in ("vm", "sil_1000", "sil_1000_suf"):
                f = SALIDA / f"{c}_s{s}.json"
                if not f.exists():
                    P.C._guardar(f, vida(c, s))
                    print(c, s, flush=True)
    else:
        {"leer_piloto": leer_piloto, "guardadas": guardadas}[sys.argv[1]]()
