"""Breakout, ocultas enseñadas y quietas: ¿el error del crítico dice si el acto fue bueno? Diseño: semillas 430000 a 434999.

Paso decisivo: la red todavía llega a donde va a caer la pelota y al menos un acto la deja sin llegar. Acto fatal: ese; bueno: los demás.
  crédito   lo que el acto recibe de verdad: la suma de los errores que siguen, con peso (gamma lam)^k
  acierta   la probabilidad de que un acto bueno reciba más que uno fatal (0.5: no los distingue)
  valora    en el mismo paso, con el paso siguiente calculado por el juego para cada acto: la probabilidad de que el crítico espere más tras el bueno que tras el fatal

    python experiments/diag_critico07.py condición semilla,... [desde hasta]
"""
from __future__ import annotations

import json
import sys

import diag_breakout07 as D
import numpy as np
from scipy.stats import rankdata

LAM = 0.85


def anotar(c: str, s: int, a: int, b: int) -> np.ndarray:
    f = D.SAL / "critico" / c.replace(", ", "_").replace(" ", "-") / f"s{s}_{a}_{b}.npy"
    if not f.exists():
        r = D.vida(c, s, D.T0, decisiones=(a, b))
        f.parent.mkdir(parents=True, exist_ok=True)
        R = np.array(r.pop("decisiones"), np.float32)
        r.pop("entradas")
        np.save(f, R)                                                    # 5 MB por vida: queda afuera de git; lo leído va en el .json
        f.with_suffix(".json").write_text(json.dumps({**r, "lectura": medir(R)}))
    return np.load(f)


def auc(x, bueno) -> float:
    n, m = int(bueno.sum()), int((~bueno).sum())
    return float((rankdata(x)[bueno].sum() - n * (n + 1) / 2) / (n * m)) if n and m else float("nan")


def medir(R: np.ndarray, lam: float = LAM) -> dict:
    a, dist, falta, d, prem, gam, V = R[:, 1].astype(int), R[:, 2], R[:, 3], np.clip(R[:, 4], -5, 5), R[:, 5], R[:, 6], R[:, 7]
    Q = R[:, 11:].reshape(-1, 3, 3)                                     # por acto: lo que espera, si pierde ahí, si rompe
    n = len(R)
    cred = np.zeros(n)
    for i in range(n - 2, -1, -1):
        cred[i] = d[i + 1] + gam[i] * lam * cred[i + 1]
    sig = np.append(d[1:], 0.0)
    mueve = np.arange(3) - 1
    margen = falta - np.abs(dist)
    luego = (falta - 1)[:, None] - np.abs(dist[:, None] - mueve)        # lo que sobra después de cada acto
    fatal = luego < 0
    dec = (margen >= 0) & fatal.any(1) & ~fatal.all(1)
    dec[-1] = False
    mio = fatal[np.arange(n), a]
    out = {"pasos": n, "decisivos": float(dec.mean()), "fatales": float(mio[dec].mean())}
    fin = np.append(Q[np.arange(n), a, 1][:-1], 0) > 0
    for nom, x in (("error siguiente", sig), ("crédito", cred)):
        out[f"{nom}, acierta"] = auc(x[dec], ~mio[dec])
        out[f"{nom}, signo"] = float(((x[dec] > 0) == ~mio[dec]).mean())
        out[f"{nom}, bueno"], out[f"{nom}, fatal"], out[f"{nom}, desvío"] = (float(v) for v in (x[dec & ~mio].mean(), x[dec & mio].mean(), x[dec].std()))
    # el crítico, comparando los tres actos en el mismo paso; sin los que pierden ahí mismo, que no dependen de él
    for nom, q in (("todos", (falta > 1)), ("faltan 2 a 3", (falta >= 2) & (falta <= 3)), ("faltan 4 a 6", (falta >= 4) & (falta <= 6)), ("faltan 7 o más", falta >= 7)):
        i = np.nonzero(dec & q)[0]
        g, t = [], []
        for k in i:
            b, f = Q[k, ~fatal[k], 0], Q[k, fatal[k], 0]
            g.append((b[:, None] > f[None]).mean())
            t.append(b.mean() - f.mean())
        out[f"valora, {nom}"] = float(np.mean(g)) if g else float("nan")
        out[f"distancia, {nom}"] = float(np.mean(t)) if t else float("nan")
        out[f"n, {nom}"] = len(i)
    # acercarse contra alejarse, también donde sobra margen
    i = np.nonzero((dist != 0) & (falta > 1) & ~dec & (margen >= 0))[0]
    s = np.sign(dist[i]).astype(int)
    out["valora acercarse, con margen"] = float((Q[i, 1 + s, 0] > Q[i, 1 - s, 0]).mean())
    rompe = Q[np.arange(n), a, 2] > 0
    out.update({"error al romper": float(sig[rompe].mean()), "error al perder": float(sig[fin].mean()), "recortado al perder": float((np.abs(np.append(R[1:, 4], 0))[fin] > 5).mean()),
                "premio al romper": float(np.append(prem[1:], 0)[rompe].mean()), "premio al perder": float(np.append(prem[1:], 0)[fin].mean()), "desvío del valor": float(V.std()), "gamma": float(gam.mean()),
                "alcance del crédito, pasos": float(1 / (1 - gam.mean() * lam))})
    # cuánto pasa entre devolver la pelota y romper, y entre el acto fatal y perder
    golpe = np.nonzero((falta == 1) & ~mio)[0]
    prox = np.append(np.nonzero(rompe)[0], n + 10**6)
    k = prox[np.searchsorted(prox, golpe)] - golpe
    out["del golpe al ladrillo, pasos"] = float(np.median(k))
    out["del fatal a la pérdida, pasos"] = float(np.mean(falta[dec & mio]))
    return out


if __name__ == "__main__":
    c, S = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]
    a, b = (int(x) for x in sys.argv[3:5]) if len(sys.argv) > 4 else (240_000, 300_000)
    M = [medir(anotar(c, s, a, b)) for s in S]
    print(c, S, a, b)
    for k in M[0]:
        print(f"  {k:36s} " + "  ".join(f"{m[k]:9.3f}" for m in M))
