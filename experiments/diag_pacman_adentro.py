"""Pac-Man chico por dentro: qué ve, qué predice, qué espera, qué elige y qué la atrapa. Repite el mundo con los actos guardados por diag_pacman.py.

    python experiments/diag_pacman_adentro.py condición pasos semilla,... [desde qué parte de la vida, 0.8]
Un acto es fatal si después de hacerlo ni jugando perfecto escapa más que con probabilidad MALO, y había otro con el que sí (BUENO). Lo calcula el planificador.
"""
from __future__ import annotations

import json
import sys

import diag_pacman as D  # fija el entorno antes de importar NumPy
import numpy as np
from scipy.stats import rankdata

from bioelastic.mundo.genoma import Genoma  # noqa: E402
from bioelastic.mundo.senales import Homeostasis  # noqa: E402

P = D.P
MALO, BUENO, LAM = 0.5, 0.9, 0.85


def auc(x, bien) -> float:
    n, m = int(bien.sum()), int((~bien).sum())
    return float((rankdata(x)[bien].sum() - n * (n + 1) / 2) / (n * m)) if n and m else float("nan")


def mirar(c: str, T: int, s: int, desde: float = 0.8) -> dict:
    z = np.load(D.CRUDO / f"{c.replace(' ', '-')}_{T // 1000}k_{s}.npz")
    gasto, A, V, cfg = z["s"], z["a"], z["V"].astype(float), P.ConfigPacman(**D.C[c][1])
    m = P.MundoPacman(cfg, s)
    pl, L, dist = P.Planifica(m), m.lab, m.lab.dist
    t0 = int(desde * T)
    it, o, a_ = P.Interfaz(cfg), m.observar(), -1
    X, Y, F = [], [], []
    lee, m._leer = m._leer, lambda *_: P.Obs(None, -1, 0.0, 0.0, False, False, False, None)         # hasta ahí no hace falta mirar
    for t in range(T):
        u, p, v = m.cuerpo, m.donde[0], m.viene[0]
        if t == t0:
            m._leer = lee
            o = m._leer(0.0, False, False, m.k == 0, None)
        if t >= t0:
            va = L.va[u]
            leg = np.array([x >= 0 for x in va])
            salva = np.array([(pl.p[b, p, v] * pl.vive.reshape(L.n, -1)[b, pl.sig[b, p, v]]).sum() if b >= 0 and b != p else 0.0 for b in va])
            bol = np.array([b >= 0 and b in m.bolitas for b in va])
            dp = np.array([dist[b, p] if b >= 0 else dist[u, p] for b in va])
            db = np.array([min(dist[b, q] for q in m.bolitas) if b >= 0 else 99 for b in va])
            X.append(it.codificar(o, a_))
            F.append((leg, salva, bol, dp, db, dist[u, p], len(m.bolitas)))
        a_ = int(A[t])
        o = m.paso(a_, *gasto[t])
        if t >= t0:
            Y.append((o.simbolo, o.fin and m.atrapado, o.fin and not m.atrapado, o.r_juego, o.nuevo))
    if abs(m.E - z["E"][-1]) > 1e-9:
        raise RuntimeError("el mundo repetido no es el mismo")
    a, V = A[t0:].astype(int), V[t0:]
    i = np.arange(len(a))
    leg, salva, bol, dp, db = (np.array([f[k] for f in F]) for k in range(5))
    lejos, quedan = (np.array([f[k] for f in F]) for k in (5, 6))
    sim, atr, nuevo = (np.array([y[k] for y in Y]) for k in (0, 1, 4))
    atr, nuevo = atr.astype(bool), nuevo.astype(bool)
    R = {"intentos": int(nuevo.sum())}
    red = json.loads(str(z["red"]))
    # elige
    R["contra la pared"], R["quieta"] = float((~leg[i, a]).mean()), float((a == 0).mean())
    dec = (salva.max(1) >= BUENO) & ((salva < MALO) & leg).any(1)
    fatal = (salva[i, a] < MALO)
    R["decisivos"], R["fatales"] = float(dec.mean()), float(fatal[dec].mean())
    R["fatales al azar"] = float(np.where(leg, salva < MALO, (salva[:, :1] < MALO))[dec].mean())
    for d in (1, 2, 3, 4):
        q = dec & (lejos == d)
        R[f"fatales, a {d}"] = float(fatal[q].mean()) if q.any() else float("nan")
        R[f"n, a {d}"] = int(q.sum())
    q = (lejos > 4) & bol.any(1)
    R["come la de al lado, sin apuro"], R["al azar"] = float(bol[i, a][q].mean()), float(bol[q].mean())
    q = (lejos > 4) & ~bol.any(1)
    me = db.min(1)
    R["se acerca a la más cercana, sin apuro"], R["se acerca, al azar"] = float((db[i, a] == me)[q].mean()), float((db[q] == me[q, None]).mean())
    q = lejos <= 3
    R["se aleja, si está a 3 o menos"], R["se aleja, al azar"] = float((dp[i, a] > lejos)[q].mean()), float((dp > lejos[:, None])[q].mean())
    # espera: el error que sigue a cada acto
    R["V con bolita al lado"], R["V sin"] = float(V[bol.any(1)].mean()), float(V[~bol.any(1)].mean())
    for d in (1, 2, 3, 5, 8):
        R[f"V a {d}"] = float(V[lejos == d].mean()) if (lejos == d).any() else float("nan")
    R["V, desvío"] = float(V.std())
    seg = salva.max(1)
    R["V ordena: perdida contra a salvo"] = auc(V, seg >= BUENO) if (seg < MALO).any() else float("nan")
    # V del paso siguiente, según si el acto fue fatal
    sig = np.append(V[1:], np.nan)
    ok = dec & ~nuevo & ~np.isnan(sig)
    R["V siguiente separa bueno de fatal"] = auc(sig[ok], ~fatal[ok])
    R["cambio de V tras un fatal"], R["cambio de V tras un bueno"] = float((sig - V)[ok & fatal].mean()), float((sig - V)[ok & ~fatal].mean())
    # qué siente al ser atrapada: el premio de ese paso y lo que espera del intento nuevo, que vuelve a tener todas las bolitas
    g, H = Genoma.defecto().valores(), Homeostasis(Genoma.defecto().valores())
    E = np.append(cfg.E0, z["E"])[t0:t0 + len(a) + 1]
    Dn = np.array([H.D(float(e), 0.0, 0.0) for e in E])
    r = g.g_recompensa * np.minimum(Dn[:-1] - Dn[1:], Dn[:-1])
    b = np.array([y[3] for y in Y]) > 0
    for n, q in (("la atrapan", atr), ("come", b & ~nuevo), ("nada", ~b & ~nuevo)):
        q = q & ~np.isnan(sig)
        R[f"premio cuando {n}"], R[f"error cuando {n}"] = float(r[q].mean()), float((r + 0.97 * sig - V)[q].mean())
    q = atr & ~np.isnan(sig)
    R["V antes de ser atrapada"], R["V del intento nuevo"] = float(V[q].mean()), float(sig[q].mean())
    # qué la atrapa
    M = np.nonzero(atr)[0]
    pasos, modo = [], {"se le tira encima": 0, "quieta o contra la pared": 0, "se acerca": 0, "huye tarde o arrinconada": 0}
    for j in M:
        b = j
        while b > 0 and not nuevo[b - 1] and salva[b].max() < BUENO:
            b -= 1
        pasos.append(j - b)
        modo["se le tira encima" if dp[j, a[j]] == 0 else "quieta o contra la pared" if not leg[j, a[j]] or a[j] == 0 else "se acerca" if dp[j, a[j]] < lejos[j] else "huye tarde o arrinconada"] += 1
    R["pasos del error a la muerte"] = float(np.mean(pasos)) if pasos else float("nan")
    R.update({f"muere: {k}": v / max(1, len(M)) for k, v in modo.items()})
    R["bolitas al morir"] = float(m.total - quedan[M].mean()) if len(M) else float("nan")
    R["_"] = {"X": np.array(X, np.float32), "sim": sim, "red": red, "lejos": lejos, "a": a, "salva": salva}
    return R


def predice(R: dict) -> dict:
    """La salida de la red con los pesos del final, contra lo que se puede saber."""
    from bioelastic.mundo.cerebro import _RedH3c
    X, s = R["_"]["X"], R["_"]["sim"]
    red = _RedH3c([X.shape[1], 32, 32, 4], 0.1, 0, salida="logodds")
    for l in (1, 2, 3):
        red.W[l][...] = np.array(R["_"]["red"]["W"][l - 1]).reshape(red.W[l].shape)
        red.b[l][...] = R["_"]["red"]["b"][l - 1]
    y = np.array([red.forward(x)[-1][:4] for x in X[-4000:]])
    s = s[-4000:]
    v = s >= 0
    ult = X[-4000:][:, 14 + 26:14 + 30]
    return {"acierta el próximo paso del otro": float((y.argmax(1) == s)[v].mean()), "seguir derecho": float((ult.argmax(1) == s)[v & (ult.sum(1) > 0)].mean()),
            "el más común": float(np.bincount(s[v]).max() / v.sum()), "ocultas que cambian (desvío medio)": float(np.std([np.concatenate(red.forward(x)[1:3]) for x in X[-1000:]], 0).mean())}


if __name__ == "__main__":
    c, T, S = sys.argv[1], int(sys.argv[2]), [int(x) for x in sys.argv[3].split(",")]
    F = []
    for s in S:
        r = mirar(c, T, s, *map(float, sys.argv[4:5]))
        r.update(predice(r))
        r.pop("_")
        F.append(r)
        print(c, s, {k: round(v, 3) for k, v in r.items()}, flush=True)
    for k in F[0]:
        print(f"  {k:42s}" + " ".join(f"{f[k]:8.3f}" for f in F))
