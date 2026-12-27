"""Diagnóstico previo de la curiosidad por progreso (README, Curiosidad por progreso). Descriptivo, en semillas
piloto desde 200, antes de construir la pieza. La vida es la del default y las señales solo la leen: no la cambian.

Pregunta: con el default, ¿el progreso de la anticipación existe, se mide con señal suficiente y apunta a
lugares útiles en MountainCar? ¿Es casi nulo en Pong y CartPole una vez aprendidos?

Señales, todas locales. El error E de anticipar es
  simbolo    1 - p del símbolo que llegó, con la predicción de la propia red (lo que el default ya anticipa)
  entrada    |x' - x^'|^2 / |x'|^2, con x^' = W [x; acto], un modelo directo lineal de la entrada completa que
             aprende con la regla delta local normalizada (tasa eta)
El progreso por zona: cada línea sensorial lleva dos medias de E, una rápida y una lenta, con el reloj de sus
propias visitas (tau_r y tau_l), y LP(x) = suma x_i (lenta_i - rápida_i) / suma x_i. Tres formas de nacer:
  uno        las medias nacen en 1, «no sé nada»: una zona sin visitar paga al conocerla, aunque el error ya sea
             bajo ahí por generalización
  constante  lo mismo, con E fijo en su media de la vida: solo queda el transitorio de nacer en 1, un conteo de
             visitas. Es el control: lo que «uno» comparte con él es novedad, no progreso
  visto      las medias sin sesgo de nacimiento (num / den): solo cuenta la mejora medida. Es el progreso
  antes      como «visto», leído antes de que llegue el error de este paso: lo que la zona viene mejorando, sin la
             suerte de este instante
Nulo exacto, `congelada`: la misma vida leída por la red final, que ya no aprende. Su progreso verdadero es cero:
lo que la señal marque ahí es mezcla de situaciones distintas dentro de una zona, no aprendizaje.

Con `montana_explora`, las mismas señales sobre vidas que sí recorren la montaña (C sin el premio del nacimiento,
6.28): contesta si en el terreno nuevo hay algo que aprender, que el default no podría mostrar porque no llega.

    python experiments/diag_progreso.py correr {montana|montana_explora|carro|pong|breakout} A-B
    python experiments/diag_progreso.py informe
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RAIZ), str(RAIZ / "experiments")]

import exp_curiosidad as C  # noqa: E402
from bioelastic.mundo import montana as MC  # noqa: E402
from bioelastic.mundo import pong as PG  # noqa: E402

SALIDA = RAIZ / "results" / "progreso" / "diagnostico"
PASOS = {"pong": 50000, "carro": 50000, "montana": 100000, "breakout": 200000}
TAUS = ((10, 100), (30, 300), (100, 1000))
NACER = ("uno", "constante", "visto", "antes")
ETAS = (0.3,)
BANDAS = (0.0, 0.05, 0.15, 0.4, 1.0, 9.0)      # energía mecánica del auto: 0 en el fondo, 1 en la meta


def vida(mundo: str, s: int, version: str = "default") -> dict:
    """Una vida con lo que la red percibe, su acto, su error de anticipación, |delta| y lo que mide el mundo."""
    P = PASOS[mundo]
    reg = {k: [] for k in ("x", "a", "err", "valido", "delta", "util", "s")}
    if mundo == "pong":
        cfg = C.cfg_pong("pong8", 10**9)
        ag = PG.AgentePong(cfg, s, version)
    else:
        mod, Cfg, Mundo = C.JUEGOS[mundo]
        m = Mundo(Cfg(), s)
        ag = C.AgenteCerebro(mod.Interfaz, s, version)
    red = ag.red
    res0, apr0 = red.resultado, red.aprender

    def resultado(sim, valido, nec, E=None):
        reg["err"].append(1.0 - float(red.pred[int(sim)]))
        reg["valido"].append(bool(valido))
        reg["s"].append(int(sim))
        res0(sim, valido, nec, E=E)

    def aprender(d, g):
        reg["delta"].append(abs(float(d)))
        apr0(d, g)

    red.resultado, red.aprender = resultado, aprender
    orig = ag.paso

    def paso(o):
        a = orig(o)
        reg["x"].append(red._x_prev.astype(np.float32).copy())
        reg["a"].append(a)
        reg["util"].append(MC.potencial(o.x, o.v) if mundo == "montana" else 0.0)
        return a

    ag.paso = paso
    if mundo == "pong":
        PG.jugar(ag, cfg, s, P, serie=C.SERIE_PONG)
    else:
        o = m.observar()
        for _ in range(P):
            a = ag.paso(o)
            o = m.paso(a, ag.spikes, ag.sinapsis)
    out = {k: np.array(v) for k, v in reg.items()}
    # la red final, congelada, sobre la misma vida
    e = out["x"]
    r = red.red
    for l in range(1, r.L + 1):
        e = 1.0 / (1.0 + np.exp(-(r.gain * (e @ r.W[l].T + r.b[l]) - 2.0)))
    p = (e[:, :4] + red.eps_pred) / (e[:, :4].sum(1, keepdims=True) + 4 * red.eps_pred)
    fin = np.ones(len(p))
    fin[1:] = 1.0 - p[np.arange(len(p) - 1), out["s"][1:]]
    out["err_congelada"] = fin
    return out


def error_entrada(X: np.ndarray, A: np.ndarray, eta: float) -> np.ndarray:
    """E[t]: el error, antes de aprender, de anticipar X[t] desde X[t-1] y el acto."""
    na = int(A.max()) + 1
    Z = np.concatenate([X, np.eye(na, dtype=np.float32)[A]], 1)
    W = np.zeros((X.shape[1], Z.shape[1]), np.float32)
    E = np.ones(len(X))
    for t in range(1, len(X)):
        z = Z[t - 1]
        d = X[t] - W @ z
        E[t] = min(float(d @ d) / max(float(X[t] @ X[t]), 1e-9), 1.0)
        i = np.flatnonzero(z > 1e-3)
        W[:, i] += np.outer(eta * d / float(z @ z), z[i])
    return E


def progreso(X: np.ndarray, E: np.ndarray, val: np.ndarray, tr: float, tl: float, nacer: str, mapas=()):
    """LP[t] de X[t-1], la zona donde se anticipó, después de recibir E[t]; y las tablas en los pasos `mapas`."""
    n = X.shape[1]
    if nacer == "constante":
        E = np.full(len(E), E[val].mean())
    nr, nl = np.zeros(n), np.zeros(n)            # numeradores: E filtrado desde 0
    dr, dl = np.zeros(n), np.zeros(n)            # lo mismo con E = 1: cuánto se visitó
    LP = np.zeros(len(X))
    M = {}

    def tabla():
        if nacer in ("visto", "antes"):
            v = dr > 1e-6
            return np.where(v, nl / np.maximum(dl, 1e-12) - nr / np.maximum(dr, 1e-12), 0.0)
        return (nl + 1 - dl) - (nr + 1 - dr)

    for t in range(1, len(X)):
        x = X[t - 1]
        if nacer == "antes":
            T = tabla()
        if val[t]:
            nr += x / tr * (E[t] - nr)
            nl += x / tl * (E[t] - nl)
            dr += x / tr * (1 - dr)
            dl += x / tl * (1 - dl)
        if nacer != "antes":
            T = tabla()
        LP[t] = float(x @ T) / max(float(x.sum()), 1e-9)
        if t in mapas:
            M[t] = T.copy()
    return LP, M


def novedad(X: np.ndarray) -> np.ndarray:
    """La novedad de C (6.28), sobre la misma vida: la señal que sí llevó a la red a la cima."""
    n = np.zeros(X.shape[1])
    out = np.zeros(len(X))
    for t, x in enumerate(X):
        out[t] = float((x / np.sqrt(1 + n)).sum()) / max(float(x.sum()), 1e-9)
        n += x
    return out


def spearman(a, b) -> float:
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1]) if len(a) > 2 else float("nan")


def resumen(mundo: str, d: dict) -> dict:
    X, A, U = d["x"], d["a"], d["util"]
    P = len(X)
    v1 = np.ones(P, bool)
    err = {"simbolo": (d["err"], d["valido"]), "congelada": (d["err_congelada"], d["valido"])}
    for eta in ETAS:
        err[f"entrada_{eta}"] = (error_entrada(X, A, eta), v1)
    tramos = {"0-4k": (1, 4000), "4k-20k": (4000, 20000), "20k-fin": (20000, P), "ultimo": (int(0.8 * P), P)}
    out = {"delta": {k: float(d["delta"][a:b].mean()) for k, (a, b) in tramos.items()}, "senales": {}}
    if mundo == "montana":
        g = np.array([(x, v) for x in np.linspace(-1.2, 0.5, 35) for v in np.linspace(-0.07, 0.07, 29)])
        phi = np.array([MC.potencial(x, v) for x, v in g])
        G = np.zeros((len(g), X.shape[1]))
        G[:, :MC.N_LUGAR] = np.array([MC.lugar(x, v) for x, v in g])
        out["visitas_por_banda"] = {k: np.histogram(U[a:b], BANDAS)[0].tolist() for k, (a, b) in tramos.items()}
        out["energia_max"] = float(U.max())
    sen = {}
    for nom, (E, val) in err.items():
        out.setdefault("error", {})[nom] = {k: float(E[a:b][val[a:b]].mean()) for k, (a, b) in tramos.items()}
        for tr, tl in TAUS:
            mp = (4000, 10000, 30000, 99999) if mundo == "montana" else ()
            for nac in (NACER if nom == "simbolo" else NACER[2:]) if nom != "entrada_0.3" else NACER[:3]:
                sen[f"{nom}|{tr}-{tl}|{nac}"] = progreso(X, E, val, tr, tl, nac, mp)
    sen["novedad"] = (novedad(X), {})
    for nom, (L, M) in sen.items():
        r = {}
        for k, (a, b) in tramos.items():
            z = L[a:b]
            r[k] = {"media": float(z.mean()), "abs": float(np.abs(z).mean()), "sd": float(z.std())}
            if mundo == "montana":
                u = U[a - 1:b - 1] if nom != "novedad" else U[a:b]
                q = np.quantile(u, [0.25, 0.9])
                r[k].update(rho_energia=spearman(z, u), alta=float(z[u >= q[1]].mean()), baja=float(z[u <= q[0]].mean()))
        r["mapa"] = {str(t): [float((G[f] @ m / G[f].sum(1)).mean()) for f in
                              [(phi >= lo) & (phi < hi) for lo, hi in zip(BANDAS, BANDAS[1:])]] for t, m in M.items()}
        out["senales"][nom] = r
    return out


def correr(mundo: str, semillas: list[int]) -> None:
    m = mundo.removesuffix("_explora")
    if m != mundo:
        import diag_curiosidad as DC
        C.registrar_versiones()
    for s in semillas:
        f = SALIDA / mundo / f"s{s}.json"
        if f.exists():
            continue
        if m != mundo:
            DC.poner("cu_tarde")
        r = resumen(m, vida(m, s, "default" if m == mundo else "cu"))
        C._guardar(f, r)
        print(mundo, s, "listo", flush=True)


def informe() -> None:
    from exp_bateria import ic_media
    res = {}
    for dm in sorted(p for p in SALIDA.iterdir() if p.is_dir()):
        R = [json.loads(f.read_text()) for f in sorted(dm.glob("s*.json"))]
        print(f"\n== {dm.name} n={len(R)}  delta", {k: round(float(np.mean([r['delta'][k] for r in R])), 3) for k in R[0]["delta"]})
        print("  error", {n: {k: round(float(np.mean([r["error"][n][k] for r in R])), 3) for k in v} for n, v in R[0]["error"].items()})
        if "energia_max" in R[0]:
            print("  energia max", [round(r["energia_max"], 2) for r in R], "visitas",
                  {k: np.mean([r["visitas_por_banda"][k] for r in R], 0).round().tolist() for k in R[0]["visitas_por_banda"]})
        res[dm.name] = {}
        for n in R[0]["senales"]:
            o = {}
            for k in R[0]["senales"][n]:
                if k == "mapa":
                    o[k] = {t: np.mean([r["senales"][n]["mapa"][t] for r in R], 0).tolist() for t in R[0]["senales"][n]["mapa"]}
                else:
                    o[k] = {m: ic_media([r["senales"][n][k][m] for r in R]) for m in R[0]["senales"][n][k]}
            res[dm.name][n] = o
            print(f"  {n:20s}", " | ".join(f"{k}: " + " ".join(f"{m[:5]} {v['media']:.4f}" for m, v in o[k].items())
                                          for k in o if k != "mapa"))
            for t, v in o.get("mapa", {}).items():
                print("       mapa", t, np.round(v, 4).tolist())
    C._guardar(SALIDA / "informe.json", res)


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior()         # medición cerrada: su «default» es el de entonces, sin sueño (README 6.26)
    if sys.argv[1] == "correr":
        correr(sys.argv[2], C._rango(sys.argv[3]))
    else:
        informe()
