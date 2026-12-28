"""La vara externa: DQN, PPO, AC(lambda) y stream AC(lambda) en los mundos de la red, con la misma entrada y los mismos pasos.
Los aprendices están en nucleo/rivales (Rust). Criterios: experiments/vara_criterios.json.

    python experiments/rivales.py validar [algo,...]          contra lo publicado, con la observación de Gymnasium y los ajustes de rl-zoo
    python experiments/rivales.py tamiz|final|elegir [algo,...]   el piloto que elige los ajustes
    python experiments/rivales.py medir primera|ampliacion    las vidas de los rivales con los ajustes elegidos; retoma
    python experiments/rivales.py red primera|ampliacion      las de la red vigente, con su default y en las mismas semillas; retoma
    python experiments/rivales.py leer                        la red contra cada rival, mundo por mundo
"""
from __future__ import annotations

import dataclasses
import functools
import json
import pathlib
import shutil
import subprocess
import sys

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RAIZ), str(RAIZ / "experiments")]
from bioelastic.mundo import acrobot, atrapar, breakout, carro, montana, pong  # noqa: E402
from bioelastic.mundo.nucleo import _bases, _numeros  # noqa: E402

C = json.loads((RAIZ / "experiments" / "vara_criterios.json").read_text())
SAL = RAIZ / "results" / "vara"
CFG = {"carro": carro.ConfigCarro, "montana": montana.ConfigMontana, "acrobot": acrobot.ConfigAcrobot, "atrapar": atrapar.ConfigAtrapar,
       "pong": pong.ConfigPong, "breakout": breakout.ConfigBreakout}
_BIN = None


def binario() -> str:
    """Compila si hace falta y devuelve el programa."""
    global _BIN
    if _BIN is None:
        d = RAIZ / "nucleo" / "rivales"
        cargo = shutil.which("cargo") or str(pathlib.Path.home() / ".cargo" / "bin" / "cargo")
        subprocess.run(["nice", cargo, "build", "--release", "--quiet", "-j1"], cwd=d, check=True)
        _BIN = str(d / "target" / "release" / "rivales")
    return _BIN


def correr(pedidos: list[dict]) -> list[dict]:
    e = "\n".join(json.dumps(p, default=_numeros) for p in pedidos)
    s = subprocess.run(["nice", binario()], input=e, capture_output=True, text=True, check=True).stdout.splitlines()
    R = [json.loads(x) for x in s]
    for p, r in zip(pedidos, R, strict=True):
        if "error" in r:
            raise RuntimeError(r["error"])
    return R


def guardar(f: pathlib.Path, d) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    f.with_suffix(".tmp").write_text(json.dumps(d, ensure_ascii=False))
    f.with_suffix(".tmp").replace(f)


def suelta(mundo: str, agente: dict, semilla: int, pasos: int, examen: int = 0, trato: dict | None = None, cfg=None, **kw) -> dict:
    return {"suelta": {"mundo": {"tipo": mundo, "cfg": dataclasses.asdict(cfg or CFG[mundo]())}, "semilla": semilla, "agente": agente, "pasos": pasos,
                       "examen": examen, "trato": trato or {"premio": "juego", "simbolo": False}, **kw}}


def desafios(guion: list[dict], por_nombre: dict[str, dict], agente: dict, semilla: int, examen: int = 4000, trato: dict | None = None,
             ojo: str = "comun") -> dict:
    return {"desafios": {"guion": guion, "desafios": [{**v, "nombre": k} for k, v in por_nombre.items()], "bases": _bases(), "ojo_propio": ojo == "propio",
                         "semilla": semilla, "agente": agente, "examen": examen, "trato": trato or {"premio": "juego", "simbolo": False}}}


# ---------------------------------------------------------------------- validación contra lo publicado
def _dqn(**k):
    return {"algo": "dqn", "ocultas": [256, 256], **k}


def _ppo(**k):
    return {"algo": "ppo", "ocultas": [64, 64], "lr": 3e-4, "entropia": 0.0, "recorte": 0.2, "lote": 64, **k}


S24 = {"algo": "stream", "ocultas": [128, 128], "gamma": 0.99, "lam": 0.8, "entropia": 0.01, "rala": 0.9, "paso": {"obgd": {"lr": 1.0, "kappa_pi": 3.0, "kappa_v": 2.0}}}
S26 = {"algo": "stream", "ocultas": [128, 128], "gamma": 0.99, "lam": 0.8, "entropia": 0.2, "rala": 0.95, "paso": {"maximo": {"lr_pi": 1e-4, "lr_v": 3e-4, "beta": 0.99995}}}
# ajustes de rl-baselines3-zoo (d802099a), y cifra publicada en su benchmark.md
ZOO = {
    "dqn": {"carro": (_dqn(lr=2.3e-3, lote=64, memoria=50_000, inicio=1000, gamma=0.99, objetivo=10, cada=256, ajustes=128, eps_pasos=8000, eps_fin=0.04), 50_000, 1, 500.0),
            "acrobot": (_dqn(lr=6.3e-4, lote=128, memoria=50_000, inicio=0, gamma=0.99, objetivo=250, cada=4, ajustes=4, eps_pasos=12_000, eps_fin=0.1), 100_000, 1, -76.639),
            "montana": (_dqn(lr=4e-3, lote=128, memoria=10_000, inicio=1000, gamma=0.98, objetivo=600, cada=16, ajustes=8, eps_pasos=24_000, eps_fin=0.07), 120_000, 1, -100.849)},
    "ppo": {"carro": (_ppo(tramo=32, lote=256, lam=0.8, gamma=0.98, epocas=20, lr=1e-3, lineal=1e5), 100_000, 8, 500.0),
            "acrobot": (_ppo(tramo=256, lam=0.94, gamma=0.99, epocas=4, normaliza=True), 1_000_000, 16, -73.506),
            "montana": (_ppo(tramo=16, lam=0.98, gamma=0.99, epocas=4, normaliza=True), 1_000_000, 16, -110.423)},
    "stream24": {m: (S24, 500_000, 1, None) for m in ("carro", "acrobot", "montana")},
    "stream26": {m: (S26, 500_000, 1, None) for m in ("carro", "acrobot", "montana")},
}


def validar(algos=(), semillas=range(83000, 83003), mundos=()) -> None:
    """Una corrida por archivo; retoma."""
    for al in algos or ZOO:
        for m, (ag, T, copias, publicado) in ZOO[al].items():
            if mundos and m not in mundos:
                continue
            R = []
            for s in semillas:
                f = SAL / "validacion" / f"{al}_{m}_{s}.json"
                if not f.exists():
                    r = correr([suelta(m, ag, s, T, 20_000, crudo=True, copias=copias)])[0]
                    guardar(f, {"agente": ag, "pasos": T, "copias": copias, "publicado": publicado,
                                **{x: float(np.mean([e[2] for e in r["examen"][x]["episodios"]])) for x in ("mejor", "azar")}})
                R.append(json.loads(f.read_text()))
            print(f"{al:9s} {m:8s} publicado {publicado}  elige lo mejor {[round(r['mejor'], 1) for r in R]}  con su azar {[round(r['azar'], 1) for r in R]}", flush=True)


def validar_numpy(semillas=range(83010, 83020)) -> None:
    """Contra los DQN y AC(lambda) en NumPy del repositorio (README 6.21): la misma entrada, los mismos ajustes y pasos; retorno de los últimos 100 episodios."""
    q = dict(algo="dqn", ocultas=[128], gamma=0.99, memoria=100_000, lote=32, objetivo=1000, inicio=1000, eps_fin=0.1, cada=1, ajustes=1)
    a = dict(algo="acl", ocultas=[128], lam=0.8, gamma=0.99, entropia=0.01)
    for n, m, k, T, antes in (("dqn", "carro", {**q, "lr": 1e-3, "eps_pasos": 10_000.0}, 50_000, [126.4, 158.1, 189.8]),
                              ("acl", "carro", {**a, "alfa": 2.0 ** -10}, 50_000, [250.9, 272.8, 294.7]),
                              ("dqn", "montana", {**q, "lr": 3e-4, "eps_pasos": 20_000.0}, 100_000, [-146.5, -142.3, -138.1])):
        R = []
        for s in semillas:
            f = SAL / "validacion" / f"numpy_{n}_{m}_{s}.json"
            if not f.exists():
                guardar(f, {"retorno": float(np.mean([e[2] for e in correr([suelta(m, k, s, T)])[0]["episodios"][-100:]]))})
            R.append(json.loads(f.read_text())["retorno"])
        print(f"{n} {m}: NumPy {antes[1]} [{antes[0]}, {antes[2]}]; acá {np.mean(R):.1f} ± {1.96 * np.std(R, ddof=1) / len(R) ** 0.5:.1f}", flush=True)


# ---------------------------------------------------------------------- los mundos y lo que se mide, igual para la red y para los rivales
GUIONES, SUELTOS = list(C["guiones"]), list(C["sueltos"])
MUNDOS = [*GUIONES, "elegir", *SUELTOS]
TAMIZ = ["secuencia", "familia_muda", "montana", "acrobot", "pong"]


def guion(nombre: str, semilla: int) -> tuple[list[dict], dict]:
    """La vida, y los desafíos por nombre para el examen."""
    import exp_desafios as X
    return X.guion(nombre, semilla, C), C["desafios"]


def vidas_elegir(s: int) -> dict[str, list[dict]]:
    """Las diez vidas de atrapar y esquivar: la experiencia, si hay, y el tercero."""
    a, e = ("a", "b") if s % 2 else ("b", "a")
    d = lambda n: {**C["desafios"][n], "nombre": n}  # noqa: E731
    A, S = d(f"atrapar en {a}"), d(f"esquivar en {e}")
    de = {"nueva": [], "A": [A], "S": [S], "AS": [A, S], "SA": [S, A]}
    return {f"{k} -> {n}": [*v, d(n)] for n in ("atrapar'", "esquivar'") for k, v in de.items()}


def hasta(f: dict) -> float:
    return float(f["pasos"] - f["quedarse"] if f["domina"] else C["desafios"][f["nombre"]]["tope"])


def medir_guion(m: str, r: dict) -> dict:
    n = len(C["guiones"][m]["fases"])
    F, V, sabe = r["fases"][:n], r["fases"][n:], {k: v["acierto"] for k, v in r["sabe_final"].items()}
    out = {"domina": sum(map(hasta, F)), "tope": float(sum(C["desafios"][f["nombre"]]["tope"] for f in F)), "llega": float(all(f["domina"] for f in F)),
           "sabe": float(np.mean(list(sabe.values()))), "conserva": sabe[F[0]["nombre"]], "ultima": hasta(F[-1])}
    if V:
        out |= {"conserva": float(np.mean([f["acierto"] for f in V])), "siempre": float(np.mean([f["acierto"] >= 0.95 for f in V]))}
    return out


def medir_elegir(R: dict[str, dict]) -> dict:
    """p100 de cada llegada al tercero, y pasos hasta dominarlo."""
    p = {k: float(np.mean([int(x) for x in r["fases"][-1]["intentos"][:100]])) for k, r in R.items()}
    de = {"atrapar'": ("A", "S", "SA", "AS"), "esquivar'": ("S", "A", "AS", "SA")}
    out = {}
    for n, k in de.items():
        out |= {f"{n} {q}": p[f"{x} -> {n}"] for q, x in zip(("techo", "piso", "ayuda ultima", "estorba ultima"), k)} | {f"{n} nueva": p[f"nueva -> {n}"]}
    dos = [r["fases"] for k, r in R.items() if k[1] in "AS" and k[0] in "AS"]
    return out | {"domina": float(np.mean([hasta(f[-1]) for f in dos])), "tope": 40000.0,
                  "sabe": float(np.mean([out[f"{n} {q} ultima"] for n in de for q in ("ayuda", "estorba")]))}


def medir_suelto(m: str, r: dict, limite: int | None) -> dict:
    q = C["sueltos"][m]
    base, T = m.removesuffix("_lenta"), q["pasos"]
    if m == "breakout":                      # no hay intentos que salgan bien o mal: se mide cuántos ladrillos rompe
        R, meta = np.array([[e[1], e[2]] for e in r["episodios"]]), q["meta"]
        media = np.convolve(R[:, 1], np.ones(100) / 100, "valid") if len(R) >= 100 else np.zeros(1)
        ya = np.flatnonzero(media >= meta)
        ex = {x: float(np.mean([e[2] for e in r["examen"][x]["episodios"]] or [0.0])) for x in ("mejor", "azar")}
        return {"domina": float(R[ya[0] + 99, 0]) if len(ya) else float(T), "tope": float(T), "llega": float(len(ya) > 0), "retorno": float(media[-1]),
                "sabe": min(1.0, ex["mejor"] / q["techo"]), "ladrillos_mejor": ex["mejor"], "ladrillos_azar": ex["azar"]}

    def intentos(x):
        if base == "pong":
            return [(e[0], e[1] == 1) for e in x["eventos"]]
        ok = {"carro": lambda e: not e[4] and e[3] >= limite, "atrapar": lambda e: e[2] > 0}.get(base, lambda e: e[4])
        return [(e[1], bool(ok(e))) for e in x["episodios"]]
    I = intentos(r)
    if base == "pong":                       # sostener se mide con la dificultad fija; el nivel, después
        T = 50_000
        I = [x for x in I if x[0] <= T]
    c, k = 0, None
    for i, (_, x) in enumerate(I):
        c = c + 1 if x else 0
        if c == q["racha"]:
            k = i
            break
    fin = [x for t, x in I if t > 0.8 * T]
    out = {"domina": float(T if k is None else I[k][0]), "tope": float(T), "llega": float(k is not None), "final": float(np.mean(fin)) if fin else 0.0,
           "tras_dominar": float(np.mean([x for _, x in I[k + 1:]])) if k is not None and k + 1 < len(I) else 0.0}
    out["siempre"] = float(out["final"] >= 0.95)
    for x, n in (("mejor", "sabe"), ("azar", "sabe_azar")):
        out[n] = float(np.mean([y for _, y in intentos(r["examen"][x])] or [0.0]))
    if base == "pong":
        out["nivel"] = float(r["nivel_final"])
    else:
        out["retorno"] = float(np.mean([e[2] for e in r["episodios"][-100:]])) if r["episodios"] else 0.0
    return out


def puntaje(x: dict) -> float:
    return float(np.mean([1 - x["domina"] / x["tope"], x["sabe"], x.get("conserva", x.get("siempre", x["sabe"]))]))


# ---------------------------------------------------------------------- los rivales
def cfg_suelto(m: str):
    if m == "pong":
        return dataclasses.replace(pong.ConfigPong(), evolucion_desde=50_000)
    return montana.ConfigMontana(lentitud=4) if m == "montana_lenta" else CFG[m]()


def vida(m: str, k: dict, s: int) -> dict:
    """k: {agente, trato}."""
    if m in SUELTOS:
        q, cfg = C["sueltos"][m], cfg_suelto(m)
        r = correr([suelta(m.removesuffix("_lenta"), k["agente"], s, q["pasos"], q["examen"], k["trato"], cfg)])[0]
        out = medir_suelto(m, r, getattr(cfg, "limite", None))
    elif m == "elegir":
        V = vidas_elegir(s)
        R = dict(zip(V, correr([desafios(g, C["desafios"], k["agente"], s, 0, k["trato"]) for g in V.values()])))
        r, out = R["AS -> atrapar'"], medir_elegir(R)
    else:
        r = correr([desafios(*guion(m, s), k["agente"], s, C["examen"], k["trato"])])[0]
        out = medir_guion(m, r)
    return {**out, "cuentas_por_paso": r["cuentas_por_paso"], "numeros": r["numeros"]}


GAMMAS = [0.95, 0.98, 0.99, 0.995]
GRILLA = {
    "dqn": dict(lr=[1e-4, 3e-4, 1e-3, 3e-3], ocultas=[[64], [128], [64, 64], [128, 128]], gamma=GAMMAS, memoria=[2000, 10_000, 50_000, 200_000], lote=[32, 64],
                objetivo=[100, 500, 1000], inicio=[500, 1000], eps_fin=[0.01, 0.05, 0.1], eps_pasos=[5000.0, 20_000.0], cada=[1, 4], ajustes=[1], doble=[False, True],
                n_pasos=[1, 3, 5]),
    "ppo": dict(lr=[1e-4, 3e-4, 1e-3, 3e-3], ocultas=[[64], [64, 64], [128, 128]], gamma=GAMMAS, lam=[0.8, 0.9, 0.95, 0.98], tramo=[128, 256, 512, 1024], epocas=[4, 10, 20],
                lote=[32, 64, 128], recorte=[0.1, 0.2, 0.3], entropia=[0.0, 0.001, 0.01, 0.03], normaliza=[False, True]),
    "acl": dict(alfa=[2.0 ** -k for k in (12, 11, 10, 9, 8)], ocultas=[[64], [128], [256]], lam=[0.8, 0.9, 0.95], gamma=GAMMAS, entropia=[0.001, 0.01, 0.03, 0.1]),
    "stream": dict(ocultas=[[64, 64], [128, 128]], lam=[0.8, 0.9, 0.95], gamma=GAMMAS, entropia=[0.003, 0.01, 0.05, 0.2], rala=[0.9, 0.95],
                   paso=[{"obgd": {"lr": 1.0, "kappa_pi": a, "kappa_v": b}} for a, b in ((3.0, 2.0), (2.0, 1.5), (6.0, 4.0))]
                   + [{"maximo": {"lr_pi": k * 1e-4, "lr_v": k * 3e-4, "beta": 0.99995}} for k in (0.3, 1.0, 3.0, 10.0)]),
}
CONOCIDAS = {
    "dqn": [dict(lr=3e-4, ocultas=[64], gamma=0.95, memoria=10_000, lote=32, objetivo=100, inicio=500, eps_fin=0.01, eps_pasos=5000.0, cada=1, ajustes=1),
            dict(lr=1e-3, ocultas=[128], gamma=0.99, memoria=100_000, lote=32, objetivo=1000, inicio=1000, eps_fin=0.1, eps_pasos=20_000.0, cada=1, ajustes=1),
            dict(lr=6.3e-4, ocultas=[256, 256], gamma=0.99, memoria=50_000, lote=128, objetivo=250, inicio=0, eps_fin=0.1, eps_pasos=12_000.0, cada=4, ajustes=4)],
    "ppo": [dict(lr=1e-3, ocultas=[64], gamma=0.95, lam=0.95, tramo=128, epocas=10, lote=32, recorte=0.2, entropia=0.01),
            dict(lr=3e-4, ocultas=[64, 64], gamma=0.99, lam=0.95, tramo=2048, epocas=10, lote=64, recorte=0.2, entropia=0.0)],
    "acl": [dict(alfa=2.0 ** -10, ocultas=[128], lam=0.8, gamma=0.99, entropia=0.01)],
    "stream": [{k: v for k, v in x.items() if k != "algo"} for x in (S24, S26)],
}
TRATOS = [{"premio": p, "simbolo": s} for p in ("juego", "intento") for s in (False, True)]


@functools.lru_cache(None)
def candidatas(algo: str) -> list[dict]:
    """Las conocidas, con el trato de siempre, y las sorteadas, con un trato sorteado."""
    rng = np.random.default_rng([83, list(GRILLA).index(algo)])
    K = [{"agente": {"algo": algo, **x}, "trato": TRATOS[0]} for x in CONOCIDAS[algo]]
    while len(K) < C["piloto"]["candidatas"]:
        x = {q: v[int(rng.integers(len(v)))] for q, v in GRILLA[algo].items()}
        k = {"agente": {"algo": algo, **x}, "trato": TRATOS[int(rng.integers(4))]}
        if k not in K:
            K.append(k)
    return K


def una(etapa: str, algo: str, i: int, m: str, s: int) -> dict:
    f = SAL / etapa / m / f"{algo}_{i:02d}" / f"s{s}.json"
    if not f.exists():
        guardar(f, vida(m, candidatas(algo)[i], s))
    return json.loads(f.read_text())


def etapa(nombre: str, algos=()) -> dict:
    """{rival: {i: {mundo: puntaje}}}."""
    out = {}
    for al in algos or GRILLA:
        ks, mundos = (range(C["piloto"]["candidatas"]), TAMIZ) if nombre == "tamiz" else (pasan(al), MUNDOS)
        P = {i: {m: float(np.mean([puntaje(una(nombre, al, i, m, s)) for s in range(*C["piloto"]["semillas"][nombre])])) for m in mundos} for i in ks}
        out[al] = P
        for i in sorted(P, key=lambda i: -np.mean(list(P[i].values()))):
            print(f"{nombre} {al} {i:02d} {np.mean(list(P[i].values())):.3f}", {m: round(v, 3) for m, v in P[i].items()}, flush=True)
    return out


def pasan(al: str) -> list[int]:
    P = etapa("tamiz", [al])[al]
    S = set(sorted(P, key=lambda i: -np.mean(list(P[i].values())))[:6])
    for m in TAMIZ:
        S |= set(sorted(P, key=lambda i: -P[i][m])[:2])
    return sorted(S)


def elegir(algos=()) -> dict:
    E = {}
    for al, P in etapa("final", algos).items():
        uno = max(P, key=lambda i: np.mean(list(P[i].values())))
        E[al] = {"una_sola": uno, "por_mundo": {m: max(P, key=lambda i: P[i][m]) for m in MUNDOS}, "configuraciones": {i: candidatas(al)[i] for i in P}}
    guardar(SAL / "elegidas.json", E)
    return E


# ---------------------------------------------------------------------- la red
def vida_red(m: str, s: int) -> dict:
    """La red vigente con su default: la misma vida, medida con las mismas funciones. Los juegos sueltos piden el examen final de nucleo.vida."""
    import exp_desafios as X

    from bioelastic.mundo import nucleo
    if m == "breakout":
        raise NotImplementedError("la red vive Breakout en Python: experiments/exp_bateria.py")
    if m in SUELTOS:
        q, cfg = C["sueltos"][m], cfg_suelto(m)
        r = nucleo.vida(m.removesuffix("_lenta"), s, q["pasos"], cfg=cfg, examen=q["examen"])
        return {**medir_suelto(m, r, getattr(cfg, "limite", None)), "sinapsis_por_paso": r["sinapsis_por_paso"]}
    if m == "elegir":
        V = vidas_elegir(s)
        return medir_elegir(dict(zip(V, nucleo.vidas_desafios([nucleo.pedido_desafios(g, len(g), C["desafios"], s) for g in V.values()]))))
    g, d = guion(m, s)
    return medir_guion(m, nucleo.vidas_desafios([nucleo.pedido_desafios(g, len(C["guiones"][m]["fases"]), d, s, cerebro=X.CONDICIONES.get("default"), examen=C["examen"])])[0])


def medir_red(tanda: str) -> None:
    for s in range(*C["medicion"]["semillas"][tanda]):
        for m in MUNDOS:
            f = SAL / "medicion" / m / "red" / f"s{s}.json"
            if m != "breakout" and not f.exists():
                guardar(f, vida_red(m, s))
        print("semilla", s, flush=True)


def leer() -> dict:
    """Por mundo y rival: la diferencia pareada en domina, sabe y conserva, a favor de la red si es positiva, y el veredicto de la regla."""
    from exp_desafios import ic
    E, out = json.loads((SAL / "elegidas.json").read_text()), {}
    vidas = lambda d: {int(f.stem[1:]): json.loads(f.read_text()) for f in d.glob("s*.json")}  # noqa: E731
    for m in MUNDOS:
        A = vidas(SAL / "medicion" / m / "red")
        for al, e in E.items():
            for forma, i in (("por_mundo", e["por_mundo"][m]), ("una_sola", e["una_sola"])):
                B = vidas(SAL / "medicion" / m / f"{al}_{i:02d}")
                S = sorted(set(A) & set(B))
                if len(S) < 2:
                    continue
                r = {"n": len(S)}
                for q in ("domina", "sabe", "conserva"):
                    if q in A[S[0]] and q in B[S[0]]:
                        d = np.array([A[s][q] - B[s][q] for s in S]) * (-1 if q == "domina" else 1)
                        r[q] = {"red": float(np.mean([A[s][q] for s in S])), "rival": float(np.mean([B[s][q] for s in S])), "ic": ic(d, C["medicion"]["confianza"])}
                gana, pierde = [q for q in r if q != "n" and r[q]["ic"][0] > 0], [q for q in r if q != "n" and r[q]["ic"][1] < 0]
                r["veredicto"] = "supera" if gana and not pierde else "pierde" if pierde and not gana else "gana y pierde" if gana else "sin diferencia demostrada"
                out[f"{m} | {al} | {forma}"] = r
                print(f"{m:14s} {al:6s} {forma:9s} n {r['n']:3d} {r['veredicto']:26s}", " · ".join(
                    f"{q} {r[q]['red']:.4g} contra {r[q]['rival']:.4g} [{r[q]['ic'][0]:+.3g}, {r[q]['ic'][1]:+.3g}]" for q in ("domina", "sabe", "conserva") if q in r))
    guardar(SAL / "veredicto.json", out)
    return out


def medir(tanda: str) -> None:
    E = json.loads((SAL / "elegidas.json").read_text())
    for s in range(*C["medicion"]["semillas"][tanda]):
        for al, e in E.items():
            for m in MUNDOS:
                for i in sorted({e["una_sola"], e["por_mundo"][m]}):
                    una("medicion", al, i, m, s)
        print("semilla", s, flush=True)


if __name__ == "__main__":
    que, algos = sys.argv[1], sys.argv[2].split(",") if len(sys.argv) > 2 else ()
    if que == "validar":
        validar(algos)
    elif que == "validar_numpy":
        validar_numpy()
    elif que in ("tamiz", "final"):
        etapa(que, algos)
    elif que == "elegir":
        elegir(algos)
    elif que == "leer":
        leer()
    else:
        {"medir": medir, "red": medir_red}[que](sys.argv[2])
