"""Redes estándar en las mismas vidas que la red (bioelastic/mundo/rivales.py). Criterios: experiments/rivales_criterios.json; registro 6.46.

    exp_rivales.py ajustar [clase,...] [mundo] [ronda] | elegir | correr [mundo,...] | leer [mundo,...]

Ajuste: semillas propias, sorteo de configuraciones y tres rondas en que siguen las mejores. Una vida por archivo; retoma. Las vidas de la red son las del brazo
«vigente» de results/idea_central, con las mismas semillas de mundo.
"""
from __future__ import annotations

import json
import sys
import time

import exp_central as E  # noqa: I001  primero: prepara el entorno del núcleo antes de NumPy
import numpy as np

from bioelastic.mundo import acrobot, carro, montana
from bioelastic.mundo import desafios as D
from bioelastic.mundo.rivales import FORMA, PROPIOS, Rivales

X, EN, L = E.X, E.EN, E.V.L
RAIZ, SAL = E.RAIZ, E.RAIZ / "results" / "rivales"
CRIT = RAIZ / "experiments" / "rivales_criterios.json"
SUELTOS = {"carro": (carro, "MundoCarro", "ConfigCarro"), "acrobot": (acrobot, "MundoAcrobot", "ConfigAcrobot"), "montana": (montana, "MundoMontana", "ConfigMontana")}
EXAMEN = 4000


class _Guion:
    """La vida de desafíos. El intento es el episodio: +1 si acierta, -1 si falla. Sin aviso de que cambió el juego."""

    def __init__(self, m: str, s: int, premio: str):
        self.K = E.guiones(m)
        self.G = X.guion(m, s, self.K)
        self.m, self.it = D.MundoDesafios(self.G, s), D.Interfaz()
        self.s, self.o = s, self.m.observar()

    n_in, n_actos = D.Interfaz().N_SENTIDOS, D.N_ACTOS

    def x(self, a: int):
        return self.it.codificar(self.o, a)

    def paso(self, a: int):
        o = self.o = self.m.paso(a)
        return (0.0, 0.0, 0.0) if o.intento < 0 else (1.0 if o.intento else -1.0, 1.0, 0.0)


class _Suelto:
    """Un juego de Gym solo. premio «juego»: el de Gym dividido 10, y del paso en que se corta por tiempo no se aprende; «intento»: +1 al lograrlo, y -1 al caer
    o al no llegar."""

    def __init__(self, m: str, s: int, premio: str):
        mod, mundo, conf = SUELTOS[m]
        self.mod, self.cfg, self.s, self.nombre, self.premio = mod, getattr(mod, conf)(), s, m, premio
        self.m, self.it = getattr(mod, mundo)(self.cfg, s), mod.Interfaz()
        self.n_in, self.n_actos, self.T = self.it.N_SENTIDOS, self.it.N_ACTOS, L.JUEGOS[m][0]
        self.o = self.m.observar()

    def x(self, a: int):
        return self.it.codificar(self.o, a)

    def paso(self, a: int):
        o = self.o = self.m.paso(a)
        if self.premio == "intento":
            logro = o.corte if self.nombre == "carro" else o.fin
            return (1.0 if logro else -1.0, 1.0, 0.0) if o.fin or o.corte else (0.0, 0.0, 0.0)
        return o.r_juego / 10.0, float(o.fin), float(o.corte)

    def _ok(self, e) -> bool:
        return bool(not e[4] and e[3] >= self.cfg.limite) if self.nombre == "carro" else bool(e[4])

    def medir(self, ep: list, examen: list) -> dict:
        q = [self._ok(e) for e in examen]
        return {**L.dominio([self._ok(e) for e in ep], [e[1] for e in ep], self.T, L.JUEGOS[self.nombre][1]),
                "retorno": float(np.mean([e[2] for e in ep[-100:]])) if ep else float("nan"), "sabe": float(np.mean(q)) if q else 0.0}


def _premio(m: str, h: dict) -> str:
    return h.get("premio", "intento") if m in SUELTOS else "intento"


def pedido(clase: str, m: str, s: int, h: dict, registrar: int = 0) -> dict:
    """La vida, como la pide el núcleo (nucleo/tasas/src/rivales.rs)."""
    from dataclasses import asdict

    from bioelastic.mundo import nucleo
    p = {"clase": clase, "semilla": int(s), "propios": {**PROPIOS, **{k: float(v) for k, v in h.items() if k in PROPIOS}},
         **{k: h.get(k, FORMA[k]) for k in FORMA}, "por_intento": _premio(m, h) == "intento", "registrar": registrar}
    if m in SUELTOS:
        mod, _, conf = SUELTOS[m]
        return {**p, "suelto": {"tipo": m, "cfg": asdict(getattr(mod, conf)())}, "pasos": L.JUEGOS[m][0], "examen": L.EXAMEN[m]}
    K = E.guiones(m)
    G = X.guion(m, s, K)
    return {**p, "guion": G, "desafios": [{**K["desafios"][n], "nombre": n} for n in dict.fromkeys(d["nombre"] for d in G)], "bases": nucleo._bases(), "examen": EXAMEN}


def vida(clase: str, m: str, s: int, h: dict) -> dict:
    from bioelastic.mundo import nucleo
    p = pedido(clase, m, s, h)
    r = nucleo._correr(4, [p], 1, True)[0]
    if m in SUELTOS:
        W = _Suelto(m, s, "")
        return {**W.medir(r["episodios"], r["examen"]), "parametros": r["parametros"]}
    F = [{"nombre": d["nombre"], "t0": f["t0"], "t1": f["t1"], "domina": f["domina"], "pasos": f["t1"] - f["t0"], "quedarse": d.get("quedarse", 0),
          "n": len(f["intentos"]), "acierto": float(np.mean([x for _, x in f["intentos"]])) if f["intentos"] else 0.0, "intentos": "".join(str(x) for _, x in f["intentos"])}
         for d, f in zip(p["guion"], r["fases"])]
    return {"pasos": r["pasos"], "fases": F, "sabe_final": r["sabe_final"], "parametros": r["parametros"]}


def actos_en_python(clase: str, m: str, s: int, h: dict, pasos: int) -> list[int]:
    """Los primeros actos con la referencia en numpy, para comparar con el núcleo."""
    W = (_Suelto if m in SUELTOS else _Guion)(m, s, _premio(m, h))
    q = Rivales(clase, W.n_in, W.n_actos, [s], [{k: float(v) for k, v in h.items() if k in PROPIOS}], **{k: h.get(k, FORMA[k]) for k in FORMA})
    a, r, fin, corta, out = -1, 0.0, 0.0, 0.0, []
    for _ in range(pasos):
        a = int(q.actuar(W.x(-1 if fin or corta else a)[None], [r], [fin], [corta])[0])
        out.append(a)
        r, fin, corta = W.paso(a)
    return out


# ---------------------------------------------------------------------- medidas
def medidas(m: str, r: dict) -> dict:
    """Las mismas para una red externa y para la nuestra, sacadas de los intentos."""
    if m in SUELTOS:
        return {k: float(r[k]) for k in ("domina", "llega", "acierto_final", "sostiene", "retorno", "sabe")}
    K, F_ = E.guiones(m), r["fases"]
    nf = len(K["guiones"][m]["fases"])
    d = [X.hasta_dominar(f, K) for f in F_[:nf]]
    n = lambda f, k=40: float(np.mean([int(x) for x in f["intentos"][:k]])) if f["intentos"] else 0.0  # noqa: E731
    out = {"domina": float(sum(d)), "llega": float(all(f["domina"] for f in F_[:nf])), "vida": float(np.mean([int(x) for f in F_ for x in f["intentos"]])),
           **{f"sabe {k}": v["acierto"] for k, v in r["sabe_final"].items()}, "sabe": float(np.mean([v["acierto"] for v in r["sabe_final"].values()])),
           "sabe_peor": float(min(v["acierto"] for v in r["sabe_final"].values()))}
    if m == "secuencia":
        v = F_[nf:]
        out.update(visitas=float(np.mean([np.mean([f["acierto"] for f in v if f["nombre"] == x]) for x in ("carro", "bajo", "alto")])),
                   visitas_10=float(np.mean([n(f, 10) for f in v])), volver_10=n(F_[3], 10))
    if m == "familia_espejo_vuelve":
        out.update(volver_40=n(F_[3]), primera_40=n(F_[0]))
    return out


BAJA = {"domina"}


# ---------------------------------------------------------------------- ajuste
def sortear(clase: str, C: dict) -> list[dict]:
    """Las configuraciones de esa clase: parejas en la escala que dice cada rango."""
    g, out = np.random.default_rng([C["ajuste"]["sorteo"], ["ac", "dqn_sin", "dqn", "ewc"].index(clase)]), []
    A = C["ajuste"]["clases"][clase]
    for n in range(A["configuraciones"]):
        h = {"n": n}
        for k, v in A["rangos"].items():
            if isinstance(v, dict):
                h[k] = float(np.exp(g.uniform(np.log(v["log"][0]), np.log(v["log"][1])))) if "log" in v else float(g.uniform(*v["lineal"]))
            else:
                h[k] = v[int(g.integers(len(v)))]
        out.append(h)
    return out


def nota(m: str, r: dict, C: dict) -> float:
    """Una sola nota por vida, la misma para elegir en todas las clases (criterios: ajuste.nota)."""
    q = medidas(m, r)
    T = L.JUEGOS[m][0] if m in SUELTOS else sum(E.guiones(m)["desafios"][f if isinstance(f, str) else f["de"]]["tope"] for f in E.guiones(m)["guiones"][m]["fases"])
    pronto = 1.0 - min(1.0, q["domina"] / T)
    bien = {"secuencia": lambda: q["visitas"], "familia_espejo_vuelve": lambda: (q["volver_40"] + q["sabe"]) / 2}.get(m, lambda: (q["acierto_final"] + q["sabe"]) / 2)()
    if m == "acrobot":
        bien = (np.clip((q["retorno"] + 500) / 400, 0, 1) + q["sabe"]) / 2
    return float((2 * bien + pronto) / 3)


def _vidas(clase, m, faltan) -> None:
    for s, h, f in faltan:
        if not f.exists():
            t = time.time()
            EN._guardar(f, {"semilla": s, "parametros_de": h, **vida(clase, m, s, h)})
            print(clase, m, f.parent.name, f.stem, f"{time.time() - t:.1f}s", flush=True)


def _notas(clase, m, H, S, C) -> dict:
    out = {}
    for h in H:
        v = [nota(m, json.loads(f.read_text()), C) for s in S if (f := SAL / "ajuste" / m / clase / f"c{h['n']}_s{s}.json").exists()]
        if len(v) == len(S):
            out[h["n"]] = float(np.mean(v))
    return out


def ajustar(clases, C, mundos=None, rondas=None) -> None:
    """Por mundo y clase: ronda a ronda, más semillas para menos configuraciones. La general sale de las que llegaron a cada final y del promedio de lugares."""
    for ronda in rondas or range(len(C["ajuste"]["rondas"])):
        for m in mundos or C["ajuste"]["mundos"]:
            for clase in clases:
                H, S = finalistas(clase, m, ronda, C)
                _vidas(clase, m, [(s, h, SAL / "ajuste" / m / clase / f"c{h['n']}_s{s}.json") for h in H for s in S])


def finalistas(clase, m, ronda, C):
    a = C["ajuste"]["semillas"][m]
    H = sortear(clase, C)
    for r in range(ronda + 1):
        q = C["ajuste"]["rondas"][r]
        S = list(range(a, a + q["semillas"]))
        if r == ronda:
            return H, S
        N = _notas(clase, m, H, S, C)
        if len(N) < len(H):
            raise SystemExit(f"{clase} {m}: falta la ronda {r}")
        H = sorted(H, key=lambda h: -N[h["n"]])[:C["ajuste"]["rondas"][r + 1]["siguen"]]


def elegir(C) -> dict:
    """La mejor de cada clase en cada mundo; y una sola para todos los mundos, con la mejor nota media de la primera ronda, que corrieron todas."""
    out = {}
    for clase in C["ajuste"]["clases"]:
        out[clase] = {"por_mundo": {}, "notas": {}}
        r = len(C["ajuste"]["rondas"]) - 1
        for m in C["ajuste"]["mundos"]:
            H, S = finalistas(clase, m, r, C)
            N = _notas(clase, m, H, S, C)
            b = max(N, key=N.get)
            out[clase]["por_mundo"][m], out[clase]["notas"][m] = next(h for h in H if h["n"] == b), {str(k): round(v, 4) for k, v in N.items()}
        H = sortear(clase, C)
        T = [_notas(clase, m, H, finalistas(clase, m, 0, C)[1], C) for m in C["ajuste"]["mundos"]]
        g = {h["n"]: float(np.mean([t[h["n"]] for t in T])) for h in H}
        b = max(g, key=g.get)
        out[clase]["una"], out[clase]["nota_una"] = next(h for h in H if h["n"] == b), g[b]
    EN._guardar(SAL / "eleccion.json", out)
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return out


# ---------------------------------------------------------------------- medición
def brazos(C) -> list:
    return [(c, q) for c in C["ajuste"]["clases"] for q in ("propia", "una")]


def correr(mundos, C) -> None:
    El = json.loads((SAL / "eleccion.json").read_text())
    for m in mundos:
        for c, q in brazos(C):
            h = El[c]["por_mundo"][C["mundos"][m].get("ajuste_de", m)] if q == "propia" else El[c]["una"]
            _vidas(c, m, [(s, h, SAL / m / f"{c}_{q}" / f"s{s}.json") for s in range(*C["mundos"][m]["semillas"])])


def leer(mundos, C) -> None:
    inf = {}
    for m in mundos:
        S = range(*C["mundos"][m]["semillas"])
        D_ = {}
        for b in ("red", *(f"{c}_{q}" for c, q in brazos(C))):
            f = (lambda s: RAIZ / "results" / "idea_central" / m / "vigente" / f"s{s}.json") if b == "red" else (lambda s, b=b: SAL / m / b / f"s{s}.json")
            falta = [s for s in S if not f(s).exists()]
            if falta:
                raise SystemExit(f"{m}, {b}: faltan {len(falta)} vidas")
            D_[b] = [medidas(m, json.loads(f(s).read_text())) for s in S]
        inf[m] = {}
        print(f"\n## {m}, {len(S)} vidas; la red contra cada una (positivo: la red es mejor), IC del 97.5 %")
        for k in D_["red"][0]:
            print(f"  {k}: red {np.mean([r[k] for r in D_['red']]):.4g}")
            for b in list(D_)[1:]:
                q = X.comparar([r[k] for r in D_["red"]], [r[k] for r in D_[b]], -1 if k in BAJA else 1, techo=k not in BAJA | {"retorno"})
                inf[m][f"{k}: red contra {b}"] = q
                print(f"      {b:14s} {q['default']:10.4g}  {q['mejora']:+.4g} [{q['ic'][0]:+.4g}, {q['ic'][1]:+.4g}] {q['estado']}")
    EN._guardar(SAL / "informe.json", inf)


if __name__ == "__main__":
    que, C = sys.argv[1], json.loads(CRIT.read_text())
    M = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    {"ajustar": lambda: ajustar(M or list(C["ajuste"]["clases"]), C, sys.argv[3:4], [int(x) for x in sys.argv[4:5]]), "elegir": lambda: elegir(C), "correr": lambda: correr(M or list(C["mundos"]), C),
     "leer": lambda: leer(M or list(C["mundos"]), C)}[que]()
