"""Divergencia del circuito lateral de la velocidad por modo (README 6.14 y 6.25): caso reproducible y
búsqueda en el default. Descriptivo; no cambia la red.

La regla de Sanger usa el paso alfa / P, con P la media lenta (tau 1 000 muestras) de la potencia de la
entrada. Si la potencia salta más rápido que P, el paso efectivo r = |x|^2 / P crece y la regla se va a
infinito.

    python experiments/diag_circuito_lateral.py caso      circuito solo, con un salto de potencia
    python experiments/diag_circuito_lateral.py default   vidas del default en cada mundo
    python experiments/diag_circuito_lateral.py identidad [n]   con la cota de la norma (proyeccion.NORMA_MAX), el
                                                          default repite sus vidas del examen en caché; vale
                                                          solo en la máquina que hizo la caché
    python experiments/diag_circuito_lateral.py pareada [n]     la regla sin la cota y con ella, las dos corridas
                                                          en esta máquina: los mismos valores exactos
    python experiments/diag_circuito_lateral.py norma [n]       la mayor norma lateral al empezar la vida
"""
from __future__ import annotations

import json
import os
import pathlib
import sys

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "experiments"))
os.environ.setdefault("NECESIDAD", "vel")

from bioelastic.dendritas.modos import VelocidadPorModo  # noqa: E402
from bioelastic.dendritas.proyeccion import CircuitoLateral  # noqa: E402

DIR = RAIZ / "results" / "velocidad" / "diagnostico_circuito"


def caso(semillas=range(20)) -> dict:
    out = {"misma_direccion": _caso(semillas, False), "otra_direccion": _caso(semillas, True)}
    DIR.mkdir(parents=True, exist_ok=True)
    (DIR / "caso.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


def _caso(semillas, nueva_direccion: bool) -> dict:
    """Entrada de 32 tasas y el 1 del sesgo: 3 000 muestras con tasas bajas y después 1 000 con tasas más
    altas. Fracción de circuitos que dejan de ser finitos, por factor del salto de potencia."""
    out = {}
    for f in (1, 2, 3, 4, 5, 6, 8, 12):
        n_mal, r_max = 0, []
        for s in semillas:
            rng = np.random.default_rng(s)
            vm = VelocidadPorModo([32, 32], [1], 0.3, s)
            base = 0.15 * (0.5 + rng.random(32))
            p0 = float((base ** 2).sum() + 1)
            otro = rng.random(32) if nueva_direccion else base          # el salto, con o sin otra dirección
            alto = otro * np.sqrt(max(f * p0 - 1, 0) / (otro ** 2).sum())
            mal, r = False, 0.0
            for t in range(4000):
                x = np.clip((base if t < 3000 else alto) * (1 + 0.2 * rng.standard_normal(32)), 0, None)
                if t >= 3000:
                    r = max(r, float((x ** 2).sum() + 1) / vm.circ[1].P)
                with np.errstate(all="ignore"):
                    vm.traza(1, vm.aumentar(x[None].astype(np.float32)))
                if not np.isfinite(vm.circ[1].H).all():
                    mal = True
                    break
            n_mal += mal
            r_max.append(r)
        out[str(f)] = {"divergen": n_mal, "de": len(list(semillas)), "r_max": float(np.mean(r_max))}
    return out


_hebb = CircuitoLateral.hebb


def _instrumentar(reg: dict) -> None:
    def hebb(self, R):
        if self.P:
            i = reg["ids"].setdefault(id(self), len(reg["ids"]))
            r = float((R.astype(np.float64) ** 2).sum(1).mean()) / self.P
            _hebb(self, R)
            h = float(np.linalg.norm(self.H, axis=1).max())
            c = reg["capas"].setdefault(i, {"r_max": 0.0, "h_max": 0.0, "n": 0, "r_mas_de_2": 0})
            c["n"] += 1
            c["r_mas_de_2"] += r > 2
            c["r_max"] = max(c["r_max"], r)
            if h > c["h_max"]:
                c["h_max"], c["n_h_max"] = h, c["n"]
    CircuitoLateral.hebb = hebb


def _vida(mundo: str, s: int) -> dict:
    if mundo == "pong":
        import exp_velocidad as V
        return {"final": V.vida_pong("default", s, 50000)["vida"]["resto"]["tasa_golpe"]}
    if mundo == "w4":
        import exp_necesidad as N
        return {"final": N.vida("vm", s, N.diseno())["vida"]}
    import exp_bateria as XB
    r = XB.una_vida(mundo, "default", s, XB._criterios()[mundo]["pasos_vida"])
    return {"final": XB.metricas_vida(mundo, r, XB._criterios())["final"]}


def default() -> None:
    cache = RAIZ / "results" / "juegos" / "breakout" / "medicion" / "default"
    import exp_bateria as XB
    cr = XB._criterios()
    fin = {s: XB.metricas_vida("breakout", json.loads((cache / f"s{s}.json").read_text()), cr)["final"] for s in range(30)}
    despegan = sorted(s for s in fin if fin[s] >= 6)
    no = sorted(s for s in fin if fin[s] < 6)[:len(despegan)]
    for mundo, sem in (("breakout", [x for p in zip(despegan, no) for x in p]), ("pong", range(100, 106)),
                       ("montana", range(100, 103)), ("carro", range(100, 103)), ("w4", range(100, 104))):
        for s in sem:
            f = DIR / mundo / f"s{s}.json"
            if f.exists():
                continue
            reg = {"ids": {}, "capas": {}}
            _instrumentar(reg)
            r = _vida(mundo, s)
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps({**r, "capas": reg["capas"], **({"cache": fin[s]} if mundo == "breakout" else {})}))
            os.replace(tmp, f)
            print(mundo, s, r, {k: (round(v["r_max"], 2), round(v["h_max"], 2), v["n_h_max"], v["r_mas_de_2"]) for k, v in reg["capas"].items()}, flush=True)


def identidad(n: int = 3) -> None:
    """Las vidas del default del examen (results/examen/default), corridas con el código de ahora: mismos
    valores exactos que la caché, y cuántos pasos de la regla lateral acotó la cota."""
    import examen as EX
    cr = EX.criterios()
    c = {"nombre": "default", "cerebro": {}}
    orig = CircuitoLateral.hebb
    cont = {"pasos": 0, "acotados": 0}

    def hebb(self, R):
        a = self.pasos_acotados
        orig(self, R)
        cont["pasos"] += 1
        cont["acotados"] += self.pasos_acotados - a

    CircuitoLateral.hebb = hebb
    trabajos = [(m, s) for m in ("pong", "breakout", "montana", "carro", "w4") for s in cr["semillas"][:n]]
    trabajos += [(b, s) for b, k in (("smnist_mir", n), ("pmnist_hlop", 1), ("pmnist_agem", 1)) for s in cr["semillas"][:k]]
    for m, s in trabajos:
        f = DIR / "identidad" / f"{m}_s{s}.json"
        if f.exists():
            continue
        cont.update(pasos=0, acotados=0)
        banco = "mnist" in m
        r = (EX._externo(c, m, s, cr) if banco else EX._pong("default", s, cr) if m == "pong" else
             EX._w4(c, s, cr) if m == "w4" else EX._juego(m, "default", s, cr))
        ref = json.loads((EX.SALIDA / "default_sin_sueno" / (f"externo/{m}" if banco else m) / f"s{s}.json").read_text())
        igual = {k: float(v["valor"]) == float(ref[k]["valor"]) for k, v in r.items() if isinstance(v, dict)}
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"mundo": m, "semilla": s, "igual": igual, **cont}))
        print(m, s, igual, cont, flush=True)


def _hebb_anterior(self, R):
    """La regla de Sanger como era antes de la cota."""
    if not self.P:
        return
    eta = self.alfa / self.P
    Y = R @ self.H.T
    C = np.tril(Y.T @ Y)
    dH = (Y.T @ R - C @ self.H) * (eta / len(R))
    self.H += dH.astype(self.dtype)
    self.syn_hebb += self.H.size


def pareada(n: int = 3) -> None:
    """Vidas enteras del examen con la regla sin cota y con ella, en la misma máquina, y cuántas veces actuó."""
    import examen as EX
    cr = EX.criterios()
    c = {"nombre": "default", "cerebro": {}}
    nueva = CircuitoLateral.hebb
    cont = {"acotados": 0, "norma_max": 0.0}

    def con_registro(self, R):
        a = self.pasos_acotados
        nueva(self, R)
        cont["acotados"] += self.pasos_acotados - a
        cont["norma_max"] = max(cont["norma_max"], float(np.linalg.norm(self.H, axis=1).max()))

    for s in cr["semillas"][:n]:
        for m in ("carro", "breakout", "pong", "w4", "montana", "smnist_mir"):
            f = DIR / "pareada" / f"{m}_s{s}.json"
            if f.exists():
                continue
            out = {}
            for nombre, regla in (("sin_cota", _hebb_anterior), ("con_cota", con_registro)):
                CircuitoLateral.hebb = regla
                cont.update(acotados=0, norma_max=0.0)
                r = (EX._pong("default", s, cr) if m == "pong" else EX._w4(c, s, cr) if m == "w4"
                     else EX._externo(c, m, s, cr) if "mnist" in m else EX._juego(m, "default", s, cr))
                out[nombre] = {k: v["valor"] for k, v in r.items() if isinstance(v, dict) and "valor" in v}
            CircuitoLateral.hebb = nueva
            out["identica"] = out["sin_cota"] == out["con_cota"]
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps({"mundo": m, "semilla": s, **out, **cont}))
            print("pareada", m, s, out, cont, flush=True)


def norma(n: int = 20, pasos: int = 6000) -> None:
    """La mayor norma de una fila lateral en los primeros pasos de la vida del default, donde está su máximo."""
    import diag_consolidacion as DC
    nueva = CircuitoLateral.hebb
    reg = {}

    def con_registro(self, R):
        nueva(self, R)
        reg[clave] = max(reg.get(clave, 0.0), float(np.linalg.norm(self.H, axis=1).max()))

    CircuitoLateral.hebb = con_registro
    for m in ("pong", "breakout", "carro", "montana"):
        for s in range(7000, 7000 + n):
            clave = f"{m}_s{s}"
            DC.correr(*DC.crear(m, s), pasos)
    CircuitoLateral.hebb = nueva
    out = {"pasos": pasos, "norma_max": max(reg.values()), "por_vida": reg}
    (DIR / "norma.json").write_text(json.dumps(out, indent=1))
    print("norma máxima", out["norma_max"], "en", len(reg), "vidas")


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior()         # medición cerrada: su «default» es el de entonces, sin sueño (README 6.26)
    {"caso": caso, "default": default, "identidad": identidad, "pareada": pareada, "norma": norma}[sys.argv[1]](*map(int, sys.argv[2:]))
