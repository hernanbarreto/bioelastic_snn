"""Actor de dos vías con el vínculo sujeto a la necesidad: diagnóstico previo sobre una política madura
(descriptivo hasta pasar su compuerta; criterios en experiments/dos_vias_criterios.json).

Cada peso del actor y del crítico es la suma de una vía lenta u y una rápida (w - u). El vínculo s en [0, 1] es uno
para toda la red:

    w <- w + s (u - w) / tau_firme              la lenta retiene a la rápida
    u <- u + (w - u) / tau_u(s)                 la lenta sigue a la rápida: 30 000 pasos con s = 1, 1 000 con s = 0

s sale de la necesidad: ¿la red se sostiene con lo que gana? b es la media rápida del balance de energía por paso y G
la media lenta de su propio gasto. s = clip(1 + b / (c G), 0, 1): firme si gana lo que gasta o si la reserva está
llena, suelto si pierde más que una fracción c de su gasto. La primera señal que se probó, la caída del balance contra
su propia media lenta, no separaba los casos (`Caida`, solo desarrollo).

    python experiments/diag_dos_vias.py senal 100-103      desarrollo: ¿la señal ve las subidas de nivel?
    python experiments/diag_dos_vias.py correr             el diagnóstico, semillas del JSON
    python experiments/diag_dos_vias.py resumen
"""
from __future__ import annotations

import copy
import json
import os
import pathlib
import sys
from dataclasses import replace

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "experiments"))

import diag_consolidacion as DC  # noqa: E402

CRIT = RAIZ / "experiments" / "dos_vias_criterios.json"
SALIDA = RAIZ / "results" / "dos_vias" / "diagnostico"
T0, CADA = 100_000, 32


class Sustento:
    """El vínculo s: firme cuando la red se sostiene con lo que gana."""

    def __init__(self, tau_b: float = 1000.0, tau_g: float = 20000.0, c: float = 0.25, lleno: float = 0.66):
        self.ab, self.ag, self.c, self.lleno = 1.0 / tau_b, 1.0 / tau_g, float(c), float(lleno)
        self.b = self.g = 0.0
        self.E = None

    def paso(self, E: float) -> float:
        d = 0.0 if self.E is None else float(E) - self.E
        self.E = float(E)
        self.b += self.ab * (d - self.b)
        gasto = -d if -0.02 < d < 0.0 else 0.0               # el gasto propio, sin los castigos del mundo
        self.g += self.ag * (gasto - self.g)
        if E > self.lleno:
            return 1.0
        return float(np.clip(1.0 + self.b / (self.c * self.g + 1e-9), 0.0, 1.0))


class Caida:
    """Descartada en el desarrollo: s según la caída del balance contra su media lenta."""

    def __init__(self, tau_f: float = 2000.0, tau_l: float = 20000.0, k: float = 1.0, bloque: int = 250):
        self.af, self.al, self.k, self.bloque = bloque / tau_f, bloque / tau_l, float(k), int(bloque)
        self.f = self.l = self.v = 0.0
        self.n, self.acum, self.E, self.s = 0, 0.0, None, 1.0

    def paso(self, E: float) -> float:
        if self.E is not None:
            self.acum += E - self.E
            self.n += 1
            if self.n % self.bloque == 0:                      # bloques: la varianza ya incluye la correlación corta
                b, self.acum = self.acum / self.bloque, 0.0
                j = self.n // self.bloque
                af, al = max(self.af, 1.0 / j), max(self.al, 1.0 / j)
                d = b - self.l
                self.f += af * (b - self.f)
                self.l += al * d
                self.v += al * (d * d - self.v)
                sd = np.sqrt(self.v * self.af / 2.0) + 1e-9
                self.s = 1.0 - float(np.clip((self.l - self.f) / (self.k * sd) - 1.0, 0.0, 1.0))
        self.E = float(E)
        return self.s


class Vinculo:
    def __init__(self, pesos, lentas, tau_firme=1000.0, tau_lento=30000.0, tau_suelto=1000.0):
        self.pares = [(w, u.copy()) for w, u in zip(pesos, lentas)]
        self.tf, self.tl, self.ts = tau_firme, tau_lento, tau_suelto
        self.t = 0

    def paso(self, s: float) -> None:
        self.t += 1
        if self.t % CADA:
            return
        a = CADA * (s / self.tl + (1.0 - s) / self.ts)
        for w, u in self.pares:
            d = u - w
            w += CADA * s / self.tf * d
            u -= a * d


def senal(semillas):
    """Desarrollo: el balance por paso de vidas del default, para elegir k y los tau fuera de línea."""
    d = SALIDA / "senal"
    d.mkdir(parents=True, exist_ok=True)
    for s in semillas:
        for mundo, T in (("pong", 100_000), ("pong_nivel", 150_000)):
            f = d / f"{mundo}_s{s}.npz"
            if f.exists():
                continue
            ag, m = DC.crear(mundo, s)
            E = []
            DC.correr(ag, m, T, lambda t, ag: E.append(m.E))
            np.savez_compressed(f, E=np.array(E, np.float32), cambios=np.array(m.cambios).reshape(-1, 2))
            print("senal", mundo, s, len(m.cambios), flush=True)


def _mundo(m, condicion: str, nivel_salto: int):
    m2 = copy.deepcopy(m)
    if condicion == "evoluciona":
        m2.cfg = replace(m2.cfg, evolucion_desde=T0)
    elif condicion == "salto":                                 # el mundo cambia de golpe y queda fijo
        v, L = m2.parametros_nivel(nivel_salto)
        k = v / m2.v_pel
        m2.nivel, m2.vx, m2.vy, m2.v_pel, m2.pal = nivel_salto, m2.vx * k, m2.vy * k, v, L
        m2.py = float(np.clip(m2.py, L / 2, m2.cfg.alto - L / 2))
    return m2


def una(s: int, c: dict) -> dict:
    ag, m = DC.crear("pong", s)
    red = ag.red
    prom = [np.zeros_like(red.W_a.w), np.zeros_like(red.w_c.w)]
    ut = Sustento(**c["sustento"])

    def gancho(t, ag):
        a = max(1.0 / 30_000, 1.0 / (t + 1))
        prom[0] += a * (red.W_a.w - prom[0])
        prom[1] += a * (red.w_c.w - prom[1])
        ut.paso(m.E)

    DC.correr(ag, m, T0, gancho)
    out = {"semilla": s, "ramas": {}}
    for cond, T1 in c["condiciones"].items():
        serie = []
        for nombre in ("suelto", "firme", "necesidad", "azar"):
            a2, m2 = copy.deepcopy(ag), _mundo(m, cond, c["nivel_salto"])
            r = a2.red
            u2 = copy.deepcopy(ut)
            vin = Vinculo([r.W_a.w, r.w_c.w], prom)
            if nombre == "azar":                               # la misma serie de s, corrida en el tiempo
                g = np.random.default_rng([s, 53])
                azar = np.roll(serie, int(g.integers(len(serie) // 4, 3 * len(serie) // 4)))
            sm = [0.0]

            def paso(t, ag, nombre=nombre):
                x = u2.paso(m2.E)
                if nombre == "necesidad":
                    serie.append(x)
                x = {"suelto": 0.0, "firme": 1.0, "necesidad": x}[nombre] if nombre != "azar" else float(azar[t])
                sm[0] += x
                if nombre != "suelto":
                    vin.paso(x)

            l0, f0 = DC._marca("pong", m2)
            E0 = m2.E
            DC.correr(a2, m2, T1, paso)
            l1, f1 = DC._marca("pong", m2)
            out["ramas"][f"{cond}/{nombre}"] = {"golpes": l1 - l0, "errores": f1 - f0, "nivel": m2.nivel,
                                                "dE_por_paso": (m2.E - E0) / T1, "s_medio": sm[0] / T1}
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
        print(s, {k: (int(v["errores"]), v["nivel"], round(v["s_medio"], 2)) for k, v in r["ramas"].items()}, flush=True)


def resumen() -> dict:
    c = json.loads(CRIT.read_text())
    R = [json.loads(f.read_text()) for f in sorted(SALIDA.glob("s[0-9]*.json"))]
    out = {"n": len(R)}
    x = lambda k, q: np.array([r["ramas"][k][q] for r in R], float)
    for cond in c["condiciones"]:
        q = "nivel" if cond == "evoluciona" else "errores"
        o = out[cond] = {"medida": q}
        for n in ("suelto", "firme", "necesidad", "azar"):
            o[n] = {"media": round(float(x(f"{cond}/{n}", q).mean()), 3), "s_medio": round(float(x(f"{cond}/{n}", "s_medio").mean()), 3)}
        for b in ("suelto", "firme", "azar"):
            o[f"necesidad - {b}"] = DC._ic(x(f"{cond}/necesidad", q) - x(f"{cond}/{b}", q))
        o["firme - suelto"] = DC._ic(x(f"{cond}/firme", q) - x(f"{cond}/suelto", q))
    f, ev, sa = out["fijo"], out["evoluciona"], out["salto"]
    gan = f["suelto"]["media"] - f["firme"]["media"]
    out["fraccion_de_la_mejora"] = (f["suelto"]["media"] - f["necesidad"]["media"]) / gan if gan > 0 else None
    fr = out["fraccion_de_la_mejora"]
    az = [(-1 if cond == "evoluciona" else 1, out[cond]["necesidad - azar"]) for cond in c["condiciones"]]
    out["compuerta"] = {
        "1_conserva": bool(f["necesidad - suelto"][2] < 0 and fr is not None and fr >= 0.5),
        "2_no_pierde_niveles": bool(ev["necesidad - suelto"][0] >= -0.5 and ev["necesidad - suelto"][1] > -1.0),
        "3_mundo_recien_cambiado": bool(not sa["necesidad - suelto"][1] > 0),
        "4_le_gana_al_azar": bool(any((q[2] if g > 0 else -q[1]) < 0 for g, q in az) and
                                  not any((-q[1] if g > 0 else q[2]) < 0 for g, q in az))}
    out["pasa"] = all(out["compuerta"].values())
    (SALIDA / "resumen.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior()         # medición cerrada: su «default» es el de entonces, sin sueño (README 6.26)
    {"senal": lambda: senal(DC._rango(sys.argv[2])), "correr": correr, "resumen": resumen}[sys.argv[1]]()
