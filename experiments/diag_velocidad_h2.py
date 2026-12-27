"""Diagnóstico descriptivo del tercer factor en las ocultas (H2, README 6.25) en Breakout, semillas piloto
100 a 109, 100 000 pasos. ¿Falla la dirección del crédito, su tamaño, o la idea?

  azar      el crédito de la medición, con retroalimentación fija al azar
  alineado  el crédito por los pesos de lectura reales del actor y del crítico, con la misma norma en cada
            paso que el de azar: cambia solo la dirección

Mide el coseno por paso entre los dos créditos, el tamaño acumulado del cambio por el tercer factor
contra el de la anticipación, y el retorno.

    python experiments/diag_velocidad_h2.py correr|resumen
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

from bioelastic.mundo import breakout as BK  # noqa: E402
from bioelastic.mundo.cerebro import CerebroTasas  # noqa: E402
from bioelastic.mundo.juegos import AgenteCerebro, media_movil_episodios, vivir  # noqa: E402
from bioelastic.mundo.pong import VERSIONES  # noqa: E402

DIR = RAIZ / "results" / "velocidad" / "diagnostico_h2"
CONDS = {"default": None, "azar_0.001": ("azar", 1e-3), "alineado_0.001": ("alineado", 1e-3),
         "azar_0.01": ("azar", 1e-2), "alineado_0.01": ("alineado", 1e-2)}
PASOS = 100000
_psi, _tf, _res = CerebroTasas._psi_tf, CerebroTasas._tercer_factor, CerebroTasas.resultado


def instrumentar(modo: str, reg: dict) -> None:
    def norma(red, W0, capas):
        return float(sum(np.linalg.norm((red.W[l] - W0[l]).astype(np.float64)) for l in capas))

    def psi(self, e, oh, pi):
        azar = _psi(self, e, oh, pi)
        i0, real = self.n_entrada, {}
        for l in self.capas_tf:
            i = i0 + sum(self.red.sizes[1:l])
            n = self.red.sizes[l]
            el = e[l].astype(np.float64)
            c = self.W_a.w[:, i:i + n].T @ (oh - pi) + self.w_c.w[0, i:i + n]
            real[l] = np.outer(self.red.gain * el * (1 - el) * c, np.append(e[l - 1].astype(np.float64), 1.0))
        for l in self.capas_tf:
            a, b = np.linalg.norm(azar[l]), np.linalg.norm(real[l])
            if a > 1e-12 and b > 1e-12:
                reg["cos"].append(float((azar[l] * real[l]).sum() / (a * b)))
                real[l] *= a / b
        return azar if modo == "azar" else real

    def tf(self, k, elig):
        W0 = [None if w is None else w.copy() for w in self.red.W]
        n = _tf(self, k, elig)
        reg["cambio_tf"] += norma(self.red, W0, self.capas_tf)
        return n

    def resultado(self, *a, **kw):
        W0 = [None if w is None else w.copy() for w in self.red.W]
        _res(self, *a, **kw)
        reg["cambio_anticipacion"] += norma(self.red, W0, self.capas_tf)

    CerebroTasas._psi_tf, CerebroTasas._tercer_factor, CerebroTasas.resultado = psi, tf, resultado


def correr():
    for s in range(100, 110):
        for c, v in CONDS.items():
            f = DIR / c / f"s{s}.json"
            if f.exists():
                continue
            CerebroTasas._psi_tf, CerebroTasas._tercer_factor, CerebroTasas.resultado = _psi, _tf, _res
            reg = {"cos": [], "cambio_tf": 0.0, "cambio_anticipacion": 0.0}
            VERSIONES[c] = {} if v is None else {"tercer_factor": v[1]}
            if v is not None:
                instrumentar(v[0], reg)
            ag = AgenteCerebro(BK.Interfaz, s, c)
            m = BK.MundoBreakout(BK.ConfigBreakout(), s)
            diverge = None
            try:
                vivir(ag, m, PASOS)
            except (ValueError, FloatingPointError):     # el circuito lateral se fue a infinito
                diverge = m.t
            mm = media_movil_episodios(m.episodios, 100, 2)
            h = ag.red._e[1].astype(float)
            cs = np.array(reg["cos"])
            out = {"diverge_en": diverge, "ocultas1_media": float(h.mean()), "ocultas1_saturadas": float((h > 0.95).mean()),
                   "final": float(mm[-1]), "cos_inicio": float(cs[:len(cs) // 4].mean()) if len(cs) else None,
                   "cos_final": float(cs[-len(cs) // 4:].mean()) if len(cs) else None,
                   "razon_de_cambio": reg["cambio_tf"] / max(reg["cambio_anticipacion"], 1e-12) if v else None}
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(out))
            os.replace(tmp, f)
            print(c, s, out, flush=True)


def resumen():
    out = {}
    for c in CONDS:
        R = [json.loads(f.read_text()) for f in sorted((DIR / c).glob("s*.json"))]
        out[c] = {"n": len(R), **{k: float(np.mean([r[k] for r in R])) for k in R[0] if k != "diverge_en" and R[0][k] is not None},
                  "divergen": int(sum(r["diverge_en"] is not None for r in R)),
                  "despegan": int(sum(r["final"] >= 6 for r in R)), "finales": sorted(round(r["final"], 1) for r in R)}
    (DIR / "resumen.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior()         # medición cerrada: su «default» es el de entonces, sin sueño (README 6.26)
    {"correr": correr, "resumen": resumen}[sys.argv[1]]()
