"""Diagnóstico descriptivo de por qué el repaso despierto (H1, README 6.25) no cumple. Semillas piloto.

Ablación por partes con el gasto igualado: el barrido corre entero, y después se devuelven a su valor
los pesos de las partes excluidas. Así cambia solo lo que se aprende, no lo que se cobra.

  todo          el repaso de la medición                 solo_actor, solo_critico, solo_ocultas
  nada          se paga el repaso y no se aprende        sin_cobro   se aprende y no se paga

  bifurca       Pong: una vida del default hasta el paso 30 000 y, desde ese mismo estado, 20 000 pasos
                con cada variante (semillas 120 a 149): el daño a una política ya aprendida
  vida          Pong: vidas de 50 000 pasos con cada variante desde el principio (semillas 120 a 149)
  w4            W4: vm, todo, nada y sin_cobro (semillas 100 a 119)

    python experiments/diag_velocidad.py bifurca|vida|w4|resumen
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
os.environ.setdefault("NECESIDAD", "vel")

from bioelastic.mundo.cerebro import CerebroTasas  # noqa: E402
from bioelastic.mundo.pong import VERSIONES, AgentePong, ConfigPong, MundoPong  # noqa: E402

DIR = RAIZ / "results" / "velocidad" / "diagnostico"
REPASO = {"kappa": 2.0, "largo": 8}
PARTES = {"todo": "ach", "solo_actor": "a", "solo_critico": "c", "solo_ocultas": "h", "nada": "", "sin_cobro": "ach"}
_original = CerebroTasas.repasar


def parchar(variante: str) -> None:
    """Reemplaza CerebroTasas.repasar en este proceso. No toca el código de la red."""
    partes, cobra = PARTES[variante], variante != "sin_cobro"

    def repasar(self, tr):
        red = self.red
        Wa, wc = self.W_a.w.copy(), self.w_c.w.copy()
        W, b = [None if x is None else x.copy() for x in red.W], [None if x is None else x.copy() for x in red.b]
        spk, syn = self._spk, self._syn
        _original(self, tr)
        if "a" not in partes:
            self.W_a.w[...] = Wa
        if "c" not in partes:
            self.w_c.w[...] = wc
        if "h" not in partes:                 # las ocultas y la salida que anticipa
            for l in range(1, red.L + 1):
                red.W[l][...] = W[l]
                red.b[l][...] = b[l]
        if not cobra:
            self._spk, self._syn = spk, syn
    CerebroTasas.repasar = repasar


def _guardar(f, d):
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, default=float))
    os.replace(tmp, f)


def _tramo(ag, m, o, n: int, corte: int = 2500):
    """n pasos: tasa de golpe por ventana, temperatura, entropía de la política y energía medias."""
    g = e = 0
    tasas, T, E, ent = [], [], [], []
    for t in range(n):
        a = ag.paso(o)
        T.append(ag.emo.temperatura())
        p = ag.red.pi
        ent.append(float(-(p * np.log(p + 1e-12)).sum()))
        o = m.paso(a, ag.spikes, ag.sinapsis)
        E.append(o.E)
        g += o.golpe
        e += o.error
        if (t + 1) % corte == 0:
            tasas.append([int(g), int(e)])
            g = e = 0
    G = np.array(tasas).sum(0)
    return o, {"golpes_errores": tasas, "tasa": float(G[0] / max(G.sum(), 1)), "temperatura": float(np.mean(T)),
               "entropia": float(np.mean(ent)), "E_media": float(np.mean(E)), "repasadas": ag.red.cuenta["repasadas"]}


def bifurca():
    cfg = ConfigPong()
    VERSIONES["_base"] = {"repaso": {"kappa": float("inf"), "largo": 8}}      # la vida del default
    for s in range(120, 150):
        f = DIR / "bifurca" / f"s{s}.json"
        if f.exists():
            continue
        CerebroTasas.repasar = _original
        ag, m = AgentePong(cfg, s, "_base"), MundoPong(cfg, s)
        o, antes = _tramo(ag, m, m.observar(), 30000)
        out = {"antes": antes}
        for v in ["default", *PARTES]:
            ag2, m2 = copy.deepcopy((ag, m))
            if v != "default":
                parchar(v)
                ag2.red.rd["kappa"] = REPASO["kappa"]
            _, out[v] = _tramo(ag2, m2, o, 20000)
        _guardar(f, out)
        print("bifurca", s, {k: round(v["tasa"], 3) for k, v in out.items()}, flush=True)


def vida():
    cfg = ConfigPong()
    VERSIONES["_rd"] = {"repaso": REPASO}
    for s in range(120, 150):
        for v in ["default", *PARTES]:
            f = DIR / "vida" / v / f"s{s}.json"
            if f.exists():
                continue
            if v != "default":
                parchar(v)
            ag, m = AgentePong(cfg, s, "default" if v == "default" else "_rd"), MundoPong(cfg, s)
            _, r = _tramo(ag, m, m.observar(), 50000)
            _guardar(f, r)
            print("vida", v, s, round(r["tasa"], 3), flush=True)


def w4():
    import exp_necesidad as X
    d = X.diseno()
    for s in range(100, 120):
        for v in ("vm", "todo", "nada", "sin_cobro"):
            f = DIR / "w4" / v / f"s{s}.json"
            if f.exists():
                continue
            if v != "vm":
                parchar(v)
            r = X.vida("vm" if v == "vm" else "rd", s, d)
            _guardar(f, {k: r.get(k) for k in ("vida", "causa", "pred_real_acierto", "balance_por_paso", "flujos",
                                               "energia_aprender_por_paso", "energia_repaso_por_paso")})
            print("w4", v, s, r["vida"], round(r["pred_real_acierto"], 3), flush=True)


def _ic(x):
    from scipy import stats
    x = np.asarray(x, float)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return [round(float(v), 4) for v in (x.mean(), x.mean() - h, x.mean() + h)]


def resumen():
    out = {}
    B = [json.loads(f.read_text()) for f in sorted((DIR / "bifurca").glob("s*.json"))]
    if B:
        out["bifurca"] = {"n": len(B), "antes": float(np.mean([r["antes"]["tasa"] for r in B]))}
        for v in ["default", *PARTES]:
            out["bifurca"][v] = {"tasa": float(np.mean([r[v]["tasa"] for r in B])),
                                 **{f"dif_{k}": _ic([r[v][k] - r["default"][k] for r in B])
                                    for k in ("tasa", "temperatura", "entropia", "E_media")}}
    fin = lambda r: (lambda g: g[0] / max(g.sum(), 1))(np.array(r["golpes_errores"])[-4:].sum(0))  # noqa: E731
    V = {v: [json.loads(f.read_text()) for f in sorted((DIR / "vida" / v).glob("s*.json"))] for v in ["default", *PARTES]}
    if V["default"]:
        n = min(len(x) for x in V.values())
        out["vida"] = {"n": n}
        for v, R in V.items():
            out["vida"][v] = {"final": float(np.mean([fin(r) for r in R[:n]])),
                              "final_menor_0.8": int(sum(fin(r) < 0.8 for r in R[:n])),
                              "dif_final": _ic([fin(a) - fin(b) for a, b in zip(R[:n], V["default"])]),
                              **{f"dif_{k}": _ic([a[k] - b[k] for a, b in zip(R[:n], V["default"])])
                                 for k in ("tasa", "temperatura", "entropia", "E_media")}}
    W = {v: [json.loads(f.read_text()) for f in sorted((DIR / "w4" / v).glob("s*.json"))]
         for v in ("vm", "todo", "nada", "sin_cobro")}
    if W["vm"]:
        n = min(len(x) for x in W.values())
        out["w4"] = {"n": n}
        for v, R in W.items():
            out["w4"][v] = {"vida": float(np.mean([r["vida"] for r in R[:n]])),
                            "anticipacion": float(np.mean([r["pred_real_acierto"] for r in R[:n]])),
                            "mueren": int(sum(r["causa"] != "" for r in R[:n])),
                            "dif_vida": _ic([a["vida"] - b["vida"] for a, b in zip(R[:n], W["vm"])]),
                            "dif_anticipacion": _ic([a["pred_real_acierto"] - b["pred_real_acierto"]
                                                     for a, b in zip(R[:n], W["vm"])])}
    _guardar(DIR / "resumen.json", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior()         # medición cerrada: su «default» es el de entonces, sin sueño (README 6.26)
    {"bifurca": bifurca, "vida": vida, "w4": w4, "resumen": resumen}[sys.argv[1]]()
