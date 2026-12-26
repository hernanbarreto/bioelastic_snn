"""Diagnóstico de la causa en MountainCar: por qué la red sin modos encuentra el balanceo y con modos no.
Descriptivo, semillas piloto, no decide el default. Criterios en `experiments/factorial_criterios.json`
(diagnostico y adendas).

    python experiments/diag_factorial.py correr --semillas 410-419 [--celdas m0_t01,m3_t03] [--variantes base,...]
    python experiments/diag_factorial.py resumen

Variantes, cada una saca una pieza de la cadena que va de las ocultas al acto:
  base                 la celda sin cambios
  costo_fijo           el mundo cobra siempre lo mismo por paso (spikes y sinapsis medios), así que el costo no
                       depende de lo que la red ve ni hace
  actor_sin_ocultas    el actor no aprende de las ocultas: lee solo la entrada
  critico_sin_ocultas  el crítico no aprende de las ocultas
  sin_ocultas          ninguno de los dos
  congelada            la corteza deja de aprender al terminar el período crítico (paso 4 000)

Cada vida guarda, además del observador del factorial, tres fotos (25 000, 50 000 y 100 000 pasos) sobre una grilla
de estados: el valor, los spikes que cuesta percibir cada estado y las visitas.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

import exp_bateria as XB
import exp_factorial as XF
from bioelastic.mundo import montana as MC

DIR = XF.SALIDA / "diagnostico"
VARIANTES = ("base", "costo_fijo", "actor_sin_ocultas", "critico_sin_ocultas", "sin_ocultas", "congelada")
SPK_FIJOS, SYN_FIJAS = 950.0, 3000.0
FOTOS = (25000, 50000, 100000)
GX = np.linspace(-1.15, 0.55, 18)
GV = np.linspace(-0.065, 0.065, 14)


class Variante:
    """Envuelve al agente y aplica la variante. Las máscaras actúan sobre la elegibilidad: como los pesos del
    actor y del crítico nacen en 0, la lectura de las ocultas queda en 0 toda la vida."""

    def __init__(self, ag, variante: str):
        self.ag, self.variante, self.t = ag, variante, 0
        self.fijo = variante == "costo_fijo"
        self.visitas = np.zeros((len(GX), len(GV)))
        self.fotos = []

    def __getattr__(self, k):
        return getattr(self.__dict__["ag"], k)

    @property
    def spikes(self):
        return SPK_FIJOS if self.fijo else self.ag.spikes

    @property
    def sinapsis(self):
        return SYN_FIJAS if self.fijo else self.ag.sinapsis

    def paso(self, o) -> int:
        red = self.ag.red
        a = self.ag.paso(o)
        self.t += 1
        n = len(red.phi) - len(red.h)
        if self.variante in ("actor_sin_ocultas", "sin_ocultas"):
            red.W_a.eleg[:, n:] = 0.0
        if self.variante in ("critico_sin_ocultas", "sin_ocultas"):
            red.w_c.eleg[:, n:] = 0.0
        if self.variante == "congelada" and self.t == red.periodo_critico:
            red.capas = []
        self.visitas[np.abs(GX - o.x).argmin(), np.abs(GV - o.v).argmin()] += 1
        if self.t in FOTOS:
            self.foto()
        return a

    def foto(self):
        red = self.ag.red
        V, S, Ve = (np.zeros((len(GX), len(GV))) for _ in range(3))
        for i, x in enumerate(GX):
            for j, v in enumerate(GV):
                s = np.concatenate([MC.lugar(x, v), np.eye(3)[1], [1.0, 1.0]])
                e = red.red.forward(np.clip(s[red.sentidos], 0, 1).astype(np.float32))
                h = np.concatenate(e[1:red.red.L]).astype(float)
                fe = 3.0 * s / (np.linalg.norm(s) + 1e-9)
                Ve[i, j] = red.w_c.w[0][:len(fe)] @ fe
                V[i, j] = Ve[i, j] + red.w_c.w[0][len(fe):] @ h
                S[i, j] = red.k_spk * sum(float(y.sum()) for y in e[1:])
        self.fotos.append({"t": self.t, "V": V.round(4).tolist(), "V_entrada": Ve.round(4).tolist(),
                           "spikes": S.round(1).tolist(), "visitas": self.visitas.astype(int).tolist()})


def vida(celda: str, variante: str, s: int, pasos: int = 100000, juego: str = "montana") -> dict:
    J = XB.JUEGOS[juego]
    t0 = time.time()
    ag = Variante(XB.fabrica(juego, f"fac_{celda}", s), variante)
    ob = XF.Observado(ag, True)
    r = XF.vivir(ob, J["mundo"](J["cfg"](), s), pasos)
    return {"juego": juego, "celda": celda, "variante": variante, "semilla": s, "pasos": r["pasos"],
            "segundos": time.time() - t0, "codigo": XB.codigo(), "ep": XB.compactar(r["episodios"]),
            "spikes_por_paso": r["spikes_por_paso"], "sinapsis_por_paso": r["sinapsis_por_paso"],
            "E_final": r["E_final"], "observado": ob.ventanas, "fotos": ag.fotos}


def correr(semillas, celdas, variantes) -> None:
    for s in semillas:
        for c in celdas:
            for v in variantes:
                f = DIR / c / v / f"s{s}.json"
                if f.exists():
                    continue
                r = vida(c, v, s)
                XF._guardar(f, r)
                print(c, v, s, f"{r['segundos']:.0f}s", XF.resumen_vida("montana", r),
                      f"energía mecánica {energia_mecanica(r):.2f}", flush=True)


def energia_mecanica(r: dict) -> float:
    w = [x["potencial_max"] for x in r["observado"][len(r["observado"]) // 2:]]
    return float(np.mean(w))


POT = np.array([[MC.potencial(x, v) for v in GV] for x in GX])


def _corr(foto: dict, k: str) -> float:
    """Correlación de Spearman, entre estados visitados, de la foto k con la energía mecánica del estado."""
    from scipy import stats
    m = np.array(foto["visitas"]) >= 20
    return float(stats.spearmanr(np.array(foto[k])[m], POT[m]).statistic) if m.sum() > 5 else float("nan")


def resumen() -> dict:
    out = {}
    for dc in sorted(p for p in DIR.iterdir() if p.is_dir()):
        base = {}
        for v in VARIANTES:
            R = {int(f.stem[1:]): json.loads(f.read_text()) for f in sorted((dc / v).glob("s*.json"))}
            if not R:
                continue
            m = {s: energia_mecanica(r) for s, r in R.items()}
            base = base or m
            ss = sorted(set(m) & set(base))
            out[f"{dc.name}/{v}"] = {
                "n": len(R), "energia_mecanica": XB.ic_media(list(m.values())),
                "contra_base": XB.ic_media([m[s] - base[s] for s in ss]) if v != "base" else None,
                "alguna_llegada": sum(any(r["ep"]["term"]) for r in R.values()),
                "llegan_al_criterio": sum(XF.medidas("montana", r)["montana_final"][1] for r in R.values()),
                "corr_spikes_energia": [round(float(np.nanmean([_corr(r["fotos"][k], "spikes") for r in R.values()])), 3)
                                        for k in range(len(FOTOS))],
                "corr_valor_energia": [round(float(np.nanmean([_corr(r["fotos"][k], "V") for r in R.values()])), 3)
                                       for k in range(len(FOTOS))]}
    (DIR / "resumen.json").write_text(json.dumps(out, indent=1, default=float))
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("correr")
    a.add_argument("--semillas", required=True)
    a.add_argument("--celdas", default="m0_t01,m3_t03")
    a.add_argument("--variantes", default=",".join(VARIANTES))
    sub.add_parser("resumen")
    args = ap.parse_args()
    if args.cmd == "correr":
        correr(XB._rango(args.semillas), args.celdas.split(","), args.variantes.split(","))
    else:
        for k, v in resumen().items():
            c = v["contra_base"]
            print(f"{k:28s} n={v['n']} energía mecánica {v['energia_mecanica']['media']:.3f}",
                  f"contra base {c['media']:+.3f} [{c['ic95'][0]:+.3f}, {c['ic95'][1]:+.3f}]" if c else "",
                  f"llegan {v['alguna_llegada']} criterio {v['llegan_al_criterio']}",
                  "corr spikes", v["corr_spikes_energia"], "corr V", v["corr_valor_energia"])


if __name__ == "__main__":
    main()
