"""Versión nueva de la red: el default más las piezas que ayudan, por la regla 9 de README 2.5.
Criterios en `experiments/version_criterios.json`.

    python experiments/exp_version.py pong --conds sin_sueno,sueno --semillas 8000-8089
    python experiments/exp_version.py decidir            # la decisión preinscrita sobre el sueño de episodios

Las dos condiciones se corren pareadas por semilla y en la misma máquina, sin usar la caché del examen. Caché por
vida en `results/version/<mundo>/<cond>/s<semilla>.json`.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "experiments"))

import exp_bateria as XB  # noqa: E402
import exp_factorial as XF  # noqa: E402
import exp_pong as XP  # noqa: E402
from bioelastic.mundo.pong import VERSIONES  # noqa: E402

CRITERIOS = RAIZ / "experiments" / "version_criterios.json"
SALIDA = RAIZ / "results" / "version"
SUENO = json.loads((RAIZ / "experiments" / "examen_sueno_episodios.json").read_text())["cerebro"]
# desde la versión 0.3.0 el default duerme: «default» y «sueno» son la misma red, y «sin_sueno» es el default anterior
PIEZAS = {"default": {}, "sueno": SUENO, "sin_sueno": {"sueno": None}}


def version(cond: str) -> str:
    """Registra la condición como versión del cerebro, solo cuando se usa."""
    if not PIEZAS[cond]:
        return "default"
    VERSIONES[f"version_{cond}"] = PIEZAS[cond]
    return f"version_{cond}"


def vida_pong(cond: str, s: int, pasos: int | None = None) -> dict:
    """La vida de Pong del examen (sesión, 50 000 pasos fijos y el mundo que evoluciona hasta 150 000), con la
    cuenta del cerebro."""
    pc = XP._criterios()
    caja, original = {}, XP.fabrica

    def fabrica(c, cfg, semilla, rl=None):
        caja["ag"] = original(c, cfg, semilla, rl)
        return caja["ag"]

    XP.fabrica = fabrica
    try:
        r = XP.una_vida(version(cond), s, pasos or pc["pasos_vida_evolucion"],
                        pc["pasos_sesion"], False, desde=pc["evolucion_desde"], fija=pc["pasos_vida"])
    finally:
        XP.fabrica = original
    r["cond"] = cond
    r["cuenta"] = {k: float(v) for k, v in caja["ag"].red.cuenta.items()}
    return r


def correr_pong(conds: list[str], semillas: list[int]) -> None:
    for s in semillas:
        for c in conds:
            f = SALIDA / "pong" / c / f"s{s}.json"
            if f.exists():
                continue
            r = vida_pong(c, s)
            XF._guardar(f, r)
            print("pong", c, s, f"{r['segundos']:.0f}s", XF.resumen_vida("pong", r),
                  f"dormida {r['cuenta']['pasos_dormido']:.0f}", flush=True)


def ic(x, confianza: float) -> list:
    from scipy import stats
    x = np.asarray(x, float)
    h = float(stats.t.ppf(0.5 + confianza / 2, len(x) - 1)) * float(x.std(ddof=1)) / np.sqrt(len(x))
    return [float(x.mean() - h), float(x.mean() + h)]


def juicio(dif, base: float, margen: float, confianza: float) -> dict:
    """Los tres resultados de la regla 9. dif: candidato - default por semilla, más alto es mejor; base: media del
    default; margen: la fracción del valor del default que importa."""
    lo, hi = ic(dif, confianza)
    m, corte = float(np.mean(dif)), -margen * abs(base)
    v = ("daña" if hi < 0 and m <= corte else "no daña" if lo > corte else "faltan vidas")
    return {"n": len(dif), "default": base, "diferencia": m, "ic": [lo, hi], "confianza": confianza,
            "margen": corte, "juicio": v, "gana": bool(lo > 0)}


def decidir() -> dict:
    cr = json.loads(CRITERIOS.read_text())["sueno_pong"]
    M = {c: {int(f.stem[1:]): XF.medidas("pong", json.loads(f.read_text()))
             for f in (SALIDA / "pong" / c).glob("s*.json")} for c in ("sueno", "sin_sueno")}
    a0, a1 = cr["semillas"]
    ss = sorted(s for s in set(M["sueno"]) & set(M["sin_sueno"]) if a0 <= s < a1)
    out = {"n": len(ss)}
    if len(ss) not in cr["miradas"]:
        print(f"{len(ss)} pares: solo se decide con {cr['miradas']}")
        return out
    for k in ("pong_mundo", "pong_vida", "pong_sesion"):
        a, b = (np.array([M[c][s][k][0] for s in ss]) for c in ("sueno", "sin_sueno"))
        out[k] = juicio(a - b, float(b.mean()), cr["margen"], cr["confianza"])
    XF._guardar(SALIDA / "pong" / f"decision_{len(ss)}.json", out)
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pong")
    a.add_argument("--conds", default="sin_sueno,sueno")
    a.add_argument("--semillas", required=True)
    sub.add_parser("decidir")
    args = ap.parse_args()
    if args.cmd == "pong":
        correr_pong(args.conds.split(","), XB._rango(args.semillas))
    else:
        decidir()


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior("0.3.0")      # medido contra ese default (README 6.37)
    main()
