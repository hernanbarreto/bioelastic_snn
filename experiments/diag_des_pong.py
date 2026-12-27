"""Causa del daño del valor de lo desconocido en Pong (README, Curiosidad por progreso). Descriptivo, en las
semillas piloto de la compuerta, 50 000 pasos, w 30, sin tocar criterios. Cada variante cambia una sola cosa:

  default
  des          la pieza
  azar         el mismo delta_u, el de otro paso al azar de los últimos 1 000: el tamaño, sin dirección
  corta        delta_u se apaga en el paso 4 000: solo el arranque
  tarde        delta_u se apaga hasta el paso 4 000: sin el arranque
  borra        en el paso 10 000 se resta del actor todo lo que le enseñó delta_u, y delta_u se apaga. Contra
               corta10: lo mismo sin restar. Si restar rescata, el daño es lo que queda escrito en el actor
  corta10      delta_u se apaga en el paso 10 000

    python experiments/diag_des_pong.py correr VARIANTE[,VARIANTE] A-B
    python experiments/diag_des_pong.py informe
"""
from __future__ import annotations

import json
import sys
from collections import deque

import numpy as np

import exp_progreso as P
from exp_bateria import ic_media

C = P.C
PG = C.PG
SALIDA = P.SALIDA / "diagnostico_des_pong"
W = 30


def vida(v: str, s: int) -> dict:
    P.VERSIONES["d"] = {} if v == "default" else dict(desconocido=float(W))
    cfg = C.cfg_pong("pong8", 10**9)
    ag = PG.AgentePong(cfg, s, "d")
    red = ag.red
    azar, cola = np.random.default_rng(77), deque(maxlen=1000)
    Wx = np.zeros_like(red.W_a.w)                # lo que delta_u escribió en el actor
    reg = {k: [] for k in ("pmax", "dist", "Vu", "du", "bola", "d")}
    apr = P._aprender

    def aprender(delta, gan):
        t = red.cuenta["pasos"]
        if red.w_des > 0:
            if v == "azar":
                cola.append(red.delta_u)
                red.delta_u = cola[int(azar.integers(len(cola)))]
            if (v == "corta" and t >= 4000) or (v == "tarde" and t < 4000) or (v in ("borra", "corta10") and t >= 10000):
                red.delta_u = 0.0
            if v == "borra" and t == 10000:
                red.W_a.w -= Wx
        antes = red.W_a.w.copy() if v == "borra" and t < 10000 else None
        apr(red, delta, gan)
        reg["du"].append(red.r_int)
        reg["d"].append(float(delta))
        if antes is not None:
            tot = float(np.clip(delta + red.r_int, -5, 5))
            if tot != 0.0:
                Wx[:] += (red.W_a.w - antes) * (red.r_int / tot)

    red.aprender = aprender
    orig = ag.paso

    def paso(o):
        a = orig(o)
        reg["pmax"].append(float(red.pi.max()))
        reg["dist"].append(abs(o.by - o.py) if o.bola else np.nan)
        reg["Vu"].append(getattr(red, "_v_des", None) or 0.0)
        return a

    ag.paso = paso
    r = PG.jugar(ag, cfg, s, 50000, serie=C.SERIE_PONG)
    tasas = [x[1] / max(x[1] + x[2], 1) for x in r["serie"]]
    out = {"tasa_final": PG.metricas(r, corte=0.8)["resto"]["tasa_golpe"], "tasas": tasas,
           "norma_actor": float(np.linalg.norm(red.W_a.w)), "norma_escrita_por_du": float(np.linalg.norm(Wx))}
    d, V = np.array(reg["dist"]), np.array(reg["Vu"])
    for n, a, b in (("0-4k", 0, 4000), ("4k-10k", 4000, 10000), ("10k-fin", 10000, 50000)):
        x = slice(a, b)
        out[f"pmax_{n}"] = float(np.mean(reg["pmax"][x]))
        out[f"du_abs_{n}"] = float(np.mean(np.abs(reg["du"][x])))
        out[f"delta_abs_{n}"] = float(np.mean(np.abs(reg["d"][x])))
        out[f"dist_{n}"] = float(np.nanmean(d[x]))
        ok = np.isfinite(d[x])
        q = np.quantile(d[x][ok], [0.25, 0.75])
        out[f"Vu_lejos_{n}"] = float(V[x][ok][d[x][ok] >= q[1]].mean())
        out[f"Vu_cerca_{n}"] = float(V[x][ok][d[x][ok] <= q[0]].mean())
    return out


def informe() -> None:
    R = {d.name: {f.stem: json.loads(f.read_text()) for f in d.glob("s*.json")} for d in sorted(SALIDA.iterdir()) if d.is_dir()}
    b = R["default"]
    for v, r in R.items():
        ss = sorted(set(r) & set(b))
        t = [r[s]["tasa_final"] for s in ss]
        print(f"\n{v} n={len(ss)} tasa final {np.mean(t):.3f}; vidas bajo 0.8: {sum(x < 0.8 for x in t)}")
        for ref in ("default", "des", "corta10"):
            if ref in R and ref != v:
                q = sorted(set(r) & set(R[ref]))
                i = ic_media([r[s]["tasa_final"] - R[ref][s]["tasa_final"] for s in q])
                print(f"   contra {ref}: {i['media']:+.3f} [{i['ic95'][0]:+.3f}, {i['ic95'][1]:+.3f}]")
        print("  ", {k: round(float(np.mean([r[s][k] for s in ss])), 3) for k in r[ss[0]] if k not in ("tasas", "tasa_final")})


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior()         # medición cerrada: su «default» es el de entonces, sin sueño (README 6.26)
    if sys.argv[1] == "correr":
        for s in C._rango(sys.argv[3]):
            for v in sys.argv[2].split(","):
                f = SALIDA / v / f"s{s}.json"
                if not f.exists():
                    C._guardar(f, vida(v, s))
                    print(v, s, flush=True)
    else:
        informe()
