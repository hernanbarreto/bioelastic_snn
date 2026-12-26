"""¿El daño en Pong es lo que la señal escribe en el actor o el mundo distinto que produce una conducta distinta?
(README, Explorar en la elección). Descriptivo, w 30, semillas piloto desde 230, 50 000 pasos.

Factorial en yugo de 2 x 2. En los primeros 10 000 pasos, una red actúa y un segundo actor, que nace igual, aprende
de esos mismos pasos: los mismos rasgos, actos, error de TD, crítico y corteza. En el paso 10 000 el segundo actor
toma el mando, la señal se apaga y la vida sigue. Lo único que cambia entre celdas:

                          el actor que hereda aprendió       el actor que hereda aprendió
                          solo de la vida (delta)            de la vida y de la señal (delta + delta_u)
  vivió como el default   dd  (= el default)                 ds
  vivió con la pieza      sd                                 ss  (= la pieza, apagada en 10 000)

  sp   como sd, pero la elegibilidad del que hereda usa su propia probabilidad, y no la de quien actuó

    python experiments/diag_yugo_pong.py correr A-B
    python experiments/diag_yugo_pong.py informe
"""
from __future__ import annotations

import json
import sys

import numpy as np

import exp_progreso as P
from exp_bateria import comparar, ic_media

C, PG = P.C, P.C.PG
SALIDA = P.SALIDA / "diagnostico_yugo"
CELDAS = ("dd", "ds", "sd", "ss", "sp")
W, MANDO, PASOS, TRABADA = 30.0, 10000, 50000, 0.8


def vida(celda: str, s: int) -> dict:
    conducta, escrito = celda
    P.VERSIONES["d"] = {} if celda == "dd" else dict(desconocido=W)
    cfg = C.cfg_pong("pong8", 10**9)
    ag = PG.AgentePong(cfg, s, "d")
    red, g = ag.red, ag.g
    H = np.zeros_like(red.W_a.w)                 # el actor que hereda
    Eh = np.zeros_like(H)                        # su traza, si usa su propia probabilidad
    conocer0, apr0, act0 = red._conocer, P._aprender, red.actuar

    def conocer(xr):                             # la cuenta del segundo crítico no se cobra: dd y ds viven igual
        n, c = red._syn, red.cuenta["syn_desconocido"]
        conocer0(xr)
        red._syn, red.cuenta["syn_desconocido"] = n, c

    def aprender(delta, gan):
        t = red.cuenta["pasos"]
        if t == MANDO:
            red.W_a.w = H.copy()
            if escrito == "p":
                red.W_a.eleg = Eh.copy()
        if t >= MANDO:
            red.delta_u = 0.0
            return apr0(red, delta, gan)
        du = red.delta_u
        if conducta == "d":
            red.delta_u = 0.0
        apr0(red, delta, gan)
        n_exp = float(np.clip(-red.tau * red.balance / g.E_eq, 0.0, 1.0))
        d = float(np.clip(delta + (red.w_des * n_exp * du if escrito == "s" else 0.0), -5, 5))
        u = g.eta_actor * gan * d / (1.0 + float(red.phi @ red.phi)) * (Eh if escrito == "p" else red.W_a.eleg)
        H[:] += u * (np.abs(u) >= red.resolucion)
        red.delta_u = du

    def actuar(sesgo, T):
        a = act0(sesgo, T)
        if escrito == "p" and red.cuenta["pasos"] < MANDO:
            z = (H @ red.phi + sesgo) / max(T, 1e-3)
            p = np.exp(z - z.max())
            p /= p.sum()
            Eh[:] = g.gamma * g.lam * Eh + np.outer(np.eye(len(p))[a] - p, red.phi)
        return a

    red.aprender, red.actuar = aprender, actuar
    if celda != "dd":
        red._conocer = conocer
    r = PG.jugar(ag, cfg, s, PASOS, serie=C.SERIE_PONG)
    tasas = [x[1] / max(x[1] + x[2], 1) for x in r["serie"]]
    return {"tasa_final": PG.metricas(r, corte=0.8)["resto"]["tasa_golpe"], "tasas": tasas,
            "tasa_10_20k": float(np.mean(tasas[4:8])), "E_mando": float(r["serie"][3][4]) if len(r["serie"][3]) > 4 else None}


def informe() -> None:
    R = {c: {f.stem: json.loads(f.read_text()) for f in (SALIDA / c).glob("s*.json")} for c in CELDAS}
    ss = sorted(set.intersection(*[set(r) for r in R.values()]))
    m = lambda c, k: np.array([R[c][s][k] for s in ss])  # noqa: E731
    f = lambda i, d=3: f"{i['media']:+.{d}f} [{i['ic95'][0]:+.{d}f}, {i['ic95'][1]:+.{d}f}]"  # noqa: E731
    print("n", len(ss))
    for c in CELDAS:
        t = m(c, "tasa_final")
        q = comparar(t, m("dd", "tasa_final"), t < TRABADA, m("dd", "tasa_final") < TRABADA)
        print(f"{c} final {t.mean():.3f}  10-20k {m(c, 'tasa_10_20k').mean():.3f}  trabadas {(t < TRABADA).sum()}"
              f"  contra dd {f(q)}  McNemar {q['mcnemar_solo_a']} a {q['mcnemar_solo_b']}")
    for k in ("tasa_final", "tasa_10_20k"):
        print(k, "\n  efecto de vivir distinto:", f(ic_media((m("sd", k) + m("ss", k) - m("dd", k) - m("ds", k)) / 2)),
              "\n  efecto de lo escrito:    ", f(ic_media((m("ds", k) + m("ss", k) - m("dd", k) - m("sd", k)) / 2)),
              "\n  interacción:             ", f(ic_media(m("ss", k) - m("sd", k) - m("ds", k) + m("dd", k))),
              "\n  propia menos la de quien actuó:", f(ic_media(m("sp", k) - m("sd", k))))


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior()         # medición cerrada: su «default» es el de entonces, sin sueño (README 6.26)
    if sys.argv[1] == "correr":
        for s in C._rango(sys.argv[2]):
            for c in CELDAS:
                fi = SALIDA / c / f"s{s}.json"
                if not fi.exists():
                    C._guardar(fi, vida(c, s))
            print("yugo", s, flush=True)
    else:
        informe()
