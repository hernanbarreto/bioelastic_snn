"""Causas aisladas de la curiosidad (C) y de los grupos prospectivos (D) (README, Curiosidad y memoria
temporal). Descriptivo, en semillas piloto, sin tocar criterios. Cada variante cambia una sola cosa:

  default          el default vigente
  default2         el default otra vez, en la segunda máquina (el entorno se reemplazó a mitad del diagnóstico)
  cu               C con el w fijado
  cu_barajada      el mismo premio intrínseco, pero la novedad de cada paso es la de otro paso al azar de los
                   últimos 1 000: el mismo tamaño, sin dirección
  cu_tarde         C sin el transitorio del nacimiento: la novedad cuenta desde el paso 4 000
  cu_w1            C con el premio nueve veces más chico (w 1): la escala
  cu_se_apaga      C que se apaga para siempre cuando la vida ya llega al criterio (CartPole: la media de 20
                   episodios pasa los 110 pasos): si el daño es seguir premiando lo nuevo cuando ya sabe. El
                   aviso viene de afuera: es una ablación, no una pieza
  cu_gasto         C que paga, en promedio, el gasto del default en la misma semilla (CartPole): el gasto
  pr               D
  pr_sin_ensenar   los grupos prospectivos aprenden y se cobran, pero su error no baja a las ocultas

    python experiments/diag_curiosidad.py correr {pong|montana|breakout|carro|w4} VARIANTE[,VARIANTE] A-B
    python experiments/diag_curiosidad.py informe
"""
from __future__ import annotations

import json
import pathlib
import sys
from collections import deque

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RAIZ), str(RAIZ / "experiments")]

import exp_curiosidad as C  # noqa: E402
from bioelastic.mundo import pong as PG  # noqa: E402
from bioelastic.mundo.cerebro import CerebroTasas  # noqa: E402

SALIDA = C.SALIDA / "diagnostico"
BASE = {"default": "default", "default2": "default", "cu": "cu", "cu_barajada": "cu", "cu_tarde": "cu", "cu_w1": "cu_1",
        "cu_se_apaga": "cu", "cu_gasto": "cu", "pr": "pr", "pr_sin_ensenar": "pr"}
PASOS = {"pong": 50000, "carro": 50000, "montana": 100000, "breakout": 200000}
MEDIDA: dict = {}
_aprender = CerebroTasas.aprender
_init = CerebroTasas.__init__


def poner(variante: str) -> None:
    """Instala la variante en el cerebro (solo en este proceso) y las medidas de la vida."""
    MEDIDA.clear()
    MEDIDA.update(rint=0.0, delta=0.0, cota=0, n=0, d_ant=0.0, d_pro=0.0, n_pro=0)
    azar = np.random.default_rng(77)
    cola: deque = deque(maxlen=1000)

    def aprender(self, delta, ganancia):
        if self.w_cur > 0:
            if variante == "cu_barajada":
                cola.append(self.novedad)
                self.novedad = cola[int(azar.integers(len(cola)))]
            elif (variante == "cu_tarde" and self.cuenta["pasos"] < 4000) or MEDIDA.get("apagada"):
                self.novedad = 0.0
        _aprender(self, delta, ganancia)
        MEDIDA["n"] += 1
        MEDIDA["rint"] += self.r_int if self.w_cur > 0 else 0.0
        MEDIDA["delta"] += abs(float(delta))
        MEDIDA["cota"] += abs(float(delta) + (self.r_int if self.w_cur > 0 else 0.0)) >= 5.0

    def init(self, *a, **k):
        _init(self, *a, **k)
        if not self.gammas_p:
            return
        red, orig = self.red, self.red.deltas

        def deltas(e, t):
            d = orig(e, t)
            L = red.L
            pro = not np.any(d[L][:4]) and np.any(d[L][4:])
            t_ = float(np.sqrt(sum(float((d[l] ** 2).sum()) for l in range(1, L))))
            MEDIDA["d_pro" if pro else "d_ant"] += t_
            MEDIDA["n_pro"] += pro
            if pro and variante == "pr_sin_ensenar":
                d = [x if (x is None or l == L) else np.zeros_like(x) for l, x in enumerate(d)]
            return d

        red.deltas = deltas

    CerebroTasas.aprender = aprender
    CerebroTasas.__init__ = init


def vida_pong(variante: str, s: int) -> dict:
    """La vida fija de Pong (8 sitios, 50 000 pasos), con lo que premia la novedad y lo que saben los grupos."""
    cfg = C.cfg_pong("pong8", 10**9)
    ag = PG.AgentePong(cfg, s, C.version(BASE[variante]))
    orig = ag.paso
    reg = {"dist": [], "nov": [], "P": [], "s": [], "lleg": []}

    def paso(o):
        a = orig(o)
        if ag.red.conteo is not None and o.bola:
            reg["dist"].append(abs(o.by - o.py))
            reg["nov"].append(ag.red.novedad)
        if ag.red.gammas_p:
            from bioelastic.mundo.pong import sitio
            reg["P"].append(ag.red.red.forward(ag.red._x_prev)[-1][4:].copy())
            reg["s"].append(PG.simbolo(sitio(o, cfg), cfg.sitios) if o.bola else -1)
            reg["lleg"].append(PG.llegada(o, cfg) - o.py if o.bola and o.vx > 0 else np.nan)
        return a

    ag.paso = paso
    r = PG.jugar(ag, cfg, s, PASOS["pong"], serie=C.SERIE_PONG)
    from exp_pong import recortar
    out = {"sesion_largo": PG.metricas(recortar(r, 10000))["resto"]["largo_medio"],
           "tasa_final": PG.metricas(r, corte=0.8)["resto"]["tasa_golpe"], "spikes": r["spikes_por_paso"]}
    if reg["dist"]:
        d, n = np.array(reg["dist"]), np.array(reg["nov"])
        k = min(10000, len(d))
        for nom, a, b in (("sesion", 200, k), ("resto", k, len(d))):
            if b - a > 100:
                out[f"corr_novedad_distancia_{nom}"] = float(np.corrcoef(d[a:b], n[a:b])[0, 1])
                q = np.quantile(d[a:b], [0.25, 0.75])
                out[f"novedad_lejos_sobre_cerca_{nom}"] = float(n[a:b][d[a:b] >= q[1]].mean()
                                                                / n[a:b][d[a:b] <= q[0]].mean())
    if reg["P"]:
        P, S, Y = np.array(reg["P"]), np.array(reg["s"]), np.array(reg["lleg"])
        T0 = len(S) - 10000
        G = np.zeros((len(S), 8))
        for k, g in enumerate(C.GAMMAS_D):
            acc = np.full(4, 0.25)
            for t in range(len(S) - 2, -1, -1):
                if S[t + 1] >= 0:
                    acc = (1 - g) * np.eye(4)[S[t + 1]] + g * acc
                G[t, 4 * k:4 * k + 4] = acc
        v = np.arange(T0, len(S) - 100)
        for k, g in enumerate(C.GAMMAS_D):
            a, b = P[v][:, 4 * k:4 * k + 4], G[v][:, 4 * k:4 * k + 4]
            out[f"r2_grupo_{g}"] = float(1 - ((a - b) ** 2).sum() / ((b - b.mean(0)) ** 2).sum())
        w = v[np.isfinite(Y[v])]
        out["r2_llegada_desde_ocupacion_real"] = C.sonda(G[w], P[w], Y[w]).get("ocultas")
        out["r2_llegada_desde_grupos"] = C.sonda(P[w], G[w], Y[w]).get("ocultas")
    return out


def vida_carro(variante: str, s: int) -> dict:
    """CartPole: cuándo premia la novedad (por cuartos de la vida) y qué premia (el ángulo del péndulo)."""
    from bioelastic.mundo.juegos import AgenteCerebro
    mod, Cfg, Mundo = C.JUEGOS["carro"]
    P, m = PASOS["carro"], Mundo(Cfg(), s)
    ag = AgenteCerebro(mod.Interfaz, s, C.version(BASE[variante]))
    f = 1.0
    if variante == "cu_gasto":
        a, b = (json.loads((SALIDA / "carro" / v / f"s{s}.json").read_text()) for v in ("default", "cu"))
        f = a["spikes"] / b["spikes"]
    o, spk, rint, dl, nec, ang, nov = m.observar(), 0.0, [], [], [], [], []
    ant = dict(MEDIDA)
    for t in range(P):
        a = ag.paso(o)
        ang.append(abs(o.s[2]))
        nov.append(ag.red.novedad)
        rint.append(MEDIDA["rint"] - ant["rint"])
        dl.append(MEDIDA["delta"] - ant["delta"])
        nec.append(rint[-1] > 0)
        ant = dict(MEDIDA)
        spk += ag.spikes
        o = m.paso(a, ag.spikes * f, ag.sinapsis * f)
        if variante == "cu_se_apaga" and not MEDIDA.get("apagada") and len(m.episodios) >= 20:
            if np.mean([e[1] - e[0] for e in m.episodios[-20:]]) >= 110:
                MEDIDA["apagada"] = True
                MEDIDA["paso_apagada"] = t + 1
    from exp_bateria import compactar
    x = C.metricas("carro", {"ep": compactar(m.episodios), "pasos": m.t, "spikes_por_paso": spk / P, "serie": []})
    out = {"final": x["final"], "pasos_hasta": x["pasos_hasta"], "spikes": spk / P, "E_final": float(o.E),
           "paso_apagada": float(MEDIDA.get("paso_apagada", P))}
    q = P // 4
    for i in range(4):
        v = slice(i * q, (i + 1) * q)
        out[f"rint_cuarto{i + 1}"] = float(np.mean(rint[v]))
        out[f"premia_cuarto{i + 1}"] = float(np.mean(nec[v]))
        out[f"delta_abs_cuarto{i + 1}"] = float(np.mean(dl[v]))
    if ag.red.conteo is not None:
        A, N = np.array(ang[2 * q:]), np.array(nov[2 * q:])
        c = np.quantile(A, [0.25, 0.75])
        if N.any():
            out["novedad_inclinado_sobre_derecho"] = float(N[A >= c[1]].mean() / N[A <= c[0]].mean())
    ep = [e[1] - e[0] for e in m.episodios]
    fin = [e[1] for e in m.episodios]
    for i in range(4):
        z = [l for l, t in zip(ep, fin) if i * q < t <= (i + 1) * q]
        out[f"largo_cuarto{i + 1}"] = float(np.mean(z)) if z else float(P)
    return out


def correr(mundo: str, variantes: list[str], semillas: list[int]) -> None:
    C.registrar_versiones()
    for v in variantes:
        for s in semillas:
            f = SALIDA / mundo / v / f"s{s}.json"
            if f.exists():
                continue
            poner(v)
            if mundo == "pong":
                out = vida_pong(v, s)
            elif mundo == "carro":
                out = vida_carro(v, s)
            elif mundo == "w4":
                N = C._necesidad()
                N.CONDICIONES["diag"] = N.CONDICIONES["vm" if v == "default" else BASE[v]]
                r = N.vida("diag", s)
                out = {"vida": r["vida"], "anticipacion": r["pred_real_acierto"], "balance": r["balance_por_paso"],
                       **{f"{k}_paso": r["flujos"][k] / r["vida"] for k in ("ingreso", "gasto", "penalidad")}}
            else:
                r = C.vida_juego(mundo, BASE[v], s, PASOS[mundo])
                m = C.metricas(mundo, r)
                out = {k: float(x) for k, x in m.items() if isinstance(x, (int, float, bool))}
            n = max(MEDIDA["n"], 1)
            out.update(r_int_medio=MEDIDA["rint"] / n, delta_abs_medio=MEDIDA["delta"] / n, frac_en_la_cota=MEDIDA["cota"] / n)
            if MEDIDA["n_pro"]:
                out["norma_error_ocultas_prospectivo_sobre_anticipacion"] = MEDIDA["d_pro"] / max(MEDIDA["d_ant"], 1e-12)
            C._guardar(f, out)
            print(mundo, v, s, {k: round(float(x), 3) for k, x in out.items() if x is not None}, flush=True)


def informe() -> None:
    from exp_bateria import ic_media
    res = {}
    for dm in sorted(p for p in SALIDA.iterdir() if p.is_dir()):
        R = {d.name: {f.stem: json.loads(f.read_text()) for f in d.glob("s*.json")} for d in dm.iterdir() if d.is_dir()}
        for v, r in R.items():
            ks = sorted({k for x in r.values() for k in x})
            out = {"n": len(r), "medias": {k: float(np.nanmean([x[k] for x in r.values() if x.get(k) is not None])) for k in ks}}
            b = R.get("default", {})
            ss = sorted(set(r) & set(b))
            if v != "default" and len(ss) > 1:
                out["contra_default"] = {k: ic_media([r[s][k] - b[s][k] for s in ss]) for k in ks
                                         if all(k in b[s] and k in r[s] for s in ss)}
            res[f"{dm.name}:{v}"] = out
    C._guardar(SALIDA / "informe.json", res)
    for k, v in res.items():
        print(k, v["n"], {a: round(b, 4) for a, b in v["medias"].items()})
        for a, b in v.get("contra_default", {}).items():
            print("    ", a, round(b["media"], 4), [round(z, 4) for z in b["ic95"]])


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior()         # medición cerrada: su «default» es el de entonces, sin sueño (README 6.26)
    if sys.argv[1] == "correr":
        correr(sys.argv[2], sys.argv[3].split(","), C._rango(sys.argv[4]))
    else:
        informe()
