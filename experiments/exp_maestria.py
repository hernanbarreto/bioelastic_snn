"""Breakout: prueba de maestría (README 6.21). Vidas largas, hasta cumplir el ideal o hasta el tope de pasos.

El ideal, preinscrito en `experiments/bateria_criterios.json` (clave «maestria») antes de correr, se
juzga en ventanas de 50 000 pasos (5 bloques de 10 000):
  M1 no perder la pelota: pérdidas por cada 10 000 pasos no más que el peor de los controles
     programados con la misma información de un paso que la red, en las semillas piloto;
  M2 romper el muro entero: al menos un muro limpiado en la ventana;
  M3 eficiencia: ladrillos por golpe de paleta no menos que los de ese control (atrapar sin estrategia).
Se registran por bloque: pérdidas, ladrillos, golpes de paleta, ladrillos rotos desde arriba (la firma
del túnel), muros limpiados, la temperatura y la entropía de la política, la energía y los spikes. Cada
250 000 pasos, una evaluación de 10 000 pasos de una copia congelada de la red (sin plasticidad) con la
política casi determinista (temperatura 0.05, el piso de `Emocion`): separa el ruido de la política.

    python experiments/exp_maestria.py referencias          # controles programados, semillas piloto 100 a 109
    python experiments/exp_maestria.py correr COND --semillas 30-39 [--max 3000000]
    python experiments/exp_maestria.py resumen
    python experiments/exp_maestria.py videos

Puntos de control por semilla cada 250 000 pasos (pickle, fuera del repositorio): una corrida cortada
se retoma desde el último.
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import os
import pathlib
import pickle
import sys
import time

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "experiments"))

from bioelastic.mundo import breakout as BK  # noqa: E402
from bioelastic.mundo.juegos import AgenteCerebro  # noqa: E402
from bioelastic.mundo.rl_juegos import AgenteACLambda  # noqa: E402

CRITERIOS = RAIZ / "experiments" / "bateria_criterios.json"
DIR = RAIZ / "results" / "juegos" / "breakout" / "maestria"
BLOQUE = 10000
EVAL_CADA = 250000
EVAL_PASOS = 10000
BUFFER = 450


def _crit() -> dict:
    return json.loads(CRITERIOS.read_text())["maestria"]


def _codigo() -> str:
    from exp_bateria import codigo
    return codigo()


def fabrica(cond: str, semilla: int, mundo):
    if cond == "planificador":
        return BK.AgentePlanificador(mundo)
    if cond == "planificador_vector":
        return BK.AgentePlanificadorVector()
    if cond == "acl":
        kw = json.loads(CRITERIOS.read_text())["breakout"]["rl_hiperparametros"]["acl"]
        return AgenteACLambda(BK.Interfaz, semilla, **kw)
    return AgenteCerebro(BK.Interfaz, semilla, cond)


def _entropia(p) -> float:
    p = np.asarray(p, float)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def evaluar(agente, semilla: int, pasos: int = EVAL_PASOS) -> dict:
    """Copia congelada de la red con la política casi determinista, en un mundo con otra semilla."""
    ag = copy.deepcopy(agente)
    if isinstance(ag, AgenteCerebro):
        ag.red.capas = []
        ag.red.aprender = lambda *a, **k: None
        ag.emo.temperatura = lambda: 0.05
    m = BK.MundoBreakout(BK.ConfigBreakout(), 900000 + semilla)
    o = m.observar()
    for _ in range(pasos):
        o = m.paso(ag.paso(o))
    lad = sum(e[2] for e in m.episodios) + m._ep[2]
    return {"perdidas_por_10k": len(m.episodios) / pasos * 1e4, "ladrillos_por_golpe": lad / max(m.golpes, 1),
            "ladrillos_por_paso": lad / pasos, "muros": m.limpiezas}


def juzgar(bloques: list, crit: dict) -> dict | None:
    """Ventana de los últimos `ventana_bloques` bloques: ¿cumple M1, M2 y M3?"""
    k = crit["ventana_bloques"]
    if len(bloques) < k:
        return None
    w = bloques[-k:]
    pasos = sum(b["pasos"] for b in w)
    perd = sum(b["perdidas"] for b in w)
    lad = sum(b["ladrillos"] for b in w)
    gol = sum(b["golpes"] for b in w)
    muros = sum(b["muros"] for b in w)
    v = {"t": w[-1]["t"], "perdidas_por_10k": perd / pasos * 1e4, "muros": muros,
         "ladrillos_por_golpe": lad / max(gol, 1), "ladrillos_por_paso": lad / pasos}
    v["M1"] = v["perdidas_por_10k"] <= crit["M1_perdidas_por_10k"]
    v["M1_absoluto"] = v["perdidas_por_10k"] <= crit["M1_absoluto_perdidas_por_10k"]
    v["M2"] = muros >= 1
    v["M3"] = v["ladrillos_por_golpe"] >= crit["M3_ladrillos_por_golpe"]
    v["maestria"] = v["M1"] and v["M2"] and v["M3"]
    return v


def meseta(bloques: list, crit: dict) -> dict | None:
    """Adenda de la meseta (preinscrita antes de seguir con las semillas 31 a 39): compara los últimos
    `meseta_bloques` bloques con los `meseta_bloques` anteriores. Hay mejora si el IC 95 % (t de Welch
    sobre los bloques de 10 000 pasos) de la mejora en pérdidas por 10 000 pasos o en ladrillos por
    episodio queda entero sobre 0. Sin mejora en ninguna de las dos, la vida está en meseta."""
    from scipy import stats
    k = crit["meseta_bloques"]
    if len(bloques) < 2 * k:
        return None
    a, b = bloques[-k:], bloques[-2 * k:-k]

    def ic(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        d = x.mean() - y.mean()
        se = np.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y))
        h = float(stats.t.ppf(0.975, len(x) + len(y) - 2)) * se
        return [float(d), float(d - h), float(d + h)]

    perd = lambda w: [-bl["perdidas"] for bl in w]  # noqa: E731  (menos pérdidas es mejor)
    lpe = lambda w: [bl["ladrillos"] / max(bl["perdidas"], 1) for bl in w]  # noqa: E731
    v = {"t": bloques[-1]["t"] + bloques[-1]["pasos"], "mejora_perdidas": ic(perd(a), perd(b)),
         "mejora_ladrillos_por_episodio": ic(lpe(a), lpe(b))}
    v["meseta"] = not (v["mejora_perdidas"][1] > 0 or v["mejora_ladrillos_por_episodio"][1] > 0)
    return v


def vida(cond: str, semilla: int, max_pasos: int, d: pathlib.Path) -> dict:
    crit = _crit()
    d.mkdir(parents=True, exist_ok=True)
    f_pk = d / f"s{semilla}.pkl"
    if f_pk.exists():
        with open(f_pk, "rb") as fh:
            st = pickle.load(fh)
    else:
        m = BK.MundoBreakout(BK.ConfigBreakout(), semilla)
        st = {"m": m, "ag": fabrica(cond, semilla, m), "o": None, "t": 0, "bloques": [], "evals": [],
              "eventos": {}, "clips": {}, "buffer": collections.deque(maxlen=BUFFER), "b": None,
              "entre_golpes_arriba": 0, "segundos": 0.0, "maestria": None, "ventanas": []}
        st["o"] = st["m"].observar()
    m, ag = st["m"], st["ag"]
    t0 = time.time()
    pendiente = None          # clip que se completa con unos pasos después del evento
    st.setdefault("corte", None)
    st.setdefault("mesetas", [])
    while st["t"] < max_pasos and st["maestria"] is None and st["corte"] is None:
        if st["b"] is None:
            st["b"] = {"t": st["t"], "pasos": 0, "perdidas": 0, "ladrillos": 0, "golpes": 0, "arriba": 0, "muros": 0,
                       "temperatura": 0.0, "entropia": 0.0, "E": 0.0, "spikes": 0.0}
        b = st["b"]
        o = st["o"]
        a = ag.paso(o)
        if isinstance(ag, AgenteCerebro):
            b["temperatura"] += ag.emo.temperatura()
            b["entropia"] += _entropia(ag.red.pi)
        elif hasattr(ag, "_cache_prev"):
            b["entropia"] += _entropia(ag._cache_prev[4])
        s_, y_ = float(getattr(ag, "spikes", 0)), float(getattr(ag, "sinapsis", 0))
        o = m.paso(a, s_, y_)
        st["o"] = o
        st["t"] += 1
        b["pasos"] += 1
        b["perdidas"] += int(o.perdida)
        b["ladrillos"] += o.ladrillos
        b["golpes"] += int(m.golpe)
        b["arriba"] += m.desde_arriba
        b["muros"] += int(m.limpio)
        b["E"] += o.E
        b["spikes"] += s_
        cu = m.cuadro()
        st["buffer"].append(cu)
        # eventos: primer muro limpiado y primer túnel (3 o más ladrillos desde arriba entre dos golpes)
        st["entre_golpes_arriba"] = 0 if (m.golpe or o.perdida) else st["entre_golpes_arriba"] + m.desde_arriba
        if m.limpio and "muro" not in st["eventos"]:
            st["eventos"]["muro"] = st["t"]
            pendiente = ("muro", 30)
        if st["entre_golpes_arriba"] >= 3 and "tunel" not in st["eventos"]:
            st["eventos"]["tunel"] = st["t"]
            pendiente = ("tunel", 60)
        if pendiente is not None:
            nombre, quedan = pendiente
            if quedan <= 0:
                st["clips"][nombre] = list(st["buffer"])
                pendiente = None
            else:
                pendiente = (nombre, quedan - 1)
        if st["t"] <= BUFFER:
            st["clips"]["inicio"] = list(st["buffer"])
        if b["pasos"] == BLOQUE:
            for k in ("temperatura", "entropia", "E", "spikes"):
                b[k] /= BLOQUE
            st["bloques"].append(b)
            st["b"] = None
            v = juzgar(st["bloques"], crit)
            if v is not None:
                st["ventanas"].append(v)
                if v["maestria"]:
                    st["maestria"] = v
                    st["clips"]["maestria"] = list(st["buffer"])
        if st["t"] % EVAL_CADA == 0:
            st["evals"].append({"t": st["t"], **evaluar(ag, semilla)})
            if "meseta_bloques" in crit and st["t"] >= crit.get("meseta_desde", 0):
                ms = meseta(st["bloques"], crit)
                if ms is not None:
                    st["mesetas"].append(ms)
                    if ms["meseta"]:
                        st["corte"] = ms
            st["segundos"] += time.time() - t0
            t0 = time.time()
            tmp = f_pk.with_suffix(".tmp")
            with open(tmp, "wb") as fh:
                pickle.dump(st, fh)
            os.replace(tmp, f_pk)
            u = st["ventanas"][-1] if st["ventanas"] else {}
            print(f"{cond} s{semilla} t {st['t']} perdidas/10k {u.get('perdidas_por_10k', -1):.1f} "
                  f"muros {u.get('muros', 0)} lad/golpe {u.get('ladrillos_por_golpe', 0):.3f} "
                  f"eval {st['evals'][-1]['perdidas_por_10k']:.1f} temp {st['bloques'][-1]['temperatura']:.3f}",
                  flush=True)
    st["segundos"] += time.time() - t0
    st["clips"]["final"] = list(st["buffer"])
    out = {"cond": cond, "semilla": semilla, "pasos": st["t"], "max_pasos": max_pasos, "segundos": st["segundos"],
           "codigo": _codigo(), "bloques": st["bloques"], "ventanas": st["ventanas"], "evals": st["evals"],
           "eventos": st["eventos"], "maestria": st["maestria"], "corte_meseta": st["corte"],
           "mesetas": st["mesetas"],
           "episodios": len(m.episodios), "golpes": m.golpes, "limpiezas": m.limpiezas,
           "ladrillos_arriba": m.ladrillos_arriba}
    reg = d.parent / "videos" / "registros"
    reg.mkdir(parents=True, exist_ok=True)
    (reg / f"maestria_{cond}_s{semilla}.json").write_text(json.dumps(
        {"juego": "breakout", "version": cond, "semilla": semilla, "tipo_semilla": "medición" if semilla < 100 else "calibración",
         "codigo": out["codigo"], "cfg": {}, "clips": st["clips"], "eventos": st["eventos"]}))
    return out


def correr(cond: str, semillas: list[int], max_pasos: int) -> None:
    d = DIR / cond
    for s in semillas:
        f = d / f"s{s}.json"
        if f.exists():
            continue
        out = vida(cond, s, max_pasos, d)
        tmp = f.with_suffix(".tmpj")
        tmp.write_text(json.dumps(out, default=float))
        os.replace(tmp, f)
        pk = d / f"s{s}.pkl"
        if pk.exists():
            os.replace(pk, d / f"s{s}_final.pkl")      # estado final, para el diagnóstico (fuera del repo)
        print(f"FIN {cond} s{s} pasos {out['pasos']} maestria {bool(out['maestria'])} "
              f"meseta {bool(out['corte_meseta'])} eventos {out['eventos']}", flush=True)


def resumen() -> dict:
    out = {}
    for d in sorted(p for p in DIR.iterdir() if p.is_dir() and p.name != "videos"):
        R = [json.loads(f.read_text()) for f in sorted(d.glob("s*.json"))]
        if not R:
            continue
        filas = []
        crit = _crit()
        for r in R:
            if "mesetas" not in r and "meseta_bloques" in crit:
                # vidas medidas antes de la adenda: la regla aplicada después, solo para informar
                ms = [meseta(r["bloques"][:k], crit) for k in range(1, len(r["bloques"]) + 1)
                      if (k * BLOQUE) % EVAL_CADA == 0 and k * BLOQUE >= crit.get("meseta_desde", 0)]
                ms = [m for m in ms if m is not None]
                r["mesetas"] = ms
                r["corte_meseta_retro"] = next((m for m in ms if m["meseta"]), None)
            ult = r["ventanas"][-1] if r["ventanas"] else {}
            mejor = min(r["ventanas"], key=lambda v: v["perdidas_por_10k"]) if r["ventanas"] else {}
            filas.append({"semilla": r["semilla"], "pasos": r["pasos"], "maestria": bool(r["maestria"]),
                          "t_maestria": r["maestria"]["t"] if r["maestria"] else None,
                          "corte_meseta": (r.get("corte_meseta") or {}).get("t"),
                          "corte_meseta_retro": (r.get("corte_meseta_retro") or {}).get("t"),
                          "primer_muro": r["eventos"].get("muro"), "primer_tunel": r["eventos"].get("tunel"),
                          "ultima_ventana": ult, "mejor_ventana": mejor,
                          "eval_final": r["evals"][-1] if r["evals"] else None,
                          "fraccion_desde_arriba": r["ladrillos_arriba"] / max(1, sum(b["ladrillos"] for b in r["bloques"]))})
        out[d.name] = {"n": len(R), "maestria": sum(f["maestria"] for f in filas),
                       "algun_muro": sum(f["primer_muro"] is not None for f in filas),
                       "algun_tunel": sum(f["primer_tunel"] is not None for f in filas), "vidas": filas}
    (DIR / "resumen.json").write_text(json.dumps(out, indent=1, default=float))
    return out


def videos() -> list:
    import juegos_video as JV
    rutas = []
    reg = DIR / "videos" / "registros"
    car = DIR.parent / "videos" / "maestria"
    car.mkdir(parents=True, exist_ok=True)
    nombres = {"inicio": "Inicio de la vida", "muro": "Primer muro limpiado", "tunel": "Primer túnel",
               "maestria": "Ventana que cumple la maestría", "final": "Final de la vida"}
    for f in sorted(reg.glob("maestria_*.json")):
        r = json.loads(f.read_text())
        for k, sub in nombres.items():
            if k in r["clips"] and r["clips"][k]:
                g = dict(r)
                g["grabacion"] = [{"cuadros": r["clips"][k]}]
                ev = r["eventos"].get(k)
                s = f"{sub} (paso {JV._miles(ev)})" if ev else sub
                out = car / f"{f.stem}_{k}.mp4"
                JV.video_clips(g, [(r["clips"][k], s)], str(out))
                rutas.append(out)
    return rutas


def diagnostico_politica(agente, semilla: int, pasos: int = 10000) -> dict:
    """Qué aprendió la política (descriptivo). El planificador con el estado exacto juega (estados de
    buen juego); en cada paso con la pelota bajando se pregunta a una copia congelada de la red qué
    haría con la paleta en otra columna al azar (la misma observación con la paleta movida), y se
    compara su acto más probable con el correcto: ir hacia la columna de llegada (lo que exige el
    ideal) y, aparte, ir hacia la columna actual de la pelota (seguirla). Por pasos que faltan para que
    la pelota llegue a la fila 8."""
    ag = copy.deepcopy(agente)
    cer = isinstance(ag, AgenteCerebro)
    rng = np.random.default_rng(semilla + 4242)
    m = BK.MundoBreakout(BK.ConfigBreakout(), 800000 + semilla)
    plan = BK.AgentePlanificador(m)
    o = m.observar()
    acc = -1
    por_dist = {}

    def acto(oo):
        x = BK.codificar(oo, acc)
        if cer:
            ag.red.percibir(np.concatenate([x, [1.0, 1.0]]), None)
            return int(np.argmax(ag.red.W_a.w @ ag.red.phi))
        return int(np.argmax(ag._adelante(x)[3]))

    ir = lambda obj, pos: BK.QUIETO if obj == pos else (BK.DER if obj > pos else BK.IZQ)  # noqa: E731
    for _ in range(pasos):
        g = m.env.env
        if g.ball_dir in (2, 3) and not o.nuevo:
            meta = BK.columna_llegada(int(g.ball_x), int(g.ball_y), int(g.ball_dir), g.brick_map, bool(g.strike))
            p = int(rng.integers(10))
            a = acto(o._replace(pos=p))
            dist = 8 - int(g.ball_y)
            k = "0-2" if dist <= 2 else "3-5" if dist <= 5 else "6-8"
            d = por_dist.setdefault(k, [0, 0, 0, 0])
            d[0] += 1
            d[1] += int(a == ir(meta, p))
            d[2] += int(a == ir(o.bx, p))
            d[3] += int(ir(meta, p) == ir(o.bx, p))
        acc = plan.paso(o)
        o = m.paso(acc)
    return {k: {"pasos": v[0], "hacia_la_llegada": v[1] / v[0], "hacia_la_pelota": v[2] / v[0],
                "llegada_y_pelota_coinciden": v[3] / v[0]} for k, v in sorted(por_dist.items())}


def diagnosticos() -> dict:
    out = {}
    for d in sorted(p for p in DIR.iterdir() if p.is_dir() and p.name != "videos"):
        for f in sorted(d.glob("s*_final.pkl")):
            with open(f, "rb") as fh:
                st = pickle.load(fh)
            sem = int(f.stem.split("_")[0][1:])
            out[f"{d.name}_s{sem}"] = {"t": st["t"], "politica": diagnostico_politica(st["ag"], sem)}
            print(d.name, sem, json.dumps(out[f"{d.name}_s{sem}"]), flush=True)
    (DIR / "diagnostico_politica.json").write_text(json.dumps(out, indent=1))
    return out


def referencias(semillas=range(100, 110), pasos: int = 100000) -> dict:
    """Los controles programados en las semillas piloto: fijan los umbrales de la maestría."""
    from bioelastic.mundo.juegos import vivir
    hacer = {"planificador": lambda m: BK.AgentePlanificador(m),
             "planificador_vector_memoria": lambda m: BK.AgentePlanificadorVector(memoria=True),
             "planificador_vector": lambda m: BK.AgentePlanificadorVector(memoria=False),
             "seguidor": lambda m: BK.AgenteSeguidor()}
    out = {}
    for nombre, A in hacer.items():
        filas = []
        for s in semillas:
            m = BK.MundoBreakout(BK.ConfigBreakout(), s)
            r = vivir(A(m), m, pasos)
            lad = sum(e[2] for e in r["episodios"]) + m._ep[2]
            filas.append(dict(perdidas_por_10k=len(r["episodios"]) / pasos * 1e4,
                              ladrillos_por_golpe=lad / max(m.golpes, 1), ladrillos_por_paso=lad / pasos,
                              muros_por_10k=m.limpiezas / pasos * 1e4,
                              fraccion_desde_arriba=m.ladrillos_arriba / max(lad, 1)))
        out[nombre] = {k: {"media": round(float(np.mean([f[k] for f in filas])), 4),
                           "min": round(float(min(f[k] for f in filas)), 4),
                           "max": round(float(max(f[k] for f in filas)), 4)} for k in filas[0]}
    res = {"semillas": f"{min(semillas)} a {max(semillas)}", "pasos": pasos, "controles": out}
    DIR.mkdir(parents=True, exist_ok=True)
    (DIR / "referencias_controles.json").write_text(json.dumps(res, indent=1))
    return res


def _rango(s: str) -> list[int]:
    out = []
    for p in s.split(","):
        a, _, b = p.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("correr")
    a.add_argument("cond")
    a.add_argument("--semillas", default="30-39")
    a.add_argument("--max", type=int, default=None)
    sub.add_parser("resumen")
    sub.add_parser("videos")
    sub.add_parser("referencias")
    sub.add_parser("diagnostico")
    args = ap.parse_args()
    if args.cmd == "correr":
        correr(args.cond, _rango(args.semillas), args.max or _crit()["max_pasos"])
    elif args.cmd == "diagnostico":
        diagnosticos()
    elif args.cmd == "referencias":
        print(json.dumps(referencias()["controles"], indent=1))
    elif args.cmd == "resumen":
        print(json.dumps({k: {x: v[x] for x in ("n", "maestria", "algun_muro", "algun_tunel")}
                          for k, v in resumen().items()}, indent=1))
    else:
        for r in videos():
            print(r)


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior()         # medición cerrada: su «default» es el de entonces, sin sueño (README 6.26)
    main()
