"""Batería de juegos (README 6.20): Breakout de MinAtar y MountainCar de Gymnasium.

Cada semilla es una vida de `pasos_vida` pasos en el mundo del juego; los episodios se suceden en la
misma vida. Condiciones: las versiones del cerebro (`pong.VERSIONES`), el RL chico (DQN y AC(lambda),
`rl_juegos.py`), el azar y los controles sin aprendizaje de cada juego.

    python experiments/exp_bateria.py correr JUEGO COND [COND ...] --semillas 0-29 [--grabar 0]
    python experiments/exp_bateria.py analizar JUEGO
    python experiments/exp_bateria.py piloto_rl JUEGO        # elección de hiperparámetros (semillas 100+)
    python experiments/exp_bateria.py videos JUEGO           # videos desde los registros

Caché por semilla (`results/bateria/<juego>/<dir>/<cond>/s<semilla>.json`): una corrida cortada se
retoma sin repetir.
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "experiments"))

from bioelastic.mundo import breakout as BK  # noqa: E402
from bioelastic.mundo import carro as CP  # noqa: E402
from bioelastic.mundo import montana as MC  # noqa: E402
from bioelastic.mundo.juegos import AgenteAzar, AgenteCerebro, media_movil_episodios, paso_hasta, vivir  # noqa: E402
from bioelastic.mundo.pong import VERSIONES  # noqa: E402
from bioelastic.mundo.rl_juegos import AgenteACLambda, AgenteDQN  # noqa: E402

CRITERIOS = RAIZ / "experiments" / "bateria_criterios.json"
RESULTADOS = RAIZ / "results" / "juegos"
VENTANA_SERIE = 5000

JUEGOS = {
    "breakout": dict(mod=BK, cfg=BK.ConfigBreakout, mundo=BK.MundoBreakout, controles={
        "seguidor": BK.AgenteSeguidor, "interceptor": BK.AgenteInterceptor}),
    "montana": dict(mod=MC, cfg=MC.ConfigMontana, mundo=MC.MundoMontana, controles={"bombeo": MC.AgenteBombeo}),
    # diagnóstico descriptivo, fuera de la medición preinscrita (README 6.20): acercarse a la meta también
    # paga (moldeado por energía mecánica, k 0.3); solo las versiones de la red, en semillas piloto
    "montana_moldeada": dict(mod=MC, cfg=functools.partial(MC.ConfigMontana, moldeado=0.3), mundo=MC.MundoMontana,
                             controles={"bombeo": MC.AgenteBombeo}),
    "carro": dict(mod=CP, cfg=CP.ConfigCarro, mundo=CP.MundoCarro, controles={"pd": CP.AgentePD}),
}


def _criterios() -> dict:
    return json.loads(CRITERIOS.read_text()) if CRITERIOS.exists() else {}


def codigo() -> str:
    h = subprocess.run(["git", "-C", str(RAIZ), "rev-parse", "--short=7", "HEAD"], capture_output=True,
                       text=True).stdout.strip()
    sucio = subprocess.run(["git", "-C", str(RAIZ), "status", "--porcelain", "--", "bioelastic"],
                           capture_output=True, text=True).stdout.strip()
    return f"v0.3-dev · {h}" + (" (con cambios sin commit)" if sucio else "")


def fabrica(juego: str, cond: str, semilla: int, rl: dict | None = None):
    J = JUEGOS[juego]
    it = J["mod"].Interfaz
    if cond in VERSIONES:
        return AgenteCerebro(it, semilla, cond)
    if cond == "azar":
        return AgenteAzar(it.N_ACTOS, semilla)
    if cond in J["controles"]:
        return J["controles"][cond](None, semilla)
    base, _, var = cond.partition(":")
    if var:
        kw = json.loads(var)
    else:
        rl = rl if rl is not None else _criterios()[juego]["rl_hiperparametros"]
        kw = dict(rl[base])
    return {"dqn": AgenteDQN, "acl": AgenteACLambda}[base](it, semilla, **kw)


def ventanas_video(pasos: int, largo: int) -> list[tuple[int, int]]:
    """Al principio, a un cuarto, a la mitad y al final de la vida."""
    return [(0, largo), (pasos // 4, pasos // 4 + largo), (pasos // 2, pasos // 2 + largo), (pasos - largo, pasos)]


def una_vida(juego: str, cond: str, semilla: int, pasos: int, grabar: int = 0, rl: dict | None = None) -> dict:
    J = JUEGOS[juego]
    t0 = time.time()
    m = J["mundo"](J["cfg"](), semilla)
    ag = fabrica(juego, cond, semilla, rl)
    r = vivir(ag, m, pasos, serie=VENTANA_SERIE, grabar=ventanas_video(pasos, grabar) if grabar else None)
    out = {"juego": juego, "cond": cond, "semilla": semilla, "pasos": r["pasos"], "segundos": time.time() - t0,
           "codigo": codigo(), "ep": compactar(r["episodios"]), "spikes_por_paso": r["spikes_por_paso"],
           "sinapsis_por_paso": r["sinapsis_por_paso"], "E_final": r["E_final"], "t_sin_energia": r["t_sin_energia"],
           "serie": r["serie"]}
    if hasattr(ag, "red"):
        out["cuenta"] = {k: float(v) for k, v in ag.red.cuenta.items()}
    if grabar:
        out["grabacion"] = r["grabacion"]
    return out


# ------------------------------------------------------------------ métricas por vida
def compactar(E: list) -> dict:
    """Episodios en forma compacta para el repositorio: fin, retorno y si terminó (1) o se cortó (0)."""
    return {"fin": [int(e[1]) for e in E], "ret": [round(float(e[2]), 3) for e in E],
            "term": [int(bool(e[4])) for e in E]}


def episodios_de(r: dict) -> list:
    """[inicio, fin, retorno, largo, terminó] de cada episodio, desde la forma compacta o la larga."""
    if "episodios" in r:
        return r["episodios"]
    ep = r["ep"]
    out, t0 = [], 0
    for f, x, k in zip(ep["fin"], ep["ret"], ep["term"]):
        out.append([t0, f, x, f - t0, bool(k)])
        t0 = f
    return out


def metricas_vida(juego: str, r: dict, crit: dict) -> dict:
    """Métricas preinscritas de una vida (README 6.20)."""
    E = episodios_de(r)
    c = crit.get(juego, {})
    T = r["pasos"]
    if juego == "breakout":
        mm = media_movil_episodios(E, 100, 2)
        final = float(mm[-1]) if len(mm) else 0.0
        u = c.get("umbral_retorno", 3.0)
        t_u = paso_hasta(E, u, 100, 2, True)
        pub = {}
        for f in c.get("cortes_publicados", []):
            k = [i for i, e in enumerate(E) if e[1] <= f]
            pub[str(f)] = float(mm[k[-1]]) if k else 0.0
        return {"final": final, "llega": t_u is not None, "pasos_hasta": float(t_u if t_u is not None else T),
                "episodios": len(E), "retorno_medio_vida": float(np.mean([e[2] for e in E])) if E else 0.0,
                "en_cortes": pub}
    if juego == "carro":
        mm = media_movil_episodios(E, 100, 2)
        u = c.get("umbral_retorno", 475.0)
        t_u = paso_hasta(E, u, 100, 2, True)
        X = np.array([not e[4] for e in E], bool)
        return {"final": float(mm[-1]) if len(mm) else 0.0, "llega": t_u is not None,
                "pasos_hasta": float(t_u if t_u is not None else T), "episodios": len(E),
                "fraccion_en_pie": float(X.mean()) if len(X) else 0.0,
                "largo_medio": float(np.mean([e[3] for e in E])) if E else 0.0}
    # montaña: retorno = -largo
    L = np.array([e[3] for e in E], float)
    X = np.array([e[4] for e in E], bool)
    mm = media_movil_episodios(E, 100, 2)
    final = float(mm[-1]) if len(mm) else -200.0
    u = c.get("umbral_retorno", -110.0)
    t_u = paso_hasta(E, u, 100, 2, True)
    t1 = next((e[1] for e in E if e[4]), None)
    k1 = next((i + 1 for i, e in enumerate(E) if e[4]), None)
    return {"final": final, "llega": t_u is not None, "pasos_hasta": float(t_u if t_u is not None else T),
            "episodios": len(E), "exitos": int(X.sum()), "fraccion_exitos": float(X.mean()) if len(X) else 0.0,
            "primer_exito": float(t1 if t1 is not None else T), "alguna_cima": t1 is not None,
            "primer_exito_episodio": float(k1 if k1 is not None else len(E) + 1),
            "largo_medio": float(L.mean()) if len(L) else 200.0}


def correr(juego: str, conds: list[str], semillas: list[int], d: pathlib.Path, pasos: int,
           grabar_semillas: set[int], grabar: int, rl: dict | None = None) -> None:
    for cond in conds:
        nombre = cond.replace(":", "_").replace('"', "").replace(" ", "").replace("{", "").replace("}", "")
        (d / nombre).mkdir(parents=True, exist_ok=True)
        for s in semillas:
            f = d / nombre / f"s{s}.json"
            if f.exists():
                continue
            res = una_vida(juego, cond, s, pasos, grabar if s in grabar_semillas else 0, rl)
            if "grabacion" in res:
                reg = d.parent / "videos" / "registros"
                reg.mkdir(parents=True, exist_ok=True)
                g = {"juego": juego, "version": cond, "semilla": s, "tipo_semilla": "medición" if s < 100 else "calibración",
                     "pasos": pasos, "codigo": res["codigo"], "cfg": dict(JUEGOS[juego]["cfg"]().__dict__),
                     "grabacion": res.pop("grabacion")}
                (reg / f"{d.name}_{nombre}_s{s}.json").write_text(json.dumps(g))
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(res, default=float))
            os.replace(tmp, f)
            m = metricas_vida(juego, res, _criterios())
            print(f"{juego} {cond} s{s} {res['segundos']:.0f}s episodios {m['episodios']} final {m['final']:.2f} "
                  f"llega {m['llega']} pasos_hasta {m['pasos_hasta']:.0f}", flush=True)


# ------------------------------------------------------------------ elección del RL (semillas piloto)
CANDIDATOS_RL = {
    "breakout": {
        # el mejor de la primera grilla quedó en el borde (lr 1e-3; alfa 2^-10): se agregó un punto
        # más allá del borde, en las mismas semillas piloto, antes de elegir
        "dqn": [dict(lr=1e-3, eps_pasos=20000, inicio=1000), dict(lr=3e-4, eps_pasos=20000, inicio=1000),
                dict(lr=3e-4, eps_pasos=50000, inicio=5000), dict(lr=3e-3, eps_pasos=20000, inicio=1000)],
        "acl": [dict(alfa=2 ** -12), dict(alfa=2 ** -11), dict(alfa=2 ** -10), dict(alfa=2 ** -9)],
    },
    "carro": {
        # los dos elegidos de la primera grilla quedaron en el borde: un punto más allá, antes de elegir
        "dqn": [dict(lr=1e-3, eps_pasos=10000, inicio=1000), dict(lr=3e-4, eps_pasos=10000, inicio=1000),
                dict(lr=3e-3, eps_pasos=10000, inicio=1000)],
        "acl": [dict(alfa=2 ** -10), dict(alfa=2 ** -8), dict(alfa=2 ** -12)],
    },
    "montana": {
        "dqn": [dict(lr=1e-3, eps_pasos=20000, inicio=1000), dict(lr=3e-4, eps_pasos=20000, inicio=1000),
                dict(lr=3e-4, eps_pasos=50000, inicio=5000)],
        "acl": [dict(alfa=2 ** -12), dict(alfa=2 ** -10), dict(alfa=2 ** -8)],
    },
}


def piloto_rl(juego: str, d: pathlib.Path, semillas: list[int], pasos: int, solo: str | None = None) -> dict:
    """Cada candidato en las semillas piloto; se elige el de mayor media de la curva de retorno (media
    móvil de 100 episodios) a lo largo de la vida: el área bajo la curva junta rapidez y nivel final."""
    elegidos = {}
    f_el = d / "eleccion_rl.json"
    if f_el.exists():
        elegidos = json.loads(f_el.read_text())
    for base, cands in CANDIDATOS_RL[juego].items():
        if solo and base != solo:
            continue
        filas = []
        for kw in cands:
            cond = f"{base}:{json.dumps(kw, sort_keys=True)}"
            nombre = base + "_" + "_".join(f"{k}{v}" for k, v in sorted(kw.items()))
            sub = d / nombre
            sub.mkdir(parents=True, exist_ok=True)
            R = []
            for s in semillas:
                f = sub / f"s{s}.json"
                if not f.exists():
                    res = una_vida(juego, cond, s, pasos)
                    f.write_text(json.dumps(res, default=float))
                    print(juego, nombre, s, f"{res['segundos']:.0f}s", flush=True)
                R.append(json.loads(f.read_text()))
            auc = float(np.mean([_auc(r, pasos) for r in R]))
            fin = float(np.mean([metricas_vida(juego, r, _criterios())["final"] for r in R]))
            filas.append({"hiper": kw, "auc": auc, "final": fin})
            print(juego, base, kw, f"auc {auc:.3f} final {fin:.3f}", flush=True)
        mejor = max(filas, key=lambda x: x["auc"])
        elegidos[base] = {"elegido": mejor["hiper"], "candidatos": filas}
    f_el.write_text(json.dumps(elegidos, indent=1))
    return elegidos


def _auc(r: dict, pasos: int, cada: int = 1000) -> float:
    """Media sobre la vida (cada `cada` pasos) de la media móvil de 100 episodios vigente."""
    E = episodios_de(r)
    if not E:
        return 0.0
    mm = media_movil_episodios(E, 100, 2)
    fins = np.array([e[1] for e in E])
    ts = np.arange(cada, pasos + 1, cada)
    k = np.searchsorted(fins, ts, side="right") - 1
    v = np.where(k >= 0, mm[np.maximum(k, 0)], np.nan)
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else 0.0


# ------------------------------------------------------------------ análisis
def _curva(R: list[dict], cada: int, f) -> list:
    """Media entre vidas de la media por episodio de f(episodio) en cada ventana de `cada` pasos (por el
    paso en que termina el episodio): la curva en la vida."""
    T = max(r["pasos"] for r in R)
    out = []
    for t0 in range(0, T, cada):
        vals = []
        for r in R:
            xs = [f(e) for e in episodios_de(r) if t0 < e[1] <= t0 + cada]
            if xs:
                vals.append(float(np.mean(xs)))
        out.append([t0 + cada, float(np.mean(vals)) if vals else float("nan")])
    return out


def _t975(n: int) -> float:
    from scipy import stats
    return float(stats.t.ppf(0.975, n - 1))


def ic_media(x) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    m = float(x.mean()) if n else float("nan")
    h = _t975(n) * float(x.std(ddof=1)) / np.sqrt(n) if n > 1 else float("nan")
    return {"n": n, "media": m, "ic95": [m - h, m + h]}


def comparar(a, b, ba, bb) -> dict:
    """A y B pareadas por semilla: diferencia media A - B con IC 95 % (t pareada); McNemar exacto
    unilateral sobre el resultado binario en las dos direcciones (README 5.2; el mismo de Pong)."""
    from scipy import stats
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    c = ic_media((a - b)[ok])
    if c["n"] > 1 and not np.isfinite(c["ic95"][0]):
        c["ic95"] = [c["media"], c["media"]]
    ba, bb = np.asarray(ba, bool), np.asarray(bb, bool)
    x = int((ba & ~bb).sum())
    y = int((~ba & bb).sum())
    pa = float(stats.binomtest(x, x + y, 0.5, alternative="greater").pvalue) if x + y else 1.0
    pb = float(stats.binomtest(y, x + y, 0.5, alternative="greater").pvalue) if x + y else 1.0
    return {"n": c["n"], "media": c["media"], "ic95": c["ic95"], "mcnemar_solo_a": x, "mcnemar_solo_b": y,
            "p_a_mejor": pa, "p_b_mejor": pb}


def veredicto(c: dict) -> str:
    """gana: IC > 0 y McNemar no a favor de B; pierde: IC < 0 y McNemar no a favor de A; si no, empata.
    Una diferencia idéntica en todas las semillas (IC de ancho 0) decide por su signo."""
    lo, hi = c["ic95"]
    if lo > 0 and c["p_b_mejor"] >= 0.05:
        return "gana"
    if hi < 0 and c["p_a_mejor"] >= 0.05:
        return "pierde"
    return "empata"


def _cargar(d: pathlib.Path, cond: str, semillas: list[int]) -> list[dict]:
    R = []
    for s in semillas:
        f = d / cond / f"s{s}.json"
        if f.exists():
            R.append(json.loads(f.read_text()))
    return R


def analizar(juego: str, d: pathlib.Path) -> dict:
    crit = _criterios()
    cj = crit[juego]
    sem = list(range(*cj["semillas_medicion"]))
    conds = [c for c in cj["condiciones"] if (d / c).exists()]
    datos = {c: _cargar(d, c, sem) for c in conds}
    M = {c: {r["semilla"]: metricas_vida(juego, r, crit) for r in R} for c, R in datos.items()}
    sp = {c: {r["semilla"]: r["spikes_por_paso"] for r in R} for c, R in datos.items()}
    out = {"juego": juego, "semillas": sem, "condiciones": {}}
    for c, mm in M.items():
        if not mm:
            continue
        v = list(mm.values())
        res = {"n": len(v), "final": ic_media([x["final"] for x in v]),
               "fraccion_llega": float(np.mean([x["llega"] for x in v])),
               "pasos_hasta": ic_media([x["pasos_hasta"] for x in v]),
               "spikes_por_paso": ic_media(list(sp[c].values())),
               "E_final": ic_media([r["E_final"] for r in datos[c]]),
               "episodios": ic_media([x["episodios"] for x in v])}
        if juego == "breakout":
            res["curva_retorno"] = _curva(datos[c], 10000, lambda e: e[2])
            res["en_cortes"] = {k: ic_media([x["en_cortes"][k] for x in v]) for k in v[0]["en_cortes"]}
        elif juego.startswith("montana"):
            res["fraccion_alguna_cima"] = float(np.mean([x["alguna_cima"] for x in v]))
            res["primer_exito"] = ic_media([x["primer_exito"] for x in v])
            res["primer_exito_episodio"] = ic_media([x["primer_exito_episodio"] for x in v])
            res["curva_llegadas"] = _curva(datos[c], 10000, lambda e: float(e[4]))
            res["fraccion_exitos"] = ic_media([x["fraccion_exitos"] for x in v])
        else:
            res["fraccion_en_pie"] = ic_media([x["fraccion_en_pie"] for x in v])
        out["condiciones"][c] = res

    def par(A: str, B: str, metrica: str) -> dict | None:
        if A not in M or B not in M:
            return None
        ss = sorted(set(M[A]) & set(M[B]))
        if not ss:
            return None
        f = {"final": lambda c, s: M[c][s]["final"],
             "pasos_hasta": lambda c, s: -M[c][s]["pasos_hasta"],       # más alto es mejor
             "spikes": lambda c, s: -sp[c][s]}[metrica]
        binario = lambda c, s: M[c][s]["llega"]  # noqa: E731
        r = comparar([f(A, s) for s in ss], [f(B, s) for s in ss], [binario(A, s) for s in ss],
                     [binario(B, s) for s in ss])
        r["veredicto"] = veredicto(r)
        return r

    def prioridad(A: str, B: str) -> dict:
        """Regla de prioridad (README 2.5): 1 mejor aprendizaje, 2 más rápido, 3 menos energía (spikes por
        paso, solo entre versiones de la red); cada nivel decide solo si el anterior empata."""
        niveles = []
        mets = ("final", "pasos_hasta", "spikes") if B in VERSIONES else ("final", "pasos_hasta")
        for m in mets:
            c = par(A, B, m)
            if c is None:
                return {"niveles": niveles, "decide": None, "veredicto": None}
            niveles.append({"metrica": m, **c})
            if c["veredicto"] != "empata":
                return {"niveles": niveles, "decide": m, "veredicto": c["veredicto"]}
        return {"niveles": niveles, "decide": None, "veredicto": "empata"}

    out["comparaciones"] = {f"{A}_vs_{B}": prioridad(A, B) for A, B in cj["comparaciones"]}
    pub = cj.get("publicado")
    if juego == "breakout" and isinstance(pub, dict) and "default" in out["condiciones"]:
        fr = {}
        for serie in ("DQN", "AC(0.8)"):
            for corte, ref in pub[serie].items():
                c = out["condiciones"]["default"]["en_cortes"].get(corte)
                if c is None:
                    continue
                lo, hi = c["ic95"]
                fr[f"{serie}_{corte}"] = {"publicado": ref, "default": c,
                                          "veredicto": "supera" if lo > ref else "debajo" if hi < ref else "a la par"}
        out["frente_a_publicado"] = fr
    f = d / "resumen.json"
    f.write_text(json.dumps(out, indent=1, default=float))
    return out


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
    a.add_argument("juego", choices=list(JUEGOS))
    a.add_argument("conds", nargs="+")
    a.add_argument("--semillas", default="0-29")
    a.add_argument("--dir", default=None)
    a.add_argument("--pasos", type=int, default=None)
    a.add_argument("--grabar", default="", help="semillas con grabación para videos")
    a.add_argument("--largo_video", type=int, default=None)
    b = sub.add_parser("analizar")
    b.add_argument("juego", choices=list(JUEGOS))
    b.add_argument("--dir", default=None)
    c = sub.add_parser("piloto_rl")
    c.add_argument("juego", choices=list(JUEGOS))
    c.add_argument("--semillas", default="100-102")
    c.add_argument("--pasos", type=int, default=None)
    c.add_argument("--solo", default=None)
    args = ap.parse_args()
    crit = _criterios()
    cj = crit.get(args.juego, {})
    if args.cmd == "correr":
        d = pathlib.Path(args.dir) if args.dir else RESULTADOS / args.juego / "medicion"
        pasos = args.pasos or cj["pasos_vida"]
        largo = args.largo_video or cj.get("pasos_video", 300)
        correr(args.juego, args.conds, _rango(args.semillas), d, pasos,
               set(_rango(args.grabar)) if args.grabar else set(), largo)
    elif args.cmd == "analizar":
        d = pathlib.Path(args.dir) if args.dir else RESULTADOS / args.juego / "medicion"
        out = analizar(args.juego, d)
        print(json.dumps({k: v.get("veredicto") for k, v in out["comparaciones"].items()}, indent=1))
    else:
        d = RESULTADOS / args.juego / "piloto_rl"
        piloto_rl(args.juego, d, _rango(args.semillas), args.pasos or cj["pasos_vida"], args.solo)


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior()         # medición cerrada: su «default» es el de entonces, sin sueño (README 6.26)
    main()
