"""Velocidad de aprendizaje (README 6.25): repaso despierto (H1, «rd») y tercer factor en las ocultas
(H2, «tf») contra el default vigente, en Pong y en el Breakout de MinAtar. W4 corre con
`NECESIDAD=vel python experiments/exp_necesidad.py ...` y los bancos externos con exp_externo.py.
Criterios preinscritos en experiments/velocidad_criterios.json.

    python experiments/exp_velocidad.py calibrar_pong rd|tf          # semillas piloto 100 a 109
    python experiments/exp_velocidad.py correr pong|breakout COND[,COND] --semillas A-B [--grabar S]
    python experiments/exp_velocidad.py analizar

Condiciones: default, rd, tf y rdtf (parámetros fijados en la calibración, en los criterios), dqn
(Pong, descriptivo) y las de calibración rd_k<kappa>_L<largo> y tf_<eta>. Caché por semilla en
results/velocidad/<juego>/<dir>/<cond>/s<semilla>.json: una corrida cortada se retoma sin repetir.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "experiments"))

import exp_pong as XP  # noqa: E402
from bioelastic.mundo import breakout as BK  # noqa: E402
from bioelastic.mundo.juegos import AgenteCerebro, media_movil_episodios, paso_hasta, vivir  # noqa: E402
from bioelastic.mundo.pong import VERSIONES  # noqa: E402

CRITERIOS = RAIZ / "experiments" / "velocidad_criterios.json"
SALIDA = RAIZ / "results" / "velocidad"
VIDEOS = SALIDA / "videos"


def criterios() -> dict:
    return json.loads(CRITERIOS.read_text())


def version(cond: str) -> dict:
    """Los argumentos de CerebroTasas de una condición."""
    if cond == "default":
        return {}
    if cond.startswith("rd_k"):
        k, L = cond[4:].split("_L")
        return {"repaso": {"kappa": float(k), "largo": int(L)}}
    if cond.startswith("tf_"):
        return {"tercer_factor": float(cond[3:])}
    if cond.startswith("grande_"):            # el default con ocultas (n, n): control de gasto (enmienda 3)
        n = int(cond[7:])
        return {"ocultas": (n, n)}
    if cond == "grande":
        n = int(criterios()["fijados"]["grande"])
        return {"ocultas": (n, n)}
    f = criterios().get("fijados") or {}
    kw = {}
    if cond in ("rd", "rdtf"):
        kw["repaso"] = dict(f["repaso"])
    if cond in ("tf", "rdtf"):
        kw["tercer_factor"] = float(f["tercer_factor"])
    if not kw:
        raise KeyError(cond)
    return kw


def registrar(cond: str) -> None:
    if cond not in VERSIONES and cond not in ("dqn", "a2c", "ppo", "azar"):
        VERSIONES[cond] = version(cond)


def _guardar(f: pathlib.Path, d: dict) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, default=float))
    os.replace(tmp, f)


# ------------------------------------------------------------------ sonda de las ocultas (descriptiva)
class Sonda:
    """Envuelve el paso de un agente con cerebro y guarda, en los últimos `ultimos` pasos de la vida, la
    actividad de las ocultas, la entrada sensorial y lo que haría falta representar para actuar (Pong:
    la altura de llegada de la pelota relativa a la paleta; Breakout: la columna de llegada relativa a la
    paleta). No cambia la vida: solo lee. Pedido de la coordinación: verificar si la red empezó a
    representar lo que necesita, sin decirle qué mirar."""

    def __init__(self, ag, pasos: int, ultimos: int, objetivo):
        self.ag, self.t, self.desde, self.obj = ag, 0, pasos - ultimos, objetivo
        self.H, self.X, self.Y = [], [], []
        self._paso = ag.paso
        ag.paso = self.paso

    def paso(self, o):
        a = self._paso(o)
        if self.t >= self.desde:
            y = self.obj(o)
            if y is not None and getattr(self.ag.red, "_x_prev", None) is not None:
                self.H.append(np.array(self.ag.red.h, np.float64))
                self.X.append(np.array(self.ag.red._x_prev, np.float64))
                self.Y.append(float(y))
        self.t += 1
        return a

    def resumen(self) -> dict | None:
        """R² de una regresión lineal con cresta ajustada en la primera mitad y evaluada en la segunda,
        desde las ocultas, desde la entrada y desde las dos."""
        n = len(self.Y)
        if n < 200:
            return None
        Y = np.array(self.Y)
        m = n // 2

        def r2(Z):
            Z = np.concatenate([Z, np.ones((n, 1))], 1)
            A, b = Z[:m], Y[:m]
            w = np.linalg.solve(A.T @ A + 1e-3 * m * np.eye(Z.shape[1]), A.T @ b)
            e = Y[m:] - Z[m:] @ w
            return float(1.0 - (e @ e) / max(((Y[m:] - Y[m:].mean()) ** 2).sum(), 1e-12))

        H, X = np.array(self.H), np.array(self.X)
        return {"n": n, "r2_ocultas": r2(H), "r2_entrada": r2(X), "r2_ambas": r2(np.concatenate([H, X], 1))}


def _objetivo_pong(cfg):
    from bioelastic.mundo.pong import llegada
    return lambda o: (llegada(o, cfg) - o.py) / cfg.alto if o.bola else None


def _objetivo_breakout(o):
    return None if o.nuevo else float(BK.llegada(o) - o.pos)


# ------------------------------------------------------------------ vidas
def vida_pong(cond: str, s: int, pasos: int, grabar: bool = False, sonda: int = 0) -> dict:
    registrar(cond)
    fab = XP.fabrica
    sondas = []

    def fabrica(c, cfg, semilla, rl=None):
        ag = fab(c, cfg, semilla, rl)
        if sonda and hasattr(ag, "red"):
            sondas.append(Sonda(ag, pasos, sonda, _objetivo_pong(cfg)))
        return ag

    XP.fabrica = fabrica
    try:
        r = XP.una_vida(cond, s, pasos, 10000, grabar, desde=0, fija=pasos)
    finally:
        XP.fabrica = fab
    if sondas:
        r["sonda"] = sondas[0].resumen()
        r["cuenta"] = {k: float(v) for k, v in sondas[0].ag.red.cuenta.items()}
    return r


def vida_breakout(cond: str, s: int, pasos: int, grabar: int = 0) -> dict:
    registrar(cond)
    t0 = time.time()
    m = BK.MundoBreakout(BK.ConfigBreakout(), s)
    ag = AgenteCerebro(BK.Interfaz, s, cond)
    sonda = Sonda(ag, pasos, criterios()["breakout"].get("sonda_pasos", 0) or 1, _objetivo_breakout)
    W = grabar
    ven = [(0, W), (pasos // 4, pasos // 4 + W), (pasos // 2, pasos // 2 + W), (pasos - W, pasos)] if W else None
    r = vivir(ag, m, pasos, serie=5000, grabar=ven)
    E = r["episodios"]
    out = {"juego": "breakout", "cond": cond, "semilla": s, "pasos": r["pasos"], "segundos": time.time() - t0,
           "codigo": XP.codigo(), "ep": {"fin": [int(e[1]) for e in E], "ret": [round(float(e[2]), 3) for e in E],
                                         "term": [int(bool(e[4])) for e in E]},
           "spikes_por_paso": r["spikes_por_paso"], "sinapsis_por_paso": r["sinapsis_por_paso"],
           "E_final": r["E_final"], "t_sin_energia": r["t_sin_energia"], "serie": r["serie"],
           "cuenta": {k: float(v) for k, v in ag.red.cuenta.items()}, "sonda": sonda.resumen()}
    if W:
        out["grabacion"] = r["grabacion"]
    return out


def episodios_de(r: dict) -> list:
    out, t0 = [], 0
    for f, x, k in zip(r["ep"]["fin"], r["ep"]["ret"], r["ep"]["term"]):
        out.append([t0, f, x, f - t0, bool(k)])
        t0 = f
    return out


def metricas_breakout(r: dict, crit: dict) -> dict:
    E = episodios_de(r)
    c = crit["breakout"]
    mm = media_movil_episodios(E, 100, 2)
    final = float(mm[-1]) if len(mm) else 0.0
    t_u = paso_hasta(E, c["umbral_retorno"], 100, 2, True)
    cortes = {}
    for f in c["cortes"]:
        k = [i for i, e in enumerate(E) if e[1] <= f]
        cortes[str(f)] = float(mm[k[-1]]) if k else 0.0
    return {"final": final, "llega": t_u is not None, "pasos_hasta": float(t_u if t_u is not None else r["pasos"]),
            "despega": final >= c["despega_final"], "episodios": len(E), "en_cortes": cortes,
            "spikes_por_paso": r["spikes_por_paso"]}


def correr(juego: str, conds: list[str], semillas: list[int], d: pathlib.Path, pasos: int, grabar: set[int]):
    crit = criterios()
    for s in semillas:
        for cond in conds:
            f = d / cond / f"s{s}.json"
            if f.exists():
                continue
            if juego == "pong":
                res = vida_pong(cond, s, pasos, s in grabar, crit["pong"].get("sonda_pasos", 0))
                msg = (f"sesion {res['sesion']['primera']['largo_medio']:.2f}->{res['sesion']['resto']['largo_medio']:.2f}"
                       f" final {res['vida']['resto']['tasa_golpe']:.3f}")
            else:
                res = vida_breakout(cond, s, pasos, crit["breakout"]["pasos_video"] if s in grabar else 0)
                m = metricas_breakout(res, crit)
                msg = f"final {m['final']:.2f} llega {m['llega']} pasos_hasta {m['pasos_hasta']:.0f}"
            if "grabacion" in res:
                reg = {"juego": juego, "version": cond, "semilla": s, "tipo_semilla": "medición" if s < 100 or s >= 1000
                       else "calibración", "pasos": pasos, "codigo": res["codigo"],
                       "cfg": res.pop("cfg", None) or dict(BK.ConfigBreakout().__dict__),
                       "grabacion": res.pop("grabacion"), "escalones": res.pop("escalones", [])}
                _guardar(VIDEOS / "registros" / f"{juego}_{cond}_s{s}.json", reg)
            _guardar(f, res)
            print(juego, cond, s, f"{res['segundos']:.0f}s", msg, flush=True)


# ------------------------------------------------------------------ calibración en Pong (semillas piloto)
def auc_pong(r: dict) -> float:
    return float(np.nanmean(r["tasas"]))


def calibrar_pong(h: str) -> dict:
    """Regla preinscrita: mayor tasa de golpe media en la vida piloto (el área bajo la curva, la regla de
    la elección del RL de 6.19); empate dentro de 0.005: menos spikes por paso. Regla del borde: si el
    elegido queda en un borde de la grilla, un paso más hacia afuera, hasta dos por lado."""
    crit = criterios()
    cal = crit["calibracion_pong"]
    sem = list(range(*cal["semillas"]))
    pasos = cal["pasos"]
    d = SALIDA / "pong" / "calibracion"
    correr("pong", ["default"], sem, d, pasos, set())
    if h == "rd":
        kap = list(cal["rd"]["kappa"])
        lar = list(cal["rd"]["largo"])
        base_k, base_L = list(kap), list(lar)
    else:
        eta = list(cal["tf"]["eta"])
        base_e = list(eta)
    while True:
        conds = ([f"rd_k{k:g}_L{L}" for k in kap for L in lar] if h == "rd" else [f"tf_{e:g}" for e in eta])
        correr("pong", conds, sem, d, pasos, set())
        filas = []
        for c in conds:
            R = [json.loads((d / c / f"s{s}.json").read_text()) for s in sem]
            filas.append({"cond": c, "auc": float(np.mean([auc_pong(r) for r in R])),
                          "spikes": float(np.mean([r["spikes_por_paso"] for r in R])),
                          "sesion_6_20": float(np.mean([r["sesion"]["resto"]["largo_medio"] for r in R]))})
        mejor = max(f["auc"] for f in filas)
        el = min([f for f in filas if f["auc"] >= mejor - 0.005], key=lambda f: f["spikes"])
        nuevo = False
        if h == "rd":
            k, L = el["cond"][4:].split("_L")
            k, L = float(k), int(L)
            if k == min(kap) and sum(x < base_k[0] for x in kap) < 2 and k / 1.5 >= 1.0:
                kap.insert(0, round(k / 1.5, 3)); nuevo = True
            elif k == max(kap) and sum(x > base_k[-1] for x in kap) < 2:
                kap.append(round(k * 1.5, 3)); nuevo = True
            if L == min(lar) and sum(x < base_L[0] for x in lar) < 2 and L // 2 >= 4:
                lar.insert(0, L // 2); nuevo = True
            elif L == max(lar) and sum(x > base_L[-1] for x in lar) < 2:
                lar.append(L * 2); nuevo = True
        else:
            e = float(el["cond"][3:])
            if e == min(eta) and sum(x < base_e[0] for x in eta) < 2:
                eta.insert(0, float(f"{e / 3:.1g}")); nuevo = True
            elif e == max(eta) and sum(x > base_e[-1] for x in eta) < 2:
                eta.append(float(f"{e * 3:.1g}")); nuevo = True
        if not nuevo:
            R0 = [json.loads((d / "default" / f"s{s}.json").read_text()) for s in sem]
            out = {"hipotesis": h, "semillas": sem, "pasos": pasos, "filas": sorted(filas, key=lambda f: -f["auc"]),
                   "elegido": el["cond"], "default": {"auc": float(np.mean([auc_pong(r) for r in R0])),
                                                      "spikes": float(np.mean([r["spikes_por_paso"] for r in R0]))}}
            _guardar(SALIDA / f"calibracion_pong_{h}.json", out)
            print(json.dumps({k: out[k] for k in ("elegido", "default")}, indent=1))
            return out


# ------------------------------------------------------------------ análisis preinscrito
def _cargar(d: pathlib.Path, cond: str, sem: list[int]) -> dict:
    out = {}
    for s in sem:
        f = d / cond / f"s{s}.json"
        if f.exists():
            out[s] = json.loads(f.read_text())
    return out


def _par(A: dict, B: dict, f, b) -> dict | None:
    ss = sorted(set(A) & set(B))
    if not ss:
        return None
    c = XP.comparar([f(A[s]) for s in ss], [f(B[s]) for s in ss], [b(A[s]) for s in ss], [b(B[s]) for s in ss])
    c["veredicto"] = XP.veredicto(c)
    return c


def _prioridad(A, B, niveles) -> dict:
    out = []
    for nombre, f, b in niveles:
        c = _par(A, B, f, b)
        if c is None:
            return {"niveles": out, "veredicto": None, "decide": None}
        out.append({"metrica": nombre, **c})
        if c["veredicto"] != "empata":
            return {"niveles": out, "veredicto": c["veredicto"], "decide": nombre}
    return {"niveles": out, "veredicto": "empata", "decide": None}


def _welch(A: dict, B: dict) -> dict:
    """Distancia con el DQN de 6.19 (otras semillas, sin parear): diferencia de medias con el IC de Welch."""
    from scipy import stats
    out = {}
    for k, f in (("largo_6_20", lambda r: r["sesion"]["resto"]["largo_medio"]),
                 ("tasa_final", lambda r: r["vida"]["resto"]["tasa_golpe"]),
                 ("pasos_criterio", lambda r: XP.pasos_hasta_criterio(r, 0.9))):
        a = np.array([f(r) for r in A.values()], float)
        b = np.array([f(r) for r in B.values()], float)
        va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
        gl = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
        h = float(stats.t.ppf(0.975, gl)) * np.sqrt(va + vb)
        d = float(a.mean() - b.mean())
        out[k] = {"media": d, "ic95": [d - h, d + h], "candidato": float(a.mean()), "dqn": float(b.mean())}
    return out


def _sonda(V) -> dict | None:
    S = [r["sonda"] for r in V if r.get("sonda")]
    if not S:
        return None
    return {k: XP.ic_media([x[k] for x in S]) for k in ("r2_ocultas", "r2_entrada", "r2_ambas")}


def analizar() -> dict:
    crit = criterios()
    P, Bk = crit["pong"], crit["breakout"]
    sp = list(range(*P["semillas_medicion"]))
    sb = list(range(*Bk["semillas_medicion"]))
    dp, db = SALIDA / "pong" / "medicion", SALIDA / "breakout" / "medicion"
    azar = crit["pong"]["azar_tasa_resto_p95"]
    u = crit["pong"]["criterio_tasa"]
    pong = {c: _cargar(dp, c, sp) for c in ("default", "rd", "tf", "rdtf", "grande")}
    pong["dqn"] = _cargar(RAIZ / "results" / "pong" / "medicion", "dqn", list(range(100)))
    brk = {c: _cargar(db, c, sb) for c in ("default", "rd", "tf", "rdtf")}
    mb = {c: {s: metricas_breakout(r, crit) for s, r in R.items()} for c, R in brk.items()}
    ses = [("largo_6_20", lambda r: r["sesion"]["resto"]["largo_medio"], lambda r: r["sesion"]["resto"]["tasa_golpe"] > azar)]
    vida = [("tasa_final", lambda r: r["vida"]["resto"]["tasa_golpe"], lambda r: XP.llega(r, u)),
            ("pasos_criterio", lambda r: -XP.pasos_hasta_criterio(r, u), lambda r: XP.llega(r, u)),
            ("spikes", lambda r: -r["spikes_fija"], lambda r: XP.llega(r, u))]
    bkn = [("final", lambda m: m["final"], lambda m: m["llega"]),
           ("pasos_hasta", lambda m: -m["pasos_hasta"], lambda m: m["llega"]),
           ("spikes", lambda m: -m["spikes_por_paso"], lambda m: m["llega"])]

    def desc_pong(R):
        if not R:
            return None
        V = list(R.values())
        return {"n": len(V), "largo_0_5": XP.ic_media([r["sesion"]["primera"]["largo_medio"] for r in V]),
                "largo_6_20": XP.ic_media([r["sesion"]["resto"]["largo_medio"] for r in V]),
                "tasa_final": XP.ic_media([r["vida"]["resto"]["tasa_golpe"] for r in V]),
                "llega_al_criterio": float(np.mean([XP.llega(r, u) for r in V])),
                "pasos_hasta_criterio": XP.ic_media([XP.pasos_hasta_criterio(r, u) for r in V]),
                "spikes_por_paso": XP.ic_media([r["spikes_fija"] for r in V]),
                "sonda": _sonda(V),
                "repasadas_por_paso": float(np.mean([r.get("cuenta", {}).get("repasadas", 0) / r["pasos"] for r in V]))}

    def desc_bk(M, R):
        if not M:
            return None
        V = list(M.values())
        d = {"n": len(V), "final": XP.ic_media([m["final"] for m in V]),
             "llega": float(np.mean([m["llega"] for m in V])),
             "pasos_hasta": XP.ic_media([m["pasos_hasta"] for m in V]),
             "despegan": int(sum(m["despega"] for m in V)),
             "en_cortes": {k: XP.ic_media([m["en_cortes"][k] for m in V]) for k in V[0]["en_cortes"]},
             "spikes_por_paso": XP.ic_media([m["spikes_por_paso"] for m in V])}
        d["sonda"] = _sonda(list(R.values()))
        cu = [r.get("cuenta", {}) for r in R.values()]
        d["repasadas_por_paso"] = float(np.mean([c.get("repasadas", 0) / 2e5 for c in cu]))
        return d

    out = {"pong": {c: desc_pong(R) for c, R in pong.items()},
           "breakout": {c: desc_bk(mb[c], brk[c]) for c in mb}, "comparaciones": {}}
    for c in ("rd", "tf", "rdtf"):
        cm = {}
        if pong[c]:
            cm["pong_sesion"] = _prioridad(pong[c], pong["default"], ses)
            cm["pong_vida"] = _prioridad(pong[c], pong["default"], vida)
            if pong["grande"]:
                cm["pong_sesion_contra_grande"] = _prioridad(pong[c], pong["grande"], ses)
                cm["pong_vida_contra_grande"] = _prioridad(pong[c], pong["grande"], vida)
                vg = [cm["pong_sesion_contra_grande"]["veredicto"], cm["pong_vida_contra_grande"]["veredicto"]]
                cm["aporta_mas_que_agrandar"] = bool("gana" in vg and "pierde" not in vg)
            if pong["dqn"]:
                cm["pong_contra_dqn_sin_parear"] = _welch(pong[c], pong["dqn"])
        if mb[c]:
            cm["breakout_vida"] = _prioridad(mb[c], mb["default"], bkn)
            cm["breakout_despega"] = _par(mb[c], mb["default"], lambda m: float(m["despega"]), lambda m: m["despega"])
        juegos = [cm[k]["veredicto"] for k in ("pong_sesion", "pong_vida", "breakout_vida") if k in cm]
        cm["gana_en_juegos"] = bool("gana" in juegos and "pierde" not in juegos)
        cm["pierde_en_algun_juego"] = "pierde" in juegos
        out["comparaciones"][c] = cm
    if pong["rdtf"] and pong["rd"] and pong["tf"]:
        out["comparaciones"]["rdtf_vs_rd"] = {"pong_vida": _prioridad(pong["rdtf"], pong["rd"], vida),
                                              "breakout_vida": _prioridad(mb["rdtf"], mb["rd"], bkn) if mb["rdtf"] else None}
        out["comparaciones"]["rdtf_vs_tf"] = {"pong_vida": _prioridad(pong["rdtf"], pong["tf"], vida),
                                              "breakout_vida": _prioridad(mb["rdtf"], mb["tf"], bkn) if mb["rdtf"] else None}
    if pong["rd"] and pong["tf"]:
        out["comparaciones"]["rd_vs_tf"] = {"pong_vida": _prioridad(pong["rd"], pong["tf"], vida),
                                            "breakout_vida": _prioridad(mb["rd"], mb["tf"], bkn) if mb["rd"] and mb["tf"] else None}
    _guardar(SALIDA / "resumen.json", out)
    return out


# ------------------------------------------------------------------ bancos externos (H1)
def bancos(semillas=range(10)) -> dict:
    """El default de los bancos (h3c_lo_vm con su tasa en cada banco) con el repaso despierto, con kappa y
    largo fijados en Pong; el control es el default medido (medsc_h3c_lo_vm)."""
    import exp_externo as X
    f = criterios()["fijados"]["repaso"]
    hip = json.loads(X.HIPER_VM.read_text())
    out = {}
    for b in criterios()["bancos"]["bancos"]:
        hp0 = hip[b]["h3c_lo_vm"]["hp"]
        hp = dict(hp0, kappa=float(f["kappa"]), largo=int(f["largo"]))
        # regla del disparo (enmienda 2): si no repasa en los pilotos, el banco es el default por construcción
        n_p = 0
        for s in X.SEMILLAS_PILOTO:
            nom = f"calsc_h3c_lo_vm_rd_{X._hpstr(hp)}_s{s}"
            r = X._hecho(b, nom)
            if r is None:
                r = X.correr(b, "h3c_lo_vm_rd", hp, s, "med")
                X._guardar(b, nom, r)
                print(b, nom, "en línea %.4f" % r["en_linea"], r["repaso"], flush=True)
            n_p += r["repaso"]["repasadas"]
        if n_p == 0:
            out[b] = {"hp": hp, "idéntico_al_default": True, "gana_en_linea": False, "final_no_inferior": True,
                      "repasadas_por_muestra": 0.0}
            continue
        A, B = [], []
        for s in semillas:
            nom = f"medsc_h3c_lo_vm_rd_{X._hpstr(hp)}_s{s}"
            r = X._hecho(b, nom)
            if r is None:
                r = X.correr(b, "h3c_lo_vm_rd", hp, s, "med")
                X._guardar(b, nom, r)
                print(b, nom, "A %.4f en línea %.4f" % (r["A"], r["en_linea"]), r["repaso"], flush=True)
            A.append(r)
            B.append(X._hecho(b, f"medsc_h3c_lo_vm_{X._hpstr(hp0)}_s{s}"))
        d = lambda k: XP.ic_media([a[k] - c[k] for a, c in zip(A, B)])  # noqa: E731
        out[b] = {"hp": hp, "en_linea": {"rd": XP.ic_media([a["en_linea"] for a in A]),
                                         "default": XP.ic_media([c["en_linea"] for c in B]), "diferencia": d("en_linea")},
                  "A": {"rd": XP.ic_media([a["A"] for a in A]), "default": XP.ic_media([c["A"] for c in B]),
                        "diferencia": d("A")},
                  "F_diferencia": d("F"),
                  "repasadas_por_muestra": float(np.mean([a["repaso"]["repasadas_por_muestra"] for a in A]))}
        out[b]["gana_en_linea"] = bool(out[b]["en_linea"]["diferencia"]["ic95"][0] > 0)
        out[b]["final_no_inferior"] = bool(out[b]["A"]["diferencia"]["ic95"][0] > -0.02)
    _guardar(SALIDA / "bancos.json", out)
    print(json.dumps({b: {k: v[k] for k in ("gana_en_linea", "final_no_inferior", "repasadas_por_muestra")}
                      for b, v in out.items()}, indent=1))
    return out


def _rango(s: str) -> list[int]:
    out = []
    for p in s.split(","):
        a, _, b = p.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("args", nargs="*")
    ap.add_argument("--semillas", default="")
    ap.add_argument("--grabar", default="")
    ap.add_argument("--dir", default="medicion")
    ap.add_argument("--pasos", type=int, default=0)
    a = ap.parse_args()
    crit = criterios()
    if a.cmd == "calibrar_pong":
        calibrar_pong(a.args[0])
    elif a.cmd == "correr":
        juego, conds = a.args[0], a.args[1].split(",")
        sem = _rango(a.semillas) if a.semillas else list(range(*crit[juego]["semillas_medicion"]))
        pasos = a.pasos or crit[juego]["pasos_vida"]
        correr(juego, conds, sem, SALIDA / juego / a.dir, pasos, set(_rango(a.grabar)) if a.grabar else set())
    elif a.cmd == "bancos":
        bancos(_rango(a.semillas) if a.semillas else range(10))
    elif a.cmd == "analizar":
        out = analizar()
        print(json.dumps({c: {k: (v.get("veredicto") if isinstance(v, dict) else v) for k, v in d.items()}
                          for c, d in out["comparaciones"].items()}, indent=1, default=float))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior()         # medición cerrada: su «default» es el de entonces, sin sueño (README 6.26)
    main()
