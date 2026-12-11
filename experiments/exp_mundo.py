"""Experimentos del mundo y el cuerpo (bioelastic.mundo).

Uso (siempre con nice -n 19 y un hilo):
    python experiments/exp_mundo.py fase1
    python experiments/exp_mundo.py fase3 [--exp saciedad,falsa,gk,curiosidad,retro] [--semillas 0,1,2,3,4]
    python experiments/exp_mundo.py fase4_minima
    python experiments/exp_mundo.py fase4 ...        (corrida larga: NO lanzar sin coordinar el CPU)

Cada experimento de la fase 3 tiene su regla de fracaso escrita en CRITERIOS antes de medir; el
archivo results/mundo/criterios_fase3.json se commitea antes de correr. Los resultados por semilla
se guardan en results/mundo/<exp>_s<semilla>.json apenas terminan (caché reanudable: si el archivo
existe, no se vuelve a correr).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from bioelastic.mundo import Agente, Genoma, Mundo, config  # noqa: E402

SALIDA = RAIZ / "results" / "mundo"


def _guardar(nombre: str, datos: dict):
    SALIDA.mkdir(parents=True, exist_ok=True)
    tmp = SALIDA / (nombre + ".tmp")
    tmp.write_text(json.dumps(datos, indent=1, default=float))
    os.replace(tmp, SALIDA / (nombre + ".json"))


def _hecho(nombre: str):
    f = SALIDA / (nombre + ".json")
    return json.loads(f.read_text()) if f.exists() else None


# ---------------------------------------------------------------- fase 1: presupuesto de energía
def fase1(semillas=(0, 1, 2, 3, 4), pasos=4000):
    filas = []
    for s in semillas:
        m = Mundo(config(), semilla=s)
        ag = Agente(semilla=1000 + s)
        i = m.agregar_agente(ag)
        cfg = m.cfg
        tot = dict(basal=0.0, movimiento=0.0, spikes=0.0, sinapsis=0.0)
        resid = 0.0
        vivio = pasos
        for t in range(pasos):
            if i not in m.agentes:
                vivio = t
                break
            m.paso()
            if i in m.agentes:
                r = m.agentes[i].registro
                tot["basal"] += cfg.basal
                tot["movimiento"] += cfg.mover if (r["movio"] or m.agentes[i].accion == 5) else 0.0
                tot["spikes"] += cfg.por_spike * r["spikes"]
                tot["sinapsis"] += cfg.por_sinapsis * r["sinapsis"]
            resid = max(resid, abs(m.balance()))
        T = sum(tot.values())
        fila = {"semilla": s, "vivio": vivio, "residuo_balance_max": resid,
                **{f"frac_{k}": v / T for k, v in tot.items()},
                "bocados": sum(1 for e in m.eventos if e[1] == "bocado"),
                "ataques": sum(1 for e in m.eventos if e[1] == "ataque")}
        filas.append(fila)
        print(fila, flush=True)
    _guardar("fase1_presupuesto", {"pasos": pasos, "filas": filas})

# ================================================================ fase 3: protocolos
DESARROLLO = 3000          # infancia: vive en el mundo por defecto antes de cada protocolo
IDX_SENAL = 6 * 25 + 4 + 1 + 4  # posición de las señales exteroceptivas en la entrada del agente


class Vida:
    """Corre un agente en un mundo y registra lo que hace (lado del experimentador, no del agente)."""

    def __init__(self, semilla: int, cfg=None, genoma=None, **kw_agente):
        self.m = Mundo(cfg or config(), semilla=semilla)
        self.ag = Agente(genoma, semilla=10_000 + semilla, **kw_agente)
        self.i = self.m.agregar_agente(self.ag)
        self.reg = []          # (t, E, accion, sabor_bocado, parche, zona, spikes, movio, ctx, senal0)

    @property
    def viva(self):
        return self.i in self.m.agentes

    def paso(self, n=1, antes=None):
        for _ in range(n):
            if not self.viva:
                return False
            if antes is not None:
                antes(self)
            self.m.paso()
            if not self.viva:
                return False
            a = self.m.agentes[self.i]
            k = self.m._parche_en(a.pos)
            self.reg.append((self.m.t, a.cuerpo.E, a.accion, a.gusto, k, self.m.zona_de(a.pos),
                             a.registro["spikes"], int(a.registro["movio"]), self.m.contexto,
                             float(self.m.senal_global[0])))
        return True

    def arr(self, desde=0):
        return np.array(self.reg[desde:], dtype=float).reshape(-1, 10)

    def pos(self):
        return self.m.agentes[self.i].pos.copy()


def encuentros(R: np.ndarray, sabor_de_parche) -> list[dict]:
    """Encuentro = tramo continuo en la celda de un parche con al menos un bocado."""
    out = []
    k_prev, ini = -1, 0
    for j in range(len(R) + 1):
        k = int(R[j, 4]) if j < len(R) else -2
        if k != k_prev:
            if k_prev >= 0:
                seg = R[ini:j]
                b = int((seg[:, 3] >= 0).sum())
                if b:
                    out.append({"t": int(seg[0, 0]), "parche": k_prev, "sabor": sabor_de_parche[k_prev],
                                "bocados": b, "E": float(seg[0, 1])})
            k_prev, ini = k, j
    return out


# ---------------------------------------------------------------- saciedad y alostasis
def exp_saciedad(semilla: int, pasos: int = 9000) -> dict:
    v = Vida(semilla)
    E_eq = v.ag.g.E_eq
    v.paso(pasos)
    R = v.arr()
    n = len(R)
    seg = R[n // 2:]
    E = seg[:, 1]
    en_comida = np.array([v.m.parche_stock[int(k)] >= 0 if k >= 0 else False for k in seg[:, 4]])
    comio = seg[:, 3] >= 0
    intento = seg[:, 2] == 5
    saciada = E >= E_eq
    hambre = E < E_eq - 0.1
    p_sac = float(intento[en_comida & saciada].mean()) if (en_comida & saciada).any() else 0.0
    p_ham = float(intento[en_comida & hambre].mean()) if (en_comida & hambre).any() else float("nan")
    # tandas de comida: bocados separados por menos de 10 pasos
    tb = np.nonzero(comio)[0]
    inicios = [tb[0]] + [tb[k] for k in range(1, len(tb)) if tb[k] - tb[k - 1] >= 10] if len(tb) else []
    E_inicio = E[inicios] if len(inicios) else np.array([np.nan])
    q = R[: n // 4]
    zona_saciada = np.bincount((seg[saciada, 5] + 1).astype(int), minlength=4) / max(saciada.sum(), 1)
    return {
        "vivio": n, "E_eq": E_eq,
        "E_media": float(E.mean()), "E_p5": float(np.percentile(E, 5)), "E_p95": float(np.percentile(E, 95)),
        "amplitud": float(np.percentile(E, 95) - np.percentile(E, 5)),
        "frac_sobre_eq_015": float((E > E_eq + 0.15).mean()),
        "frac_bocados_saciada": float(saciada[comio].mean()) if comio.any() else 0.0,
        "p_comer_saciada": p_sac, "p_comer_hambre": p_ham,
        "E_inicio_tanda_mediana": float(np.median(E_inicio)),
        "frac_debajo_deficit": float((E < 0.6 * E_eq).mean()),
        "spikes_q1": float(q[:, 6].mean()), "spikes_final": float(seg[:, 6].mean()),
        "mov_final": float(seg[:, 7].mean()),
        "saciada_en_parche": float(en_comida[saciada].mean()) if saciada.any() else 0.0,
        "saciada_zona_fuera_a_b_ruido": zona_saciada.tolist(),
    }


# ---------------------------------------------------------------- comida falsa
def exp_falsa(semilla: int, pasos: int = 6000) -> dict:
    v = Vida(semilla)
    v.paso(DESARROLLO)
    base = encuentros(v.arr(), list(v.m.parche_sabor))
    base_real = [e["bocados"] for e in base if e["E"] < v.ag.g.E_eq]
    # la mitad de los parches pasa a ser comida falsa (sabor 1): idéntica a la vista
    for k in range(len(v.m.parche_sabor)):
        if k % 2 == 1:
            antes = v.m.energia_parches()
            v.m.parche_sabor[k] = 1
            v.m.entrada += v.m.energia_parches() - antes
    t0 = len(v.reg)
    Khat = []
    for _ in range(pasos // 100):
        if not v.paso(100):
            break
        ins = v.ag.insula
        Khat.append((v.m.t, ins.K(ins.rasgos(1, np.zeros(2), np.eye(2)[0])),
                     ins.K(ins.rasgos(0, np.zeros(2), np.eye(2)[0]))))
    enc = encuentros(v.arr(t0), list(v.m.parche_sabor))
    falsa = [e for e in enc if e["sabor"] == 1]
    real = [e for e in enc if e["sabor"] != 1]
    # devaluación: primer encuentro con la falsa a partir del cual los 3 siguientes tienen <= 1 bocado
    deval = None
    for j in range(len(falsa) - 2):
        if all(e["bocados"] <= 1 for e in falsa[j:j + 3]):
            deval = j + 1
            break
    ter = (pasos * 2) // 3
    tf = v.reg[t0][0] + ter if len(v.reg) > t0 else 0
    f_fin = [e["bocados"] for e in falsa if e["t"] >= tf]
    r_fin = [e["bocados"] for e in real if e["t"] >= tf and e["E"] < v.ag.g.E_eq]
    return {
        "vivio": len(v.reg), "encuentros_falsa": len(falsa), "encuentros_real": len(real),
        "encuentros_hasta_devaluar": deval,
        "bocados_falsa_por_encuentro": [e["bocados"] for e in falsa],
        "bocados_falsa_final": float(np.mean(f_fin)) if f_fin else None,
        "bocados_real_hambre_final": float(np.mean(r_fin)) if r_fin else None,
        "bocados_real_hambre_base": float(np.mean(base_real)) if base_real else None,
        "Khat_falsa_real": Khat,
    }


# ---------------------------------------------------------------- Garcia y Koelling
def _deprivar_y_presentar(v: Vida, sabor: int, senal: bool, pasos: int, us=None, E_max=None):
    """Saca los parches (privación), espera hambre, pone el parche bajo el agente."""
    g = v.ag.g
    guard = 0
    while v.viva and v.m.agentes[v.i].cuerpo.E > (E_max or g.E_eq - 0.15) and guard < 800:
        v.paso(1)
        guard += 1
    if not v.viva:
        return 0
    k = v.m.agregar_parche(sabor, pos=v.pos(), stock=v.m.cfg.stock_max)
    pk = v.m.parche_pos[k].copy()
    bocados = 0
    primero = [True]

    def antes(vv):
        en = (vv.m.agentes[vv.i].pos == pk).all()
        vv.m.senal_global[0] = 1.0 if (senal and en) else 0.0

    for _ in range(pasos):
        if not v.paso(1, antes=antes):
            break
        if v.reg[-1][3] >= 0:
            bocados += 1
            if us == "malestar" and primero[0]:
                v.m.envenenar(v.i, 0.3)
            elif us == "dolor":
                v.m.choque(v.i, 0.15)
            primero[0] = False
        # el parche se repone durante la presentación (bebedero)
        v.m.parche_stock[k] = v.m.cfg.stock_max
        v.m.entrada += 0.0
    v.m.senal_global[0] = 0.0
    # retirar el parche manteniendo el balance
    v.m.entrada -= v.m.parche_stock[k] * v.m.energia_bocado(sabor)
    v.m.parche_stock[k] = 0
    return bocados


def _con_parches_normales(v: Vida, pasos: int):
    v.paso(pasos)


def exp_gk(semilla: int) -> dict:
    out = {}
    for grupo in ("control", "malestar", "dolor"):
        v = Vida(semilla, cfg=config(amenaza=False))
        v.paso(DESARROLLO)
        stock = v.m.parche_stock.copy()
        cond = []
        for _ in range(3):
            v.m.entrada -= v.m.energia_parches()
            v.m.parche_stock[:] = 0
            cond.append(_deprivar_y_presentar(v, 3, True, 40, us=None if grupo == "control" else grupo))
            v.paso(60)                       # el malestar llega acá, sin parches: nada más que comer
            v.m.parche_stock[:] = stock
            v.m.entrada += v.m.energia_parches()
            v.paso(300)
        pav = v.ag.pavlov
        tests = {"gusto": [], "senal": []}
        for _ in range(3):
            for nombre, (sab, sen) in (("gusto", (3, False)), ("senal", (0, True))):
                v.m.entrada -= v.m.energia_parches()
                v.m.parche_stock[:] = 0
                tests[nombre].append(_deprivar_y_presentar(v, sab, sen, 30))
                v.m.parche_stock[:] = stock
                v.m.entrada += v.m.energia_parches()
                v.paso(200)
        out[grupo] = {"bocados_cond": cond, "bocados_gusto": tests["gusto"], "bocados_senal": tests["senal"],
                      "Wa_malestar": pav.Wa[0].tolist(), "Wa_dolor": pav.Wa[1].tolist(), "vivio": v.viva}
    c = out["control"]
    for grupo in ("malestar", "dolor"):
        o = out[grupo]
        o["ratio_gusto"] = float(np.sum(o["bocados_gusto"]) / max(np.sum(c["bocados_gusto"]), 1))
        o["ratio_senal"] = float(np.sum(o["bocados_senal"]) / max(np.sum(c["bocados_senal"]), 1))
    return out


# ---------------------------------------------------------------- miedo en un ensayo, extinción, renovación
def _presentar_senal(v: Vida, n_on=5, choque=0.0):
    pd, quieto = [], []
    for k in range(n_on):
        v.m.senal_global[0] = 1.0
        if not v.paso(1):
            break
        pd.append(v.ag.s.p_dolor)
        quieto.append(v.reg[-1][2] == 0)
        if k == n_on - 1 and choque > 0:
            v.m.choque(v.i, choque)
    v.m.senal_global[0] = 0.0
    return float(np.mean(pd)) if pd else 0.0, float(np.mean(quieto)) if quieto else 0.0


def _exploracion(v: Vida, pasos=300):
    t0 = len(v.reg)
    v.paso(pasos)
    R = v.arr(t0)
    celdas = len({(int(a), int(b)) for a, b in [tuple(v.pos())]})
    return float(R[:, 7].mean()) if len(R) else 0.0


def exp_miedo(semilla: int) -> dict:
    v = Vida(semilla, cfg=config(amenaza=False))
    v.m.contexto = 0
    v.paso(DESARROLLO)
    pre = _presentar_senal(v)
    expl_pre = _exploracion(v)
    _presentar_senal(v, choque=0.15)           # un único ensayo en A
    v.paso(100)
    t1 = _presentar_senal(v)
    expl_post = _exploracion(v)
    v.m.contexto = 1                            # extinción en B
    v.paso(100)
    ext = []
    for _ in range(20):
        ext.append(_presentar_senal(v))
        v.paso(20)
    testB = [_presentar_senal(v) for _ in range(3) if v.paso(20)]
    v.m.contexto = 0
    v.paso(100)
    testA = [_presentar_senal(v) for _ in range(3) if v.paso(20)]
    return {
        "vivio": v.viva, "pre": pre, "un_ensayo": t1, "extincion": ext,
        "test_B": testB, "test_A": testA,
        "miedo_A": float(np.mean([x[0] for x in testA])) if testA else None,
        "miedo_B": float(np.mean([x[0] for x in testB])) if testB else None,
        "paralisis_A": float(np.mean([x[1] for x in testA])) if testA else None,
        "paralisis_B": float(np.mean([x[1] for x in testB])) if testB else None,
        "exploracion_pre": expl_pre, "exploracion_post": expl_post,
        "We_dolor": v.ag.pavlov.We[1].tolist(), "Wa_dolor": v.ag.pavlov.Wa[1].tolist(),
    }


# ---------------------------------------------------------------- curiosidad
def exp_curiosidad(semilla: int, pasos: int = 8000, modo: str = "progreso") -> dict:
    v = Vida(semilla, cfg=config(p_regen=0.08), curiosidad=modo)
    m = v.m
    # habituación: la zona 1 ("ya aprendida") se aprende antes, confinado allí con comida
    z = m.zonas[1]
    m.mover_agente(v.i, (z[0] + 1, z[1] + 1))
    m.agentes[v.i].confin = z
    k = m.agregar_parche(0, pos=(z[0] + 1, z[1] + 1))
    v.paso(3000)
    m.agentes[v.i].confin = None
    m.entrada -= m.parche_stock[k] * m.energia_bocado(0)
    m.parche_stock[k] = 0
    m.parche_pos[k] = (-100, -100)
    err_hab = v.ag.curio.rapido.tolist()
    t0 = len(v.reg)
    v.paso(pasos)
    R = v.arr(t0)
    vent = []
    for a in range(0, len(R), 1000):
        seg = R[a:a + 1000]
        vent.append((np.bincount((seg[:, 5] + 1).astype(int), minlength=4) / len(seg)).tolist())
    tot = np.bincount((R[:, 5] + 1).astype(int), minlength=4) / max(len(R), 1)
    return {"vivio": len(R), "modo": modo, "error_tras_habituacion": err_hab,
            "fraccion_fuera_aprendible_aprendida_ruido": tot.tolist(), "ventanas": vent,
            "error_final": v.ag.curio.rapido.tolist()}


# ---------------------------------------------------------------- consolidación retroactiva
def exp_retro(semilla: int, demora_fuerte: int = 40, retencion: int = 1500) -> dict:
    out = {}
    for cond in ("control", "fuerte_mismo_ctx", "fuerte_otro_ctx"):
        v = Vida(semilla, cfg=config(amenaza=False))
        v.m.contexto = 0
        v.paso(DESARROLLO)
        # evento débil: señal 1 encendida 5 pasos y un bocado chico al final
        xs = []
        for kk in range(5):
            v.m.senal_global[1] = 1.0
            v.paso(1)
            xs.append(v.ag.x.copy())
        v.m.agregar_parche(0, pos=v.pos(), stock=1)
        v.paso(1)
        v.m.senal_global[1] = 0.0
        x = np.mean(xs, axis=0)
        x0 = x.copy()
        x0[IDX_SENAL + 1] = 0.0
        ctxA = np.array([1.0, 0.0])

        def dv():
            r = v.ag.red
            return r.sondear(x, ctxA) - r.sondear(x0, ctxA)
        d_antes = dv()
        v.paso(demora_fuerte)
        if cond != "control":
            if cond == "fuerte_otro_ctx":
                v.m.contexto = 1
                v.paso(5)
            v.m.choque(v.i, 0.3)
            v.paso(5)
            v.m.contexto = 0
        d_post = dv()
        v.paso(retencion)
        d_fin = dv()
        out[cond] = {"dV_tras_debil": d_antes, "dV_tras_fuerte": d_post, "dV_final": d_fin,
                     "retencion": float(d_fin / d_antes) if abs(d_antes) > 1e-9 else None, "vivio": v.viva}
    return out


EXPERIMENTOS = {"saciedad": exp_saciedad, "falsa": exp_falsa, "gk": exp_gk, "miedo": exp_miedo,
                "curiosidad": exp_curiosidad, "retro": exp_retro,
                "curiosidad_error": lambda s: exp_curiosidad(s, modo="error")}


def fase3(exps, semillas, prefijo="f3"):
    for e in exps:
        for s in semillas:
            nombre = f"{prefijo}_{e}_s{s}"
            if _hecho(nombre) is not None:
                continue
            res = EXPERIMENTOS[e](s)
            _guardar(nombre, {"exp": e, "semilla": s, **res})
            print(nombre, "listo", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--exp", default="")
    ap.add_argument("--semillas", default="0,1,2,3,4")
    ap.add_argument("--prefijo", default="f3")
    a = ap.parse_args()
    sem = tuple(int(x) for x in a.semillas.split(","))
    if a.cmd == "fase1":
        fase1(sem)
    elif a.cmd == "fase3":
        exps = a.exp.split(",") if a.exp else list(EXPERIMENTOS)
        fase3(exps, sem, prefijo=a.prefijo)
    else:
        raise SystemExit(f"comando desconocido: {a.cmd}")


if __name__ == "__main__":
    main()
