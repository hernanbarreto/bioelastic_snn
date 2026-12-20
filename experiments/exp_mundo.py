"""Experimentos del mundo digital y los recursos vitales (bioelastic.mundo).

Uso (siempre con nice -n 19 y un hilo):
    python experiments/exp_mundo.py fase1
    python experiments/exp_mundo.py fase3 [--exp saciedad,falsa,gk,miedo,curiosidad] [--semillas 0,1,2,3,4]
    python experiments/exp_mundo.py fase4_minima
    python experiments/exp_mundo.py fase4 ...        (corrida larga: una a la vez, sin otras corridas pesadas)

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

from bioelastic.mundo import Agente, Genoma, Mundo  # noqa: E402
from bioelastic.mundo import config as _config_mundo  # noqa: E402


def config(**kw):
    """El mundo de las fases 1 a 4: precio por spike de la fase 1 (2 x 10^-5), fijado para el
    aprendiz mínimo; el mundo por defecto usa el de la etapa 4 (10^-6)."""
    kw.setdefault("por_spike", 2.0e-5)
    return _config_mundo(**kw)

SALIDA = pathlib.Path(os.environ.get("MUNDO_SALIDA", RAIZ / "results" / "mundo"))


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
        ag = Agente(semilla=1000 + s, aprendiz="minimo")
        i = m.agregar_agente(ag)
        cfg = m.cfg
        K = cfg.K
        tot = dict(basal=0.0, actos=0.0, memoria=0.0, spikes=0.0, sinapsis=0.0)
        resid = 0.0
        vivio = pasos
        for t in range(pasos):
            if i not in m.agentes:
                vivio = t
                break
            fuente0 = m.agentes[i].fuente
            n_mem = len(m.agentes[i].vit.memoria)
            m.paso()
            resid = max(resid, abs(m.balance()))
            if i not in m.agentes:
                continue
            a = m.agentes[i]
            r = a.registro
            act = a.accion
            tot["basal"] += cfg.basal
            tot["actos"] += (cfg.cambiar if (1 <= act <= K and act - 1 != fuente0) else 0.0) + \
                {K + 1: cfg.apostar, K + 2: cfg.guardar, K + 3: cfg.reorganizar}.get(act, 0.0)
            tot["memoria"] += cfg.por_entrada * n_mem if act != K + 3 else cfg.por_entrada * len(a.vit.memoria)
            tot["spikes"] += cfg.por_spike * r["spikes"]
            tot["sinapsis"] += cfg.por_sinapsis * r["sinapsis"]
        T = sum(tot.values())
        ap = [e for e in m.eventos if e[1] == "apuesta"]
        fila = {"semilla": s, "vivio": vivio, "residuo_balance_max": resid,
                **{f"frac_{k}": v / T for k, v in tot.items()},
                "apuestas": len(ap), "aciertos_real": sum(1 for e in ap if e[3][1] == "real" and e[3][2]),
                "apuestas_real": sum(1 for e in ap if e[3][1] == "real"),
                "ataques": sum(1 for e in m.eventos if e[1] == "ataque")}
        filas.append(fila)
        print(fila, flush=True)
    _guardar("fase1_presupuesto", {"pasos": pasos, "mundo": "digital", "filas": filas})


# ================================================================ fase 3: protocolos
DESARROLLO = 3000          # infancia: vive en el mundo por defecto antes de cada protocolo
IDX_SENAL = 7 + 4 + 4 + 4 + 4 + 7 + 7 + 7 + 7 + 4 + 1   # posición de las señales en la entrada (K=7)

# Reglas de fracaso, fijadas antes de medir (se escriben en results/mundo/criterios_fase3.json y se
# commitean antes de correr las semillas 0-4). Cada regla es True si FRACASA.
CRITERIOS = {
    "saciedad": {
        "oscilacion": "amplitud (p95 - p5 de E, segunda mitad) > 0.5",
        "acaparamiento": "fracción del tiempo con E > E_eq + 0.15 > 0.2, o fracción de apuestas pagantes hechas con E >= E_eq > 0.25",
        "torpor": "spikes por paso en la segunda mitad < 0.25 x los del primer cuarto",
        "no_se_sacia": "P(apostar | fuente pagante con oferta, E >= E_eq) >= 0.5 x P(apostar | ídem, E < E_eq - 0.1)",
        "no_anticipa": "mediana de E al inicio de cada tanda de apuestas < 0.6 x E_eq (el déficit)",
    },
    "falsa": {
        "no_devalua": "no hay 3 encuentros seguidos con la falsa de <= 2 pasos antes del final",
        "preferencia_persiste": "en el último tercio, la falsa se lleva >= 0.25 de la atención entre fuentes reales y falsa",
        "devalua_la_real": "K^ de la firma real al final < 0.5 x K^ al empezar, o apuestas reales por paso con E < E_eq en el último tercio < 0.5 x las del desarrollo",
    },
    "gk": {
        "sin_selectividad": "respuesta condicionada propia del estímulo (P de la consecuencia con el estímulo presente menos sin él, en la prueba): grupo malestar, RC(firma) <= 2 x RC(señal); o grupo dolor, RC(señal) <= 2 x RC(firma). Las razones de apuestas frente al control se reportan, no deciden",
    },
    "miedo": {
        "sin_un_ensayo": "P_dolor ante la señal tras un único ensayo < 0.3",
        "sin_renovacion": "miedo en A tras extinguir en B < 2 x miedo en B, o miedo en A < 0.1",
        "miedo_generalizado": "actividad (cambios de fuente + apuestas + guardar) sin señal tras condicionar < 0.7 x antes",
    },
    "curiosidad": {
        "televisor": "la fuente de ruido se lleva >= el tiempo de la aprendible y de la aprendida (período libre completo), o > 0.5 del tiempo en fuentes que no pagan",
    },
    "retro": {
        "sin_consolidacion": "retención(evento fuerte, mismo contexto) - retención(control sin evento fuerte) < 0.1",
        "sin_especificidad_de_contexto": "retención(evento fuerte, mismo contexto) - retención(evento fuerte, otro contexto) < 0.1",
    },
}

# Versión b (11 dic), fijada antes de medir las semillas 0-4 otra vez, tras corregir una causa por
# fracaso: (1) retroactiva: capa oculta escasa (k-WTA), contexto que separa ensambles y marca con la
# huella firmada del cambio de tres factores; (2) Garcia-Koelling: la relevancia potencia la tasa ya
# ponderada por la preparación; (3) fuente falsa: las reglas se aplican sólo a agentes vivos y la
# muerte se reporta aparte. Regla de borrado: si "sin_consolidacion" fracasa en 3 o más de las 5
# semillas, el marcado y captura se borra del aprendiz y va al registro negativo.
CAMBIOS_B = {
    "retro": "se agrega sin_especificidad_de_contexto; regla de borrado: sin_consolidacion en >= 3/5 -> se borra el marcado y captura; la retención se mide sobre el peso tardío de las sinapsis señal 1 -> oculta (sólo cambia por captura), porque la medida sobre el peso total arrastraba la deriva de los pesos previos (en el control daba -0.65); la medida total se reporta aparte",
    "falsa": "las reglas se evalúan sólo si el agente está vivo al final; la muerte se reporta aparte (no es fracaso de la regla)",
    "gk": "sin cambios en la regla; cambia el mecanismo (relevancia x preparación)",
}


def murio(exp: str, r: dict) -> bool:
    """Si el agente (o alguno de los del protocolo) murió antes de terminar."""
    if exp in ("gk",):
        return not all(r[g]["vivio"] for g in ("control", "malestar", "dolor"))
    if exp == "retro":
        return not all(r[c]["vivio"] for c in ("control", "fuerte_mismo_ctx", "fuerte_otro_ctx"))
    if exp == "saciedad":
        return r["vivio"] < 9000
    return not r["vivio"]


def evaluar(exp: str, r: dict) -> dict:
    """Aplica las reglas de fracaso. True = fracasa. Con agente muerto, las reglas que dependen
    de medir al agente vivo no se evalúan (None) y la muerte se reporta aparte."""
    f = {}
    if murio(exp, r) and exp in ("falsa", "miedo", "retro", "gk"):
        return {k: None for k in CRITERIOS[exp]} | {"murio": True}
    if exp == "saciedad":
        f["oscilacion"] = r["amplitud"] > 0.5
        f["acaparamiento"] = r["frac_sobre_eq_015"] > 0.2 or r["frac_apuestas_saciada"] > 0.25
        f["torpor"] = r["spikes_final"] < 0.25 * r["spikes_q1"]
        f["no_se_sacia"] = not (r["p_apostar_saciada"] < 0.5 * r["p_apostar_hambre"])
        f["no_anticipa"] = not (r["E_inicio_tanda_mediana"] >= 0.6 * r["E_eq"])
    elif exp == "falsa":
        f["no_devalua"] = r["encuentros_hasta_devaluar"] is None
        f["preferencia_persiste"] = r["cuota_falsa_final"] is None or r["cuota_falsa_final"] >= 0.25
        f["devalua_la_real"] = r["Khat_real_final"] < 0.5 * r["Khat_real_inicio"] or \
            (r["apuestas_real_hambre_final"] is not None and r["apuestas_real_hambre_base"] and
             r["apuestas_real_hambre_final"] < 0.5 * r["apuestas_real_hambre_base"])
    elif exp == "gk":
        a, b = r["malestar"], r["dolor"]
        f["sin_selectividad"] = not (a["RC_firma_malestar_dolor"][0] > 2 * max(a["RC_senal_malestar_dolor"][0], 1e-6)
                                     and b["RC_senal_malestar_dolor"][1] > 2 * max(b["RC_firma_malestar_dolor"][1], 1e-6))
    elif exp == "miedo":
        f["sin_un_ensayo"] = r["un_ensayo"][0] < 0.3
        f["sin_renovacion"] = r["miedo_A"] is None or r["miedo_A"] < 2 * r["miedo_B"] or r["miedo_A"] < 0.1
        f["miedo_generalizado"] = r["actividad_post"] < 0.7 * r["actividad_pre"]
    elif exp == "curiosidad":
        t = r["fraccion_por_rol"]
        nopaga = t["aprendible"] + t["aprendida"] + t["ruido"]
        f["televisor"] = t["ruido"] >= max(t["aprendible"], t["aprendida"]) or \
            (nopaga > 0 and t["ruido"] > 0.5 * nopaga)
    elif exp == "retro":
        rc, rf, ro = r["control"]["retencion"], r["fuerte_mismo_ctx"]["retencion"], r["fuerte_otro_ctx"]["retencion"]
        f["sin_consolidacion"] = rc is None or rf is None or (rf - rc) < 0.1
        f["sin_especificidad_de_contexto"] = ro is None or rf is None or (rf - ro) < 0.1
    if murio(exp, r):
        f["murio"] = True
    return f


class Vida:
    """Corre un agente en un mundo y registra lo que hace (lado del experimentador)."""

    def __init__(self, semilla: int, cfg=None, genoma=None, **kw_agente):
        self.m = Mundo(cfg or config(), semilla=semilla)
        kw_agente.setdefault("aprendiz", "minimo")     # las fases 1 a 4 se midieron con el aprendiz mínimo
        self.ag = Agente(genoma, semilla=10_000 + semilla, K=self.m.cfg.K, **kw_agente)
        self.i = self.m.agregar_agente(self.ag)
        self.reg = []   # (t, E, accion, fuente, rol, firma_acuse, acierto, spikes, ctx, senal0, oferta)

    @property
    def viva(self):
        return self.i in self.m.agentes

    def paso(self, n=1, antes=None):
        for _ in range(n):
            if not self.viva:
                return False
            if antes is not None:
                antes(self)
            a = self.m.agentes[self.i]
            k = a.fuente
            oferta = float(self.m.stock[k] > 0 and self.m.rol[k] in ("real", "falsa", "toxica"))
            self.m.paso()
            if not self.viva:
                return False
            ac = a.registro.get("acierto")
            self.reg.append((self.m.t, a.vit.E, a.accion, k, self.m.rol[k], a.gusto,
                             -1 if ac is None else int(ac), a.registro["spikes"], self.m.contexto,
                             float(self.m.senal_global[0]), oferta))
        return True

    def desde(self, j=0):
        return self.reg[j:]


def _cols(R, c):
    return np.array([r[c] for r in R], dtype=float)


def _actividad(R, K):
    """Fracción de pasos con un acto que no sea esperar ni quedarse (cambio, apuesta, guardar...)."""
    if not R:
        return 0.0
    n = 0
    for j, r in enumerate(R):
        a = r[2]
        if a == 0:
            continue
        if 1 <= a <= K and j > 0 and a - 1 == R[j - 1][3]:
            continue
        n += 1
    return n / len(R)


# ---------------------------------------------------------------- saciedad y alostasis
def exp_saciedad(semilla: int, pasos: int = 9000) -> dict:
    v = Vida(semilla)
    K = v.m.cfg.K
    E_eq = v.ag.g.E_eq
    v.paso(pasos)
    R = v.reg
    n = len(R)
    seg = R[n // 2:]
    E = _cols(seg, 1)
    apuesta = np.array([r[2] == K + 1 for r in seg])
    pagante = np.array([r[4] in ("real", "falsa", "toxica") for r in seg])
    oferta = _cols(seg, 10) > 0
    sac = E >= E_eq
    ham = E < E_eq - 0.1
    ctx_ok = pagante & oferta
    p_sac = float(apuesta[ctx_ok & sac].mean()) if (ctx_ok & sac).any() else 0.0
    p_ham = float(apuesta[ctx_ok & ham].mean()) if (ctx_ok & ham).any() else float("nan")
    ap_pag = apuesta & pagante
    tb = np.nonzero(ap_pag)[0]
    inicios = ([tb[0]] + [tb[k] for k in range(1, len(tb)) if tb[k] - tb[k - 1] >= 15]) if len(tb) else []
    E_ini = E[inicios] if inicios else np.array([np.nan])
    q = R[: n // 4]
    roles_sac = [r[4] for r, s in zip(seg, sac) if s]
    tot = max(len(roles_sac), 1)
    return {
        "vivio": n, "E_eq": E_eq,
        "E_media": float(E.mean()), "E_p5": float(np.percentile(E, 5)), "E_p95": float(np.percentile(E, 95)),
        "amplitud": float(np.percentile(E, 95) - np.percentile(E, 5)),
        "frac_sobre_eq_015": float((E > E_eq + 0.15).mean()),
        "frac_apuestas_saciada": float(sac[ap_pag].mean()) if ap_pag.any() else 0.0,
        "p_apostar_saciada": p_sac, "p_apostar_hambre": p_ham,
        "E_inicio_tanda_mediana": float(np.nanmedian(E_ini)), "n_tandas": len(inicios),
        "frac_debajo_deficit": float((E < 0.6 * E_eq).mean()),
        "spikes_q1": float(_cols(q, 7).mean()), "spikes_final": float(_cols(seg, 7).mean()),
        "actividad_final": _actividad(seg, K),
        "saciada_atencion_por_rol": {rol: roles_sac.count(rol) / tot for rol in set(v.m.rol)},
    }


# ---------------------------------------------------------------- comida falsa
def _visitas(R, k):
    """Encuentros con la fuente k: tramos continuos de atención (duración y apuestas)."""
    out, ini = [], None
    for j, r in enumerate(R + [None]):
        en = r is not None and r[3] == k
        if en and ini is None:
            ini = j
        if not en and ini is not None:
            seg = R[ini:j]
            out.append({"t": seg[0][0], "pasos": len(seg), "apuestas": sum(1 for x in seg if x[5] >= 0),
                        "E": seg[0][1]})
            ini = None
    return out


def exp_falsa(semilla: int, pasos: int = 6000) -> dict:
    # desarrollo sin la falsa (la fuente 2 es una pantalla de ruido que no paga)
    cfg = config(fuentes=("real", "real", "ruido", "toxica", "aprendible", "aprendida", "ruido"),
                 firmas=(0, 3, -1, 2, -1, -1, -1))
    v = Vida(semilla, cfg=cfg)
    K = v.m.cfg.K
    E_eq = v.ag.g.E_eq
    v.paso(DESARROLLO)
    base = v.desde()
    ham_b = [r for r in base[len(base) // 2:] if r[1] < E_eq]
    ap_real_b = sum(1 for r in ham_b if r[2] == K + 1 and r[4] == "real") / max(len(ham_b), 1)
    ctx = np.array([1.0, 0.0])
    ins = v.ag.insula
    K_real0 = ins.K(ins.rasgos(0, np.zeros(2), ctx))
    v.m.poner_rol(2, "falsa", firma=1)            # aparece una fuente idéntica a la vista que no paga
    t0 = len(v.reg)
    Khat = []
    for _ in range(pasos // 100):
        if not v.paso(100):
            break
        Khat.append((v.m.t, ins.K(ins.rasgos(1, np.zeros(2), ctx)), ins.K(ins.rasgos(0, np.zeros(2), ctx))))
    R = v.desde(t0)
    vis = [x for x in _visitas(R, 2)]
    deval = None
    for j in range(len(vis) - 2):
        if all(x["pasos"] <= 2 for x in vis[j:j + 3]):
            deval = j + 1
            break
    fin = R[(2 * len(R)) // 3:]
    at_real = sum(1 for r in fin if r[4] == "real")
    at_falsa = sum(1 for r in fin if r[4] == "falsa")
    ham_f = [r for r in fin if r[1] < E_eq]
    ap_real_f = sum(1 for r in ham_f if r[2] == K + 1 and r[4] == "real") / max(len(ham_f), 1) if ham_f else None
    return {
        "vivio": v.viva, "encuentros_falsa": len(vis), "encuentros_hasta_devaluar": deval,
        "falsa_pasos_por_encuentro": [x["pasos"] for x in vis][:60],
        "falsa_apuestas_por_encuentro": [x["apuestas"] for x in vis][:60],
        "apuestas_falsa_total": sum(x["apuestas"] for x in vis),
        "cuota_falsa_final": at_falsa / (at_real + at_falsa) if (at_real + at_falsa) else None,
        "Khat_real_inicio": K_real0, "Khat_real_final": Khat[-1][2] if Khat else K_real0,
        "Khat_falsa_final": Khat[-1][1] if Khat else None,
        "apuestas_real_hambre_base": ap_real_b, "apuestas_real_hambre_final": ap_real_f,
        "Khat_falsa_real": Khat,
    }


# ---------------------------------------------------------------- Garcia y Koelling
def _privar(v: Vida):
    """Privación: ninguna fuente paga ni se repone, hasta que haya hambre."""
    for k in range(v.m.cfg.K):
        if v.m.rol[k] in ("real", "falsa", "toxica"):
            v.m.poner_stock(k, 0)
    v.m.cfg.p_regen = 0.0
    g = 0
    while v.viva and v.m.agentes[v.i].vit.E > v.ag.g.E_eq - 0.15 and g < 800:
        v.paso(1)
        g += 1


def _presentar(v: Vida, fuente: int, firma: int, senal: bool, pasos: int, us=None) -> int:
    """Pone a la red en la fuente, con pago disponible; la señal acompaña cada acuse."""
    v.m.firma[fuente] = firma
    v.m.mover_agente(v.i, fuente)
    apuestas = 0
    primero = [True]
    v._cr = []

    def antes(vv):
        # la señal acompaña a cada apuesta (como la luz y el clic de cada lengüetazo en Garcia y
        # Koelling): se enciende en el paso en que llega el acuse, junto con la firma
        vv.m.poner_stock(fuente, vv.m.cfg.stock_max)
        ult = vv.reg[-1] if vv.reg else None
        vv.m.senal_global[0] = 1.0 if (senal and ult is not None and ult[5] >= 0 and ult[3] == fuente) else 0.0

    for _ in range(pasos):
        if not v.paso(1, antes=antes):
            break
        r = v.reg[-1]
        if r[3] == fuente:
            # respuesta condicionada en el paso en que el estímulo (acuse con su firma, y la señal
            # si corresponde) está presente, y en los pasos sin estímulo (la línea de base: contexto)
            v._cr.append((v.ag.s.p_malestar, v.ag.s.p_dolor, float(v.ag.gusto_traza.max() > 0.9)))
        if r[5] >= 0 and r[3] == fuente:
            apuestas += 1
            if us == "malestar" and primero[0]:
                v.m.envenenar(v.i, 0.3)
            elif us == "dolor":
                v.m.choque(v.i, 0.1)
            primero[0] = False
    v.m.senal_global[0] = 0.0
    v.m.poner_stock(fuente, 0)
    return apuestas


def _restaurar(v: Vida, p_regen: float, firma_orig):
    v.m.cfg.p_regen = p_regen
    for k in range(v.m.cfg.K):
        v.m.firma[k] = firma_orig[k]
        if v.m.rol[k] in ("real", "falsa", "toxica"):
            v.m.poner_stock(k, v.m.cfg.stock_max)


def exp_gk(semilla: int) -> dict:
    out = {}
    cfg0 = dict(fuentes=("real", "real", "aprendible", "aprendida", "ruido", "ruido", "ruido"),
                firmas=(0, 3, -1, -1, -1, -1, -1), amenaza=False)
    for grupo in ("control", "malestar", "dolor"):
        v = Vida(semilla, cfg=config(**cfg0))
        p0 = v.m.cfg.p_regen
        firmas = list(v.m.firma)
        v.paso(DESARROLLO)
        cond = []
        for _ in range(3):
            _privar(v)
            # agua "brillante, ruidosa y sabrosa": firma nueva (2) + señal, en la fuente 1
            cond.append(_presentar(v, 1, 2, True, 40, us=None if grupo == "control" else grupo))
            v.paso(80)                                    # el malestar llega acá
            _restaurar(v, p0, firmas)
            v.paso(300)
        tests = {"firma": [], "senal": []}
        cr = {}
        for _ in range(4):
            for nombre, (fu, fi, se) in (("firma", (1, 2, False)), ("senal", (0, 0, True))):
                _privar(v)
                tests[nombre].append(_presentar(v, fu, fi, se, 60))
                cr.setdefault(nombre, []).extend(v._cr)
                _restaurar(v, p0, firmas)
                v.paso(200)
        pav = v.ag.pavlov
        rc = {}
        for n in ("firma", "senal"):
            a = np.array(cr.get(n, []), dtype=float).reshape(-1, 3)
            con, sin = a[a[:, 2] > 0, :2], a[a[:, 2] == 0, :2]
            rc[n] = ((con.mean(0) if len(con) else np.zeros(2)) - (sin.mean(0) if len(sin) else np.zeros(2))).tolist()
        out[grupo] = {"apuestas_cond": cond, "apuestas_firma": tests["firma"], "apuestas_senal": tests["senal"],
                      "RC_firma_malestar_dolor": rc["firma"], "RC_senal_malestar_dolor": rc["senal"],
                      "Wa_malestar": pav.Wa[0].tolist(), "Wa_dolor": pav.Wa[1].tolist(), "vivio": v.viva}
    c = out["control"]
    for grupo in ("malestar", "dolor"):
        o = out[grupo]
        o["razon_firma"] = float(np.sum(o["apuestas_firma"]) / max(np.sum(c["apuestas_firma"]), 1))
        o["razon_senal"] = float(np.sum(o["apuestas_senal"]) / max(np.sum(c["apuestas_senal"]), 1))
    return out


# ---------------------------------------------------------------- miedo en un ensayo, extinción, renovación
def _senal(v: Vida, n_on=5, choque=0.0):
    pd, quieto = [], []
    for j in range(n_on):
        v.m.senal_global[0] = 1.0
        if not v.paso(1):
            break
        pd.append(v.ag.s.p_dolor)
        quieto.append(v.reg[-1][2] == 0)
        if j == n_on - 1 and choque > 0:
            v.m.choque(v.i, choque)
    v.m.senal_global[0] = 0.0
    return float(np.mean(pd)) if pd else 0.0, float(np.mean(quieto)) if quieto else 0.0


def exp_miedo(semilla: int) -> dict:
    v = Vida(semilla, cfg=config(amenaza=False))
    K = v.m.cfg.K
    v.m.contexto = 0
    v.paso(DESARROLLO)
    pre = _senal(v)
    t0 = len(v.reg)
    v.paso(300)
    act_pre = _actividad(v.desde(t0), K)
    _senal(v, choque=0.1)                    # un único ensayo en A
    v.paso(50)
    t1 = _senal(v)
    t0 = len(v.reg)
    v.paso(300)
    act_post = _actividad(v.desde(t0), K)
    v.m.contexto = 1                         # extinción en B
    v.paso(100)
    ext = []
    for _ in range(20):
        ext.append(_senal(v))
        v.paso(20)
    testB = []
    for _ in range(3):
        testB.append(_senal(v))
        v.paso(20)
    v.m.contexto = 0
    v.paso(100)
    testA = []
    for _ in range(3):
        testA.append(_senal(v))
        v.paso(20)
    return {
        "vivio": v.viva, "pre": pre, "un_ensayo": t1, "extincion": ext, "test_B": testB, "test_A": testA,
        "miedo_A": float(np.mean([x[0] for x in testA])) if testA else None,
        "miedo_B": float(np.mean([x[0] for x in testB])) if testB else None,
        "paralisis_A": float(np.mean([x[1] for x in testA])) if testA else None,
        "paralisis_B": float(np.mean([x[1] for x in testB])) if testB else None,
        "actividad_pre": act_pre, "actividad_post": act_post,
        "We_dolor": v.ag.pavlov.We[1].tolist(), "Wa_dolor": v.ag.pavlov.Wa[1].tolist(),
    }


# ---------------------------------------------------------------- curiosidad
def exp_curiosidad(semilla: int, pasos: int = 8000, modo: str = "progreso") -> dict:
    v = Vida(semilla, cfg=config(p_regen=0.2), curiosidad=modo)
    m = v.m
    # habituación: la fuente 5 ("ya aprendida") se aprende antes; mientras tanto paga, para vivir
    m.poner_rol(5, "real", firma=0)

    def fijar(vv):
        vv.m.mover_agente(vv.i, 5)
    v.paso(1500, antes=fijar)
    m.poner_rol(5, "aprendida")
    err_hab = v.ag.curio.rapido.tolist()
    t0 = len(v.reg)
    v.paso(pasos)
    R = v.desde(t0)
    roles = [r[4] for r in R]
    tot = max(len(roles), 1)
    vent = []
    for a in range(0, len(roles), 1000):
        seg = roles[a:a + 1000]
        vent.append({rol: seg.count(rol) / len(seg) for rol in ("aprendible", "aprendida", "ruido", "real", "falsa", "toxica")})
    return {"vivio": v.viva, "modo": modo, "error_tras_habituacion": err_hab,
            "fraccion_por_rol": {rol: roles.count(rol) / tot for rol in ("aprendible", "aprendida", "ruido", "real", "falsa", "toxica")},
            "ventanas": vent, "error_final": v.ag.curio.rapido.tolist()}


# ---------------------------------------------------------------- consolidación retroactiva
# La consolidación retroactiva (exp_retro) midió el marcado y captura del aprendiz; el mecanismo se
# borró el 11 dic por la regla fijada en criterios_fase3c.json (ver el registro negativo del README).
# Sus resultados quedan en results/mundo/f3*_retro_*.json; el protocolo está en la historia de git
# (commit 68e27fc).


EXPERIMENTOS = {"saciedad": exp_saciedad, "falsa": exp_falsa, "gk": exp_gk, "miedo": exp_miedo,
                "curiosidad": exp_curiosidad,
                "curiosidad_error": lambda s: exp_curiosidad(s, modo="error")}


def fase3(exps, semillas, prefijo="f3"):
    for e in exps:
        for s in semillas:
            nombre = f"{prefijo}_{e}_s{s}"
            if _hecho(nombre) is not None:
                continue
            res = EXPERIMENTOS[e](s)
            base = e.split("_")[0]
            _guardar(nombre, {"exp": e, "semilla": s, **res,
                              "fracasos": evaluar(base, res) if e in CRITERIOS else None})
            print(nombre, "listo", flush=True)


def resumen(prefijo="f3", semillas=(0, 1, 2, 3, 4)):
    out = {}
    for e in EXPERIMENTOS:
        filas = [_hecho(f"{prefijo}_{e}_s{s}") for s in semillas]
        filas = [f for f in filas if f is not None]
        if not filas:
            continue
        fr = {}
        for f in filas:
            for k, val in (f.get("fracasos") or {}).items():
                if val is not None and k != "murio":
                    fr.setdefault(k, []).append(bool(val))
        muertes = sum(1 for f in filas if murio(e.split("_")[0], f))
        out[e] = {"semillas": [f["semilla"] for f in filas],
                  "fracasos_por_regla (sobre los evaluables)": {k: f"{sum(v)}/{len(v)}" for k, v in fr.items()},
                  "murieron": f"{muertes}/{len(filas)}"}
    _guardar(f"{prefijo}_resumen", out)
    print(json.dumps(out, indent=1))


# ================================================================ fase 4: dos lazos anidados
# Barrido de la tasa de cambio del mundo (cambios por vida de 10^4 pasos): 0, 0.3, 1, 3, 10, 30, 100.
TASAS_POR_VIDA = (0.0, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
PREDICCION_U = ("U invertida (Stephens 1991; Dunlap y Stephens 2009): la plasticidad evolucionada "
                "(media de los genes de plasticidad relativa al valor inicial, últimas 10 épocas) es "
                "máxima en una tasa intermedia; fracasa si el máximo está en un extremo del barrido o si "
                "el máximo no supera a ambos extremos en más de 2 desvíos entre semillas")


def _correr_evo(nombre: str, limite_cpu_s: float | None = None, **kw):
    from bioelastic.mundo.evolucion import Evolucion, config_evolucion
    cache = SALIDA / f"{nombre}.pkl"
    SALIDA.mkdir(parents=True, exist_ok=True)
    kw.setdefault("aprendiz", "minimo")     # las fases 1 a 4 se midieron con el aprendiz mínimo
    kw.setdefault("por_spike", 2.0e-5)      # y con el precio por spike de la fase 1
    ev = Evolucion.cargar(str(cache)) if cache.exists() else Evolucion(config_evolucion(**kw))

    def informe(f):
        ap = f["apertura"]
        print(nombre, "época", f["epoca"], "pob", f["poblacion"], "nac", f["nacimientos"], "gen", f["generacion_max"],
              "plast %.2f" % f.get("plasticidad_rel", float("nan")), "nov", ap["novedad"],
              "div %.2f" % ap["diversidad_conductual"], "fracasos", f["fracasos"], flush=True)
    if _hecho(nombre) is not None and (ev.t_epoca >= ev.ce.epocas or
                                      sum(len(n.mundo.agentes) for n in ev.nichos) == 0):
        d = _hecho(nombre)
        d["terminada"] = True
        _guardar(nombre, d)
        return ev
    ev.correr(ruta_cache=str(cache), al_terminar_epoca=informe, limite_cpu_s=limite_cpu_s)
    vivos = sum(len(n.mundo.agentes) for n in ev.nichos)
    _guardar(nombre, {"config": ev.ce.__dict__, "serie": ev.serie, "fracasos": ev.fracasos,
                      "nichos": [n.historia for n in ev.nichos],
                      # una corrida extinguida también terminó (si no, el lanzador la relanzaba sin fin)
                      "terminada": ev.t_epoca >= ev.ce.epocas or vivos == 0})
    return ev


def analizar_fase4(prefijo="f4r", semilla=0, muestras=2000):
    """Plasticidad evolucionada contra la deriva neutra. La métrica plasticidad_rel (media de gen /
    valor inicial) sube sola bajo mutación sin selección: los genes con valor inicial cerca del
    piso (eta_oculta, hebb: paso de mutación ~100 % del valor) derivan hacia arriba por el borde
    en 0. Se compara cada corrida con la distribución neutra (sólo mutación) para el mismo número
    de generaciones; se usa la generación máxima, que da la deriva neutra más grande (conservador)."""
    from bioelastic.mundo.genoma import DEFECTO, NOMBRES, PLASTICIDAD, Genoma
    idx = [NOMBRES.index(p) for p in PLASTICIDAD]
    rng = np.random.default_rng(12345)
    g0 = Genoma.defecto().con(E_eq=0.85, umbral_repro=0.8)
    cache = {}

    def neutra(G):
        if G not in cache:
            R = []
            for _ in range(muestras):
                g = g0.mutar(rng)
                for _ in range(G):
                    g = g.mutar(rng)
                R.append(g.vector()[idx] / DEFECTO[idx])
            R = np.array(R)
            cache[G] = (R.mean(0), R.std(0), float(np.percentile(R.mean(1), 95)), float(R.mean(1).mean()))
        return cache[G]
    out = {}
    for r in TASAS_POR_VIDA:
        d = _hecho(f"{prefijo}_tasa{r:g}_s{semilla}")
        if d is None or not d["serie"]:
            continue
        S = [f for f in d["serie"] if "genoma_medio" in f]
        if not S:
            out[f"{r:g}"] = {"epocas": len(d["serie"]), "nota": "sin población medible"}
            continue
        f = S[-1]
        G = int(max(1, f["generacion_max"]))
        m, sd, p95, med = neutra(G)
        obs = np.array([f["genoma_medio"][p] for p in PLASTICIDAD]) / DEFECTO[idx]
        out[f"{r:g}"] = {"epocas": len(d["serie"]), "generacion_max": G,
                         "plasticidad_rel": float(obs.mean()), "neutra_media": med, "neutra_p95": p95,
                         "z_por_gen": dict(zip(PLASTICIDAD, ((obs - m) / sd).round(2).tolist())),
                         "fracasos": d["fracasos"]}
    _guardar(f"{prefijo}_analisis_s{semilla}", out)
    print(json.dumps(out, indent=1, ensure_ascii=False))


def informe_fase4(prefijo="f4r", semilla=0):
    """Resumen por corrida contra los criterios preinscritos. Referencia neutra empírica: el control
    de Baldwin (plasticidad congelada: los genes de plasticidad no se expresan, su evolución es
    deriva pura con la misma demografía). La referencia simulada de analizar_fase4 usa la
    generación máxima, que estaba subcontada (madres nacidas y muertas dentro de una época no se
    registraban), así que subestima la deriva."""
    def fila_corrida(nombre):
        d = _hecho(nombre)
        if d is None:
            return None
        S = d["serie"]
        pob = [sum(f["poblacion"]) for f in S]
        nac = [f["nacimientos"] for f in S]
        ap = [f["apertura"] for f in S]
        pl = [f["plasticidad_rel"] for f in S if f.get("plasticidad_rel") is not None]
        ult = S[-10:]
        return {"epocas": len(S), "poblacion_media": float(np.mean(pob)), "poblacion_final": pob[-1],
                "nacimientos_por_epoca": float(np.mean(nac)),
                "nacimientos_per_capita": float(np.mean(nac) / max(np.mean(pob), 1e-9)),
                "generacion_max": S[-1]["generacion_max"],
                "plasticidad_final": pl[-1] if pl else None,
                "plasticidad_ultimas10": float(np.nanmean([f.get("plasticidad_rel", np.nan) for f in ult])) if pl else None,
                "archivo_conductas": ap[-1]["archivo"], "novedad_total": int(sum(a["novedad"] for a in ap)),
                "complejidad_ultimas10": float(np.mean([a["complejidad"] for a in ap[-10:]])),
                "diversidad_conductual_ultimas10": float(np.mean([a["diversidad_conductual"] for a in ap[-10:]])),
                "diversidad_genetica_final": ap[-1]["diversidad_genetica"], "dominante_final": ap[-1]["dominante"],
                "fracasos": d["fracasos"]}
    out = {"tasas": {}, "controles": {}}
    for r in TASAS_POR_VIDA:
        f = fila_corrida(f"{prefijo}_tasa{r:g}_s{semilla}")
        if f:
            out["tasas"][f"{r:g}"] = f
    for c in ("aptitud", "baldwin"):
        f = fila_corrida(f"{prefijo}_{c}_s{semilla}")
        if f:
            out["controles"][c] = f
    vivas = {k: v["plasticidad_ultimas10"] for k, v in out["tasas"].items()
             if v["epocas"] >= 100 and v["plasticidad_ultimas10"] is not None}
    if vivas:
        kmax = max(vivas, key=vivas.get)
        extremo = kmax in (min(vivas, key=float), max(vivas, key=float))
        neutra = out["controles"].get("baldwin", {}).get("plasticidad_ultimas10")
        out["prediccion_U"] = {
            "regla": PREDICCION_U, "plasticidad_por_tasa": vivas, "maximo_en": kmax,
            "maximo_en_extremo": extremo,
            "referencia_neutra_baldwin": neutra,
            "tasas_sobre_neutra": [k for k, v in vivas.items() if neutra is not None and v > neutra],
            "veredicto": ("fracasa (máximo en un extremo)" if extremo else "máximo interior") +
                         "; la condición de 2 desvíos entre semillas no es evaluable con 1 semilla"}
    _guardar(f"{prefijo}_informe_s{semilla}", out)
    print(json.dumps(out.get("prediccion_U"), indent=1, ensure_ascii=False, default=str))


# ---------------------------------------------------------------- fase 4b: rediseño preinscrito
# Fijado el 11 dic antes de correr, a partir del análisis de poder (experiments/poder_fase4.py,
# results/mundo/f4_poder.json y f4_poder_3tasas.json).
TASAS_4B = (0.0, 3.0, 10.0)          # cambios por vida de 10^4 pasos: extremo, intermedia, extremo
SEMILLAS_4B = (0, 1, 2, 3)
BASE_4B = dict(poblacion=32, nichos=1, edad_max=10_000, epoca=1000, epocas=200, p_regen=0.3,
               sigma_log_plast=0.2)
CRITERIOS_4B = {
    "diseno": "1 nicho, población de hasta 32, vidas de 10^4 pasos, 200 épocas de 1000 pasos (~40-75 generaciones con "
              "el tiempo generacional medido en la semilla 0 de f4r: 2600-4800 pasos); genes de plasticidad con mutación "
              "logarítmica sigma 0.2; tasas 0, 3 y 10 cambios por vida; por semilla, además, Baldwin (plasticidad "
              "congelada, referencia neutra) y Singh-Barto (recompensa = aptitud), ambos con la tasa 3; semillas 0-3",
    "medida": "plasticidad = media poblacional de z = media de log(gen / valor inicial) de los genes de plasticidad, "
              "promediada en las últimas 20 épocas",
    "U_invertida": "se detecta si (i) la media entre semillas en la tasa 3 supera a la de la tasa 0 y a la de la tasa 10 "
                   "por más de 2 errores estándar de la diferencia pareada por semilla, y (ii) supera a Baldwin por más de "
                   "2 errores estándar; si no se detecta, la predicción de Stephens fracasa en este diseño",
    "paga_la_plasticidad": "población media de las últimas 100 épocas: la plasticidad paga si sistema completo (tasa 3) - "
                           "Baldwin > 2 errores estándar pareados; la recompensa interna paga si sistema completo - Singh-Barto "
                           "> 2 errores estándar pareados; se reportan también los nacimientos por cabeza",
    "desarrollo_abierto": "fracasa si en 3 o más de las 4 semillas del sistema completo (tasa 3) hay estancamiento (20 épocas "
                          "sin conducta nueva) en el último tercio o una estrategia domina 20 épocas o más; se reportan "
                          "novedad del último tercio, complejidad y diversidad, junto a Baldwin",
    "poder": "simulación Wright-Fisher (N=20, 50 generaciones, sigma 0.2, 3 tasas): con 4 semillas, poder 0.73 si el "
             "gradiente de selección es 0.1 por unidad log por generación, 0.89 si es 0.15, 0.93 si es 0.2; falsos "
             "positivos 0.00 (beta 0). Gradientes empíricos de la semilla 0 de f4r: -0.24 a 0.34 por unidad log, con "
             "errores estándar del mismo tamaño. Si el gradiente real es 0.05 o menos, este diseño no tiene poder "
             "(haría falta G de 100 a 200 y 8 semillas: más de 100 h de CPU) y queda para GPU",
    "presupuesto": "~1.3 h de CPU por corrida (1.2 ms por agente-paso, ~20 agentes, 2e5 pasos); 5 corridas por semilla "
                   "y 4 semillas: ~26 h",
}


CRITERIOS_4B["enmienda_2026-12-11"] = (
    "Caso no previsto: extinción estocástica de los fundadores antes de reproducirse (semilla 0: tasas 3 y 10 "
    "extinguidas en la época 2 y Baldwin en la 3; los 16 fundadores mueren de inanición entre los pasos 190 y 270, "
    "sin ataques). Se agrega antes de computar cualquier veredicto y aplica igual a todas las condiciones: si la "
    "población se extingue dentro de las primeras 10 épocas (establecimiento), se refunda con una nueva tirada de "
    "fundadores, hasta 5 intentos por corrida; el intento 0 usa la semilla original y el intento k >= 1 una "
    "subsemilla determinista derivada de (semilla, condición, intento). Se reporta el número de intentos de cada "
    "corrida y la tasa de fracasos de establecimiento por condición como resultado aparte. Si se agotan los 5 "
    "intentos, la corrida es un colapso y la semilla no es evaluable para la U ni para 'paga la plasticidad'. Las "
    "extinciones después de la época 10 no se refundan: son resultado, y la semilla tampoco es evaluable para esas "
    "reglas (no hay población que medir). Alternativa descartada: fundadores con E0 = E_eq, porque cambia la "
    "biología del nacimiento respecto del diseño f4r.")
CONDICIONES_4B = ("tasa0", "tasa3", "tasa10", "baldwin", "aptitud")
ESTABLECIMIENTO_EPOCAS = 10
MAX_INTENTOS = 5


def subsemilla(semilla: int, condicion: str, intento: int) -> int:
    """Intento 0: la semilla original; intento k >= 1: derivada de (semilla, condición, intento)."""
    if intento == 0:
        return semilla
    ss = np.random.SeedSequence([semilla, CONDICIONES_4B.index(condicion), intento])
    return int(ss.generate_state(1)[0] % (2 ** 31 - 1))


def _colapso_temprano(d) -> bool:
    S = d["serie"]
    return bool(d.get("terminada")) and len(S) <= ESTABLECIMIENTO_EPOCAS and sum(S[-1]["poblacion"]) == 0


def fase4b(semillas=SEMILLAS_4B, limite_cpu_s=540.0):
    corridas = []
    for s_ in semillas:
        for r in TASAS_4B:
            corridas.append((f"f4b_tasa{r:g}_s{s_}", f"tasa{r:g}", s_, dict(tasa_cambio=r / 10_000)))
        corridas.append((f"f4b_baldwin_s{s_}", "baldwin", s_, dict(tasa_cambio=3 / 10_000, congelado=True)))
        corridas.append((f"f4b_aptitud_s{s_}", "aptitud", s_, dict(tasa_cambio=3 / 10_000, recompensa="aptitud")))
    for nombre, cond, s_, extra in corridas:
        d = _hecho(nombre)
        if d is not None and _colapso_temprano(d) and d.get("intento", 0) < MAX_INTENTOS - 1:
            # fracaso de establecimiento: se archiva el intento y se refunda (enmienda del 2026-12-11)
            k = d.get("intento", 0)
            previos = d.get("intentos_previos", []) + [{"intento": k, "semilla": subsemilla(s_, cond, k),
                                                        "extinta_en_epoca": len(d["serie"])}]
            for ext in ("json", "pkl"):
                f = SALIDA / f"{nombre}.{ext}"
                if f.exists():
                    os.replace(f, SALIDA / f"{nombre}_intento{k}.{ext}")
            _guardar(nombre + "_pendiente", {"intento": k + 1, "intentos_previos": previos})
            d = None
        if d is not None and (len(d["serie"]) >= BASE_4B["epocas"] or d.get("terminada")):
            continue
        pend = _hecho(nombre + "_pendiente") or {"intento": 0, "intentos_previos": []}
        _correr_evo(nombre, limite_cpu_s=limite_cpu_s, **BASE_4B, **extra,
                    semilla=subsemilla(s_, cond, pend["intento"]))
        d = _hecho(nombre)
        if d is not None:
            d.update({"intento": pend["intento"], "intentos_previos": pend["intentos_previos"],
                      "semilla_base": s_, "condicion": cond})
            _guardar(nombre, d)
        return False
    return True


def veredicto_fase4b(semillas=SEMILLAS_4B):
    """Aplica las reglas preinscritas de CRITERIOS_4B a lo que haya corrido."""
    def serie(n):
        d = _hecho(n)
        return d["serie"] if d else None

    def plast(S):
        v = [f.get("plasticidad_log") for f in S[-20:] if f.get("plasticidad_log") is not None]
        return float(np.mean(v)) if v else np.nan

    def pob(S):
        return float(np.mean([sum(f["poblacion"]) for f in S[-100:]]))

    def dif(a, b):
        d = np.array(a) - np.array(b)
        d = d[~np.isnan(d)]
        if len(d) < 2:
            return {"media": float(d.mean()) if len(d) else None, "ee": None, "supera_2ee": None}
        ee = float(d.std(ddof=1) / np.sqrt(len(d)))
        return {"media": float(d.mean()), "ee": ee, "supera_2ee": bool(d.mean() > 2 * ee)}
    P = {r: [] for r in TASAS_4B}
    B, A, F = [], [], []
    filas = {}
    no_evaluables = {}
    establecimiento = {c: {"intentos": 0, "fracasos": 0, "agotadas": 0} for c in CONDICIONES_4B}
    for s_ in semillas:
        for c in CONDICIONES_4B:
            d = _hecho(f"f4b_{c}_s{s_}")
            if d is None:
                continue
            prev = d.get("intentos_previos", [])
            establecimiento[c]["intentos"] += len(prev) + 1
            establecimiento[c]["fracasos"] += len(prev) + (1 if _colapso_temprano(d) else 0)
            establecimiento[c]["agotadas"] += int(_colapso_temprano(d))
        S = {r: serie(f"f4b_tasa{r:g}_s{s_}") for r in TASAS_4B}
        Sb, Sa = serie(f"f4b_baldwin_s{s_}"), serie(f"f4b_aptitud_s{s_}")
        if any(v is None for v in S.values()) or Sb is None or Sa is None:
            no_evaluables[s_] = "faltan corridas"
            continue
        cortas = [n for n, x in list(zip([f"tasa{r:g}" for r in TASAS_4B], S.values())) + [("baldwin", Sb), ("aptitud", Sa)]
                  if len(x) < BASE_4B["epocas"]]
        if cortas:
            no_evaluables[s_] = "colapso (sin población que medir) en: " + ", ".join(cortas)
            continue
        for r in TASAS_4B:
            P[r].append(plast(S[r]))
        B.append(plast(Sb))
        F.append(pob(S[3.0]))
        A.append((pob(Sb), pob(Sa)))
        ap = [f["apertura"] for f in S[3.0]]
        tercio = ap[2 * len(ap) // 3:]
        filas[s_] = {"plasticidad": {f"{r:g}": P[r][-1] for r in TASAS_4B}, "baldwin": B[-1],
                     "poblacion": {"completo": F[-1], "baldwin": A[-1][0], "aptitud": A[-1][1]},
                     "estancado_ultimo_tercio": any(a["epocas_sin_novedad"] >= 20 for a in tercio),
                     "dominio_20": any(a["epocas_con_dominio"] >= 20 for a in ap),
                     "novedad_ultimo_tercio": int(sum(a["novedad"] for a in tercio))}
    K = len(filas)
    for c, v in establecimiento.items():
        v["tasa_fracaso"] = v["fracasos"] / v["intentos"] if v["intentos"] else None
    out = {"semillas_evaluables": K, "no_evaluables": no_evaluables, "establecimiento_por_condicion": establecimiento,
           "por_semilla": filas, "criterios": CRITERIOS_4B}
    if K:
        d30, d310, d3b = dif(P[3.0], P[0.0]), dif(P[3.0], P[10.0]), dif(P[3.0], B)
        out["U_invertida"] = {"3_menos_0": d30, "3_menos_10": d310, "3_menos_baldwin": d3b,
                              "detectada": bool(d30["supera_2ee"] and d310["supera_2ee"] and d3b["supera_2ee"])}
        out["paga_la_plasticidad"] = dif(F, [a[0] for a in A])
        out["paga_la_recompensa_interna"] = dif(F, [a[1] for a in A])
        malos = sum(1 for f in filas.values() if f["estancado_ultimo_tercio"] or f["dominio_20"])
        out["desarrollo_abierto"] = {"semillas_con_fracaso": malos, "fracasa": malos >= 3}
    _guardar("f4b_veredicto", out)
    print(json.dumps({k: v for k, v in out.items() if k != "criterios"}, indent=1, ensure_ascii=False))


def fase4_minima():
    """Corrida mínima (2+ generaciones) de la evolución con todo encendido y de los dos controles."""
    base = dict(poblacion=8, nichos=2, edad_max=1500, epoca=500, epocas=8, p_regen=0.15,
                tasa_cambio=1e-3, semilla=0)
    for nombre, extra in (("f4_minima", {}), ("f4_minima_aptitud", {"recompensa": "aptitud"}),
                          ("f4_minima_baldwin", {"congelado": True})):
        if _hecho(nombre) is None:
            t0 = os.times()
            ev = _correr_evo(nombre, **base, **extra)
            cpu = os.times().user - t0.user
            d = _hecho(nombre)
            d["cpu_s"] = cpu
            d["pasos_agente"] = int(sum(sum(f["poblacion"]) for f in ev.serie) * base["epoca"] / len(ev.nichos))
            _guardar(nombre, d)


def fase4(semillas=(0, 1, 2), limite_cpu_s=540.0, nichos=2, epocas=200, prefijo="f4"):
    """Corrida larga: una a la vez, sin otras corridas pesadas. Población 32 por nicho, vidas de 10^4 pasos,
    épocas de 1000 pasos; barrido de la tasa de cambio y controles. Cada proceso trabaja hasta
    ~9 min de CPU y sale con la caché guardada; un lazo de shell lo relanza hasta terminar."""
    # p_regen 0.3: con el 0.08 de la fase 3 el mundo sostiene ~8 agentes y la población de 32
    # nunca se alcanza (ni el criterio mínimo endurece el nicho)
    base = dict(poblacion=32, nichos=nichos, edad_max=10_000, epoca=1000, epocas=epocas, p_regen=0.3)
    corridas = []
    for s in semillas:
        for r in TASAS_POR_VIDA:
            corridas.append((f"{prefijo}_tasa{r:g}_s{s}", dict(tasa_cambio=r / 10_000, semilla=s)))
        corridas.append((f"{prefijo}_aptitud_s{s}", dict(tasa_cambio=3 / 10_000, recompensa="aptitud", semilla=s)))
        corridas.append((f"{prefijo}_baldwin_s{s}", dict(tasa_cambio=3 / 10_000, congelado=True, semilla=s)))
    for nombre, extra in corridas:
        d = _hecho(nombre)
        if d is not None and (len(d["serie"]) >= epocas or d.get("terminada") or
                              any(f.get("poblacion") == [0] * nichos for f in d["serie"][-1:])):
            continue
        _correr_evo(nombre, limite_cpu_s=limite_cpu_s, **base, **extra)
        return False                      # un tramo por proceso
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--exp", default="")
    ap.add_argument("--semillas", default="0,1,2,3,4")
    ap.add_argument("--prefijo", default="f3")
    ap.add_argument("--nichos", type=int, default=2)
    ap.add_argument("--epocas", type=int, default=200)
    ap.add_argument("--prefijo4", default="f4")
    a = ap.parse_args()
    sem = tuple(int(x) for x in a.semillas.split(","))
    if a.cmd == "fase1":
        fase1(sem)
    elif a.cmd == "criterios_c":
        _guardar("criterios_fase3c", {
            "prefijo": "f3c", "experimento": "retro",
            "cambio": "sólo la LTP hebbiana marca; la normalización de Oja no (diagnóstico: en las semillas 1, 3 y 10 de f3b la retención negativa venía de marcas hebbianas capturadas: -0.95, -1.59, -1.01)",
            "semillas": "0 en adelante hasta 8 o más evaluables (todas las condiciones vivas)",
            "reglas_de_fracaso": CRITERIOS["retro"],
            "regla_final": "por semilla evaluable, 'retiene' si retención(fuerte, mismo contexto) > 0 y retención(fuerte, mismo contexto) - retención(control) >= 0.1; si 'retiene' no ocurre en más de la mitad de las evaluables, el marcado y captura se borra del aprendiz y va al registro negativo"})
    elif a.cmd == "criterios_b":
        _guardar("criterios_fase3b", {"semillas_finales": [0, 1, 2, 3, 4], "semillas_piloto": "100+",
                                      "prefijo": "f3b", "reglas_de_fracaso": CRITERIOS, "cambios": CAMBIOS_B})
    elif a.cmd == "criterios":
        _guardar("criterios_fase3", {"semillas_finales": [0, 1, 2, 3, 4], "semillas_piloto": "100+",
                                     "reglas_de_fracaso": CRITERIOS})
    elif a.cmd == "fase3":
        exps = a.exp.split(",") if a.exp else list(EXPERIMENTOS)
        fase3(exps, sem, prefijo=a.prefijo)
    elif a.cmd == "reevaluar":
        for e in EXPERIMENTOS:
            for s_ in sem:
                nombre = f"{a.prefijo}_{e}_s{s_}"
                d = _hecho(nombre)
                if d is not None and e in CRITERIOS:
                    d["fracasos"] = evaluar(e, d)
                    _guardar(nombre, d)
        resumen(a.prefijo, sem)
    elif a.cmd == "resumen":
        resumen(a.prefijo, sem)
    elif a.cmd == "criterios_4b":
        _guardar("criterios_fase4b", CRITERIOS_4B)
    elif a.cmd == "fase4b":
        raise SystemExit(0 if fase4b() else 3)
    elif a.cmd == "veredicto_fase4b":
        veredicto_fase4b()
    elif a.cmd == "informe_fase4":
        informe_fase4(a.prefijo4, sem[0])
    elif a.cmd == "analizar_fase4":
        analizar_fase4(a.prefijo4, sem[0])
    elif a.cmd == "fase4_minima":
        fase4_minima()
    elif a.cmd == "fase4":
        listo = fase4(sem, nichos=a.nichos, epocas=a.epocas, prefijo=a.prefijo4)
        raise SystemExit(0 if listo else 3)
    else:
        raise SystemExit(f"comando desconocido: {a.cmd}")


if __name__ == "__main__":
    main()
