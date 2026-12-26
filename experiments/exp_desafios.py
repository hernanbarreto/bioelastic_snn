"""Una vida de desafíos con una sola red (bioelastic/mundo/desafios.py): qué recuerda, qué le cuesta y si descansa.

    python experiments/exp_desafios.py correr GUION COND[,COND] A-B     # semillas A..B-1, una vida por archivo, retoma
    python experiments/exp_desafios.py validez                          # controles programados: quien domina, ¿puede vivir?
    python experiments/exp_desafios.py informe

Los guiones, las rachas, los topes y las semillas salen de experiments/desafios_criterios.json.
Resultados: results/desafios/<guion>/<cond>/s<semilla>.json
"""
from __future__ import annotations

import copy
import json
import pathlib
import subprocess
import sys
import time

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from bioelastic.mundo import desafios as D  # noqa: E402
from bioelastic.mundo import pong as PG  # noqa: E402

CRIT = RAIZ / "experiments" / "desafios_criterios.json"
SALIDA = RAIZ / "results" / "desafios"
CONDICIONES = {
    "default": {},
    "suf": dict(suficiencia=True),                                   # aprende según la suficiencia
    "suf_alerta": dict(suficiencia=dict(alerta=True)),               # la sorpresa adelanta la vigilancia
    "sil": dict(explorar=1000.0, silencio=True),
    "suf_sil": dict(suficiencia=True, explorar=1000.0, silencio=True),
}
P_SPK, P_SYN = 1.0e-6, 4.0e-8


def criterios() -> dict:
    return json.loads(CRIT.read_text())


def guion(nombre: str, semilla: int, C: dict | None = None) -> list[dict]:
    """La lista de desafíos de una vida. Los nombres de los desafíos y los guiones están en el JSON."""
    C = C or criterios()
    g = [dict(C["desafios"][x] if isinstance(x, str) else {**C["desafios"][x["de"]], **{k: v for k, v in x.items() if k != "de"}},
              nombre=x if isinstance(x, str) else x["de"]) for x in C["guiones"][nombre]["fases"]]
    for d in g:
        if "pasos" in d:
            d.pop("racha", None)
    v = C["guiones"][nombre].get("visitas")
    if v:       # cada desafío de la lista, en orden sorteado por la semilla, de a rondas y sin repetir el que acaba de pasar
        rng, ant = np.random.default_rng([semilla, 77]), g[-1]["nombre"] if g else None
        for _ in range(v["rondas"]):
            p = list(rng.permutation(v["de"]))
            if p[0] == ant and len(p) > 1:
                p = p[1:] + p[:1]
            ant = p[-1]
            for x in p:
                d = {k: w for k, w in C["desafios"][x].items() if k not in ("racha", "tope", "quedarse")}
                g.append(dict(d, pasos=v["pasos"], nombre=str(x), visita=True))
    return g


# ---------------------------------------------------------------------- medidas sobre la red
def pesos(red) -> tuple[np.ndarray, np.ndarray]:
    """Lo que decide (el actor y el crítico) y la corteza."""
    return (np.concatenate([red.W_a.w.ravel(), red.w_c.w.ravel()]),
            np.concatenate([red.red.W[l].ravel() for l in range(1, red.red.L + 1)]).astype(float))


def rachas(I: list, t0: int, cortes=(10, 20, 30, 40, 60)) -> dict:
    """Pasos hasta la primera racha de cada largo."""
    out, c = {}, 0
    for t, x in I:
        c = c + 1 if x else 0
        if c in cortes:
            out.setdefault(str(c), t - t0)
    return out


def cuentas(ag) -> dict:
    c = ag.red.cuenta
    syn = c["syn_red"] + c["syn_lectura"] + c["syn_lateral"]
    return {"energia_aprender": P_SPK * c["spk_aprender"] + P_SYN * syn, "reposo": float(c.get("pasos_sabe", 0)),
            "sesgo": float(c.get("sesgo_explorar", 0.0))}


def congelar(ag):
    """Una copia que no aprende nada: lo que la red sabe en este momento."""
    q = copy.deepcopy(ag)
    q.red.plasticidad, q.red.capas = "congelada", []
    return q


def examinar(ag, d: dict, semilla: int, pasos: int, ojo: str = "comun") -> dict:
    """La copia congelada juega un desafío. Mide lo que sabe, no lo rápido que lo reaprende."""
    q = congelar(ag)
    q.E_prev, q.V_prev, q.accion, q.red._E_prev, q.red.suf = None, None, -1, None, None
    m = D.MundoDesafios([dict({k: v for k, v in d.items() if k not in ("racha", "tope", "pasos")}, pasos=pasos)],
                        semilla + 500_000, ojo)
    o = m.observar()
    while not m.fin:
        a = q.paso(o)
        o = m.paso(a, q.spikes, q.sinapsis)
    I = [r for _, r in m.fases[0]["intentos"]]
    return {"acierto": float(np.mean(I)) if I else 0.0, "n": len(I)}


def foto(red) -> dict:
    return copy.deepcopy({"accion": (red.W_a.w, red.w_c.w), "corteza": (red.red.W, red.red.b)})


def injertar(ag, vieja: dict, parte: str):
    """La red de ahora con una parte de cuando dominaba el desafío: dice en qué parte está lo que se pisó."""
    q = copy.deepcopy(ag)
    if parte == "accion":
        q.red.W_a.w, q.red.w_c.w = copy.deepcopy(vieja["accion"])
    else:
        q.red.red.W, q.red.red.b = copy.deepcopy(vieja["corteza"])
    return q


def politica(ag, X: list[np.ndarray]) -> np.ndarray:
    q = congelar(ag).red
    out = []
    for x in X:
        q.percibir(x, None)
        z = q.W_a.w @ q.phi
        z = np.exp(z - z.max())
        out.append(z / z.sum())
    return np.array(out)


# ---------------------------------------------------------------------- una vida
def vivir(nombre: str, cond: str, semilla: int, C: dict | None = None) -> dict:
    C = C or criterios()
    G = guion(nombre, semilla, C)
    opc = C["guiones"][nombre]
    PG.VERSIONES[cond] = CONDICIONES[cond]
    t0 = time.time()
    m, ag = D.MundoDesafios(G, semilla, opc.get("ojo", "comun")), D.agente(semilla, cond, opc.get("ojo", "comun"))
    o, k = m.observar(), 0
    fases, serie, X = [], [], []
    c0, w0 = cuentas(ag), pesos(ag.red)
    cs, ws, fs, ts = c0, w0, 0, 0
    pi, fotos = [], {}
    cada = opc.get("serie", 0)
    while not m.fin:
        a = ag.paso(o)
        if opc.get("politica") and k == 0 and m.t % 7 == 0:       # percepciones del primer desafío, las últimas 600
            X = (X + [np.concatenate([D.Interfaz(m.ojo).codificar(o, ag.accion), ag._extra])])[-600:]
        o = m.paso(a, ag.spikes, ag.sinapsis)
        fs += o.intento == 0
        if cada and m.t % cada == 0:
            c, w = cuentas(ag), pesos(ag.red)
            serie.append({"t": m.t, "fase": k, "fallos": int(fs), "E": o.E,
                          "energia_aprender": (c["energia_aprender"] - cs["energia_aprender"]) / (m.t - ts),
                          "reposo": (c["reposo"] - cs["reposo"]) / (m.t - ts), "sesgo": (c["sesgo"] - cs["sesgo"]) / (m.t - ts),
                          **{f"cambio_{q}": float(np.linalg.norm(w[i] - ws[i]) / (np.linalg.norm(ws[i]) + 1e-12))
                             for i, q in enumerate(("decide", "corteza"))}})
            cs, ws, fs, ts = c, w, 0, m.t
        if m.fin or len(m.fases) - 1 > k:
            f, c, w = m.fases[k], cuentas(ag), pesos(ag.red)
            I = f["intentos"]
            r = {"nombre": G[k]["nombre"], "t0": f["t0"], "t1": f["t1"], "domina": f["domina"],
                 "pasos": f["t1"] - f["t0"], "acierto": float(np.mean([x for _, x in I])) if I else 0.0, "n": len(I),
                 "intentos": "".join(str(x) for _, x in I), "primeros": [x for _, x in I[:40]],
                 "t_fallos": [t - f["t0"] for t, x in I if x == 0][:60], "t_racha": rachas(I, f["t0"]),
                 "E": o.E, **{q: c[q] - c0[q] for q in c},
                 "cambio_decide": float(np.linalg.norm(w[0] - w0[0]) / (np.linalg.norm(w0[0]) + 1e-12))}
            if not G[k].get("visita") and opc.get("examen"):
                # lo que acaba de aprender, y todo lo visto tras los desafíos nuevos y al cerrar la secuencia
                todo = k == len(opc["fases"]) - 1 or G[k]["nombre"] not in [d["nombre"] for d in G[:k]]
                vistos = list(dict.fromkeys(d["nombre"] for d in G[:k + 1])) if todo else [G[k]["nombre"]]
                n1 = G[0]["nombre"]
                if opc.get("injerto") and todo and k > 0 and G[k]["nombre"] != n1 and n1 in fotos:
                    r["injerto"] = {x: examinar(injertar(ag, fotos[n1], x), C["desafios"][n1], semilla, opc["examen"], m.ojo)
                                    for x in ("accion", "corteza")}
                fotos.setdefault(G[k]["nombre"], foto(ag.red))
                r["sabe"] = {x: examinar(ag, C["desafios"][x], semilla, opc["examen"], m.ojo) for x in vistos}
            if opc.get("politica"):
                pi.append(politica(ag, X))
            fases.append(r)
            if opc.get("charla"):
                print("  ", cond, semilla, r["nombre"], r["pasos"], r["domina"], round(r["acierto"], 3), "reposo", r["reposo"],
                      "primeros 20:", sum(r["primeros"][:20]), {x: round(v["acierto"], 2) for x, v in r.get("sabe", {}).items()},
                      "E", round(r["E"], 1), round(time.time() - t0), "s", flush=True)
            c0, w0, k = c, w, k + 1
    out = {"guion": nombre, "cond": cond, "semilla": semilla, "pasos": m.t, "fases": fases, "serie": serie,
           "segundos": round(time.time() - t0, 1),
           "codigo": subprocess.run(["git", "-C", str(RAIZ), "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True).stdout.strip()}
    if opc.get("examen"):
        out["sabe_final"] = {x: examinar(ag, C["desafios"][x], semilla, opc["examen"], m.ojo)
                             for x in dict.fromkeys(d["nombre"] for d in G)}
    if ag.red.suf is not None:
        out["cambios"] = ag.red.suf.cambios
    if pi:      # cuánto cambió lo que elige, en la zona cambiada y en el resto (distancia de variación total)
        z = np.array([x[D.SITIO_CRUCE:PG.N_SITIOS].any() for x in X])
        tv = lambda a, b, s: float(0.5 * np.abs(a[s] - b[s]).sum(1).mean()) if s.any() else None  # noqa: E731
        out["politica"] = [{"entre": [i, i + 1], "zona": tv(pi[i], pi[i + 1], z), "resto": tv(pi[i], pi[i + 1], ~z)}
                           for i in range(len(pi) - 1)]
    return out


def correr(nombre: str, conds: list[str], semillas, C: dict | None = None) -> None:
    for s in semillas:
        for c in conds:
            f = SALIDA / nombre / c / f"s{s}.json"
            if f.exists():
                continue
            r = vivir(nombre, c, s, C)
            r["pasos_por_segundo"] = round(r["pasos"] / max(r["segundos"], 0.1))
            f.parent.mkdir(parents=True, exist_ok=True)
            f.with_suffix(".tmp").write_text(json.dumps(r, ensure_ascii=False))
            f.with_suffix(".tmp").rename(f)
            print(nombre, c, s, [(x["nombre"], x["pasos"], x["domina"], round(x["acierto"], 3)) for x in r["fases"]][:6],
                  r["segundos"], "s", flush=True)


def validez(pasos: int = 20000, spikes: float = 900.0) -> dict:
    """Quien domina cada desafío, ¿puede vivir de eso? El control programado juega y paga el gasto de la red."""
    out = {}
    for n, d in criterios()["desafios"].items():
        m = D.MundoDesafios([dict({k: v for k, v in d.items() if k not in ("racha", "tope")}, pasos=pasos)], 10000)
        ing, E = 0.0, m.observar().E
        for _ in range(pasos):
            m.j.m.E = min(m.j.m.E, 0.5)      # sin tocar el techo de la reserva: lo que cobra se ve entero
            E, g = m.j.m.E, m.gasto
            o = m.paso(m.control(), spikes, 0.0)
            ing += o.E - E + (m.gasto - g)
        I = [r for _, r in m.fases[0]["intentos"]]
        mejor = c = 0
        for r in I:
            c = c + 1 if r else 0
            mejor = max(mejor, c)
        out[n] = {"acierto": float(np.mean(I)), "racha_maxima": mejor, "intentos": len(I), "ingreso_por_paso": ing / pasos,
                  "gasto_por_paso": m.gasto / pasos, "balance_por_paso": (ing - m.gasto) / pasos}
        print(n, {k: round(v, 5) for k, v in out[n].items()}, flush=True)
    SALIDA.mkdir(parents=True, exist_ok=True)
    (SALIDA / "validez.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


if __name__ == "__main__":
    if sys.argv[1] == "correr":
        a, b = map(int, sys.argv[4].split("-"))
        correr(sys.argv[2], sys.argv[3].split(","), range(a, b))
    elif sys.argv[1] == "validez":
        validez()
