"""Una vida de desafíos con una sola red (bioelastic/mundo/desafios.py): qué recuerda, qué le cuesta y si descansa.

vivir(guion, condición, semilla) en Python, que es la referencia; vivir_nucleo, lo mismo en Rust, bit a bit; vivir_motor, el que diga BIOELASTIC_NUCLEO.
Los guiones, las rachas y los topes salen de experiments/mundos.json. Las semillas y lo que se mide, de mundos.py y los criterios de cada medición.
"""
from __future__ import annotations

import copy
import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np
from scipy import stats

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from bioelastic.mundo import desafios as D  # noqa: E402
from bioelastic.mundo.cerebro import SUENO_DEFECTO  # noqa: E402
from bioelastic.mundo import pong as PG  # noqa: E402

CRIT = RAIZ / "experiments" / "mundos.json"
SALIDA = RAIZ / "results" / "desafios"
# la 0.7.0 y la 0.8.0 escritas enteras: no cambian si cambia el default (registro 6.43 y 6.48)
CONDICIONES = {"hr_todo": dict(
    eta=0.1, retro=0.0, explorar=1000.0, silencio=True, sustento=True, sueno={**SUENO_DEFECTO, "goteo": True}, suficiencia={"evidencia": True},
    ramas=dict(maximo=8, reconoce="ver", practica=True, directa=True, contrasta=True, vuelve=True, mejora=True, separa=True, turnos="nuevo", nunca_visto=True, actos=True),
    soltar=0.01, soltar_por="siempre", marco=6.0, marco_ejes=((0, 2),), marco_rama=True, marco_onda=8, averigua=12.0, horizonte=1.0, consecuencia=True, rastro=10.0)}
CONDICIONES["v08"] = dict(CONDICIONES["hr_todo"], reparte_sabe=True,
                          suficiencia={"evidencia": True, **dict.fromkeys(("examina", "llena", "descansa", "mejorando", "ya", "vara", "cierra"), True)},
                          ramas=dict(CONDICIONES["hr_todo"]["ramas"], **dict.fromkeys(("mapas", "termina", "vieron", "despierta", "mide", "mira", "limpia"), True)))
# qué actos se oponen lo dice el cuerpo: en la vida de desafíos los tres actos son atrás, quieto y adelante; CartPole suelto tiene dos; en W4 no hay
_OPUESTOS = {"carro": ((0, 1),), "w4": ()}


def con_cuerpo(k: dict, mundo: str) -> dict:
    """Los argumentos del cerebro con los actos opuestos del cuerpo de ese mundo. Sin actos opuestos no hay marco."""
    if not k.get("marco"):                      # la vigente, suelta: el marco lo pone el cuerpo. Estas dos lo piden, y donde no hay no actúan
        return {q: v for q, v in k.items() if _OPUESTOS.get(mundo, True) or q not in ("marco_duda", "marco_grupo")}
    e = _OPUESTOS.get(mundo, k["marco_ejes"])
    if e:
        return {**k, "marco_ejes": e}
    k = {q: v for q, v in k.items() if not q.startswith("marco") and q != "averigua"}        # y sin marco no hay con qué ver qué hace cada acto
    return {**k, "ramas": {q: v for q, v in k["ramas"].items() if q not in ("actos", "tantea", "mapas", "termina")}} if isinstance(k.get("ramas"), dict) else k


COBRO: dict = {}                                 # cuánto se cobra cada spike y sinapsis, por condición; 1 si no está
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
            p = list(rng.permutation(v["de"] if isinstance(v["de"], list) else [x for x, n in v["de"].items() for _ in range(n)]))
            while any(x == y for x, y in zip([ant, *p], p)) and not isinstance(v["de"], list):     # con veces distintas: sin repetir seguido
                p = list(rng.permutation(p))
            if isinstance(v["de"], list) and p[0] == ant and len(p) > 1:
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
    syn += c.get("syn_consolidar", 0.0) + c.get("syn_ramas", 0.0)
    return {"energia_aprender": P_SPK * c["spk_aprender"] + P_SYN * syn, "repasos": float(c["repasos"]), "reposo": float(c.get("pasos_sabe", 0)),
            "sesgo": float(c.get("sesgo_explorar", 0.0))}


def congelar(ag):
    """Una copia que no aprende nada: lo que la red sabe en este momento."""
    q = copy.deepcopy(ag)
    q.red.plasticidad, q.red.capas = "congelada", []
    return q


def examinar(ag, d: dict, semilla: int, pasos: int, ojo: str = "comun", cobro: float = 1.0, anota: bool = False) -> dict:
    """La copia congelada juega un desafío. Mide lo que sabe, no lo rápido que lo reaprende. anota: sigue anotando qué líneas del
    ojo se encienden juntas, que es percibir y no aprender: al abrir una rama las separa, y sin volver a anotarlas confunde el lugar de cada cosa."""
    q = congelar(ag)
    if anota and q.red.ejes is not None:
        q.red.ejes.anota = True
    q.E_prev, q.V_prev, q.accion, q.red._E_prev = None, None, -1, None
    if q.red.ram is None:
        q.red.suf = None
    else:           # con ramas, lo que sabe incluye recordar: prueba lo guardado y no aprende. Los fallos de buscar cuentan
        if q.red.ram.practica is not None:      # con la original puesta, y sin practicar
            q.red.ram.practica.cancelar(q.red.ram)
            q.red.ram.practica = None
        if not q.red.sabe:
            q.red.ram.guardar(False)
        q.red.suf.cerrada, q.red.suf.A, q.red.ram.prueba = True, 0.0, False
    q.red.pendientes, q.red._alarma, q.red.w_exp = 0, False, 0.0          # despierta y sin explorar: solo lo que sabe
    m = D.MundoDesafios([dict({k: v for k, v in d.items() if k not in ("racha", "tope", "pasos")}, pasos=pasos)],
                        semilla + 500_000, ojo)
    o = m.observar()
    while not m.fin:
        a = q.paso(o)
        o = m.paso(a, q.spikes * cobro, q.sinapsis * cobro)
    I = [r for _, r in m.fases[0]["intentos"]]
    return {"acierto": float(np.mean(I)) if I else 0.0, "n": len(I)}


def sola(ag, r, d: dict, semilla: int, pasos: int, ojo: str = "comun", cobro: float = 1.0, anota: bool = False) -> float:
    """El acierto de una rama guardada, sola y con la corteza de este momento: si la corteza que comparte la sigue sirviendo."""
    q = copy.deepcopy(ag)
    q.red.ram._abrir(r)
    q.red.ram = None
    return examinar(q, d, semilla, pasos, ojo, cobro, anota)["acierto"]


def arreglos(red) -> list[np.ndarray]:
    return [red.W_a.w, red.w_c.w, *red.red.W[1:], *red.red.b[1:]]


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
    PG.VERSIONES["desafios: " + cond] = CONDICIONES[cond]          # sin tocar el default del paquete, que ahora duerme
    t0 = time.time()
    m, ag = D.MundoDesafios(G, semilla, opc.get("ojo", "comun")), D.agente(semilla, "desafios: " + cond, opc.get("ojo", "comun"))
    o, k = m.observar(), 0
    fases, serie, X = [], [], []
    c0, w0 = cuentas(ag), pesos(ag.red)
    cs, ws, fs, ts = c0, w0, 0, 0
    pi, fotos, archivo, visto = [], {}, {}, np.zeros(ag.red.red.sizes[0])
    borradas = []               # con mantenimiento: lo que sabía cada rama borrada y lo mejor que quedó, por desafío
    lectura, H = [], 0          # ramas solo en la acción: cada rama que alcanza, sola, al guardarla y al cerrar la secuencia
    cada, cobro = opc.get("serie", 0), COBRO.get(cond, 1.0)
    while not m.fin:
        a = ag.paso(o)
        if ag.red.ram_accion and opc.get("examen") and len(ag.red.ram.historia) > H:
            H, r = len(ag.red.ram.historia), ag.red.ram.actual
            if r is not None and r.alcanza and not any(r is q["rama"] for q in lectura):
                lectura.append({"rama": r, "desafio": G[k]["nombre"], "t": m.t,
                                "recien": sola(ag, r, C["desafios"][G[k]["nombre"]], semilla, opc["examen"], m.ojo, cobro, opc.get("examen_anota", False))})
        while ag.red.ram is not None and ag.red.ram.papelera:
            t_, que, r_ = ag.red.ram.papelera.pop(0)
            n_ = opc.get("examen_borradas", 4000)
            v_ = {x: [sola(ag, r_, C["desafios"][x], semilla, n_, m.ojo, cobro, opc.get("examen_anota", False)),
                      max([sola(ag, q, C["desafios"][x], semilla, n_, m.ojo, cobro, opc.get("examen_anota", False)) for q in ag.red.ram.R], default=0.0)]
                  for x in dict.fromkeys(d["nombre"] for d in G[:k + 1])}
            borradas.append({"t": m.t, "que": que, "completa": bool(r_.alcanza), "acierto": v_,
                             "se_pierde": max(max(0.0, a_ - b_) for a_, b_ in v_.values())})
        if opc.get("politica") and k == 0 and m.t % 7 == 0:       # percepciones del primer desafío, las últimas 600
            X = (X + [np.concatenate([D.Interfaz(m.ojo).codificar(o, ag.accion), ag._extra])])[-600:]
        if opc.get("fotos"):
            visto += (D.Interfaz(m.ojo).codificar(o, ag.accion) - visto) / 1000.0
        o = m.paso(a, ag.spikes * cobro, ag.sinapsis * cobro)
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
                 "pasos": f["t1"] - f["t0"], "quedarse": G[k].get("quedarse", 0), "acierto": float(np.mean([x for _, x in I])) if I else 0.0, "n": len(I),
                 "intentos": "".join(str(x) for _, x in I), "primeros": [x for _, x in I[:40]],
                 "t_fallos": [t - f["t0"] for t, x in I if x == 0][:60], "t_racha": rachas(I, f["t0"]),
                 "E": o.E, **{q: c[q] - c0[q] for q in c},
                 "cambio_decide": float(np.linalg.norm(w[0] - w0[0]) / (np.linalg.norm(w0[0]) + 1e-12))}
            if not G[k].get("visita") and opc.get("examen"):
                # lo que acaba de aprender, y todo lo visto tras los desafíos nuevos y al cerrar la secuencia
                todo = k == len(opc["fases"]) - 1 or G[k]["nombre"] not in [d["nombre"] for d in G[:k]]
                vistos = list(dict.fromkeys(d["nombre"] for d in G[:k + 1])) if todo else [G[k]["nombre"]]
                if opc.get("adelanto"):          # también lo que todavía no vio
                    vistos = list(dict.fromkeys(d["nombre"] for d in G))
                n1 = G[0]["nombre"]
                if opc.get("injerto") and ag.red.ram is None and todo and k > 0 and G[k]["nombre"] != n1 and n1 in fotos:
                    r["injerto"] = {x: examinar(injertar(ag, fotos[n1], x), C["desafios"][n1], semilla, opc["examen"], m.ojo, cobro, opc.get("examen_anota", False))
                                    for x in ("accion", "corteza")}
                    if X:       # lo que elige la acción vieja, y lo que responden las ocultas, con la corteza de entonces y con la de ahora
                        v = injertar(injertar(ag, fotos[n1], "accion"), fotos[n1], "corteza")
                        a_, b_ = politica(v, X), politica(injertar(ag, fotos[n1], "accion"), X)
                        n_ = [congelar(q_).red for q_ in (v, ag)]
                        h_ = [np.array([(q_.percibir(x, None), q_.h.copy())[1] for x in X]) for q_ in n_]
                        r["lectura_vieja"] = {"politica": float(0.5 * np.abs(a_ - b_).sum(1).mean()), "actividad": float(np.abs(h_[0] - h_[1]).mean())}
                fotos.setdefault(G[k]["nombre"], foto(ag.red))
                r["sabe"] = {x: examinar(ag, C["desafios"][x], semilla, opc["examen"], m.ojo, cobro, opc.get("examen_anota", False)) for x in vistos}
            if opc.get("fotos") and cond == "default" and f["domina"] and G[k]["nombre"] not in archivo:
                archivo[G[k]["nombre"]] = np.concatenate([visto, *(w.ravel() for w in arreglos(ag.red))]).astype(np.float32)
            if opc.get("politica"):
                pi.append(politica(ag, X))
            fases.append(r)
            if k == len(opc["fases"]) - 1:
                for q in lectura:
                    if any(q["rama"] is z for z in ag.red.ram.R):
                        q["al_cerrar"] = sola(ag, q["rama"], C["desafios"][q["desafio"]], semilla, opc["examen"], m.ojo, cobro, opc.get("examen_anota", False))
            if opc.get("charla"):
                print("  ", cond, semilla, r["nombre"], r["pasos"], r["domina"], round(r["acierto"], 3), "reposo", r["reposo"],
                      "primeros 20:", sum(r["primeros"][:20]), {x: round(v["acierto"], 2) for x, v in r.get("sabe", {}).items()},
                      "E", round(r["E"], 1), round(time.time() - t0), "s", flush=True)
            c0, w0, k = c, w, k + 1
    out = {"guion": nombre, "cond": cond, "semilla": semilla, "pasos": m.t, "fases": fases, "serie": serie,
           "segundos": round(time.time() - t0, 1),
           "codigo": subprocess.run(["git", "-C", str(RAIZ), "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True).stdout.strip()}
    if opc.get("examen"):
        out["sabe_final"] = {x: examinar(ag, C["desafios"][x], semilla, opc["examen"], m.ojo, cobro, opc.get("examen_anota", False))
                             for x in dict.fromkeys(d["nombre"] for d in G)}
    if archivo:
        (SALIDA / "fotos" / nombre).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(SALIDA / "fotos" / nombre / f"s{semilla}.npz", **archivo)
    if ag.red.suf is not None:
        out["cambios"] = ag.red.suf.cambios
    if ag.red.ram is not None:
        q = ag.red.ram
        out["ramas"] = q.historia
        if q.mantiene:
            out["mantenimiento"] = {"borradas": borradas, "medidas": q.medidas}
            out["bytes_hipocampo"] = ag.red.hip.bytes_memoria() if ag.red.hip is not None else 0
        if q.practica is not None:
            out["practica"] = {"oportunidades": q.practica.practicado, "fallos_practicando": q.practica.pagados[0],
                               "fallos_en_sus_turnos": q.practica.pagados[1], "adopta": sum(h[1] == "adopta" for h in q.historia)}
        out["ramas_guardadas"] = {"total": len(q.R), "completas": sum(r.alcanza for r in q.R),
                                  "maximo": max([h[2] for h in q.historia if h[1].startswith("guarda")], default=0),
                                  "veces_que_aprende": sum(h[1] == "aprende" for h in q.historia),
                                  "borradas": sum(h[1] == "borra" for h in q.historia)}
    if ag.red.ram_accion:
        out["lectura"] = [{x: y for x, y in q.items() if x != "rama"} for q in lectura]
    out["sueno"] = {**{x: ag.red.cuenta[x] for x in ("repasos", "pasos_dormido", "alarmas", "sondas", "eventos")}, **ag.red.hip_sin_cobrar}
    if pi:      # cuánto cambió lo que elige, en la zona cambiada y en el resto (distancia de variación total)
        z = np.array([x[D.SITIO_CRUCE:PG.N_SITIOS].any() for x in X])
        tv = lambda a, b, s: float(0.5 * np.abs(a[s] - b[s]).sum(1).mean()) if s.any() else None  # noqa: E731
        out["politica"] = [{"entre": [i, i + 1], "zona": tv(pi[i], pi[i + 1], z), "resto": tv(pi[i], pi[i + 1], ~z)}
                           for i in range(len(pi) - 1)]
    return out


def vivir_nucleo(nombre: str, cond: str, semilla: int, C: dict | None = None) -> dict:
    """La misma vida en Rust (README 4.6), bit a bit. nucleo.SinNucleo si la condición tiene una pieza que no está."""
    from bioelastic.mundo import nucleo
    C = C or criterios()
    opc, t0 = C["guiones"][nombre], time.time()
    archivar = bool(opc.get("fotos")) and cond == "default"
    p = nucleo.pedido_desafios(guion(nombre, semilla, C), len(opc["fases"]), C["desafios"], semilla, cerebro=CONDICIONES[cond],
                               ojo=opc.get("ojo", "comun"), cobro=COBRO.get(cond, 1.0), fotos=archivar,
                               **{k: opc[k] for k in ("examen", "serie", "adelanto", "injerto", "politica", "examen_borradas", "examen_anota") if k in opc})
    r = nucleo.vidas_desafios([p])[0]
    archivo = r.pop("fotos", None)
    if archivo:
        (SALIDA / "fotos" / nombre).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(SALIDA / "fotos" / nombre / f"s{semilla}.npz", **{k: np.array(v, np.float32) for k, v in archivo.items()})
    return {"guion": nombre, "cond": cond, "semilla": semilla, **r, "motor": "rust", "segundos": round(time.time() - t0, 1),
            "codigo": subprocess.run(["git", "-C", str(RAIZ), "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True).stdout.strip()}


def vivir_motor(nombre: str, cond: str, semilla: int, C: dict | None = None) -> dict:
    """Con BIOELASTIC_NUCLEO=1, la vida en Rust; si la condición tiene una pieza que el núcleo no tiene, la referencia."""
    if os.environ.get("BIOELASTIC_NUCLEO") == "1":
        from bioelastic.mundo import nucleo
        try:
            return vivir_nucleo(nombre, cond, semilla, C)
        except nucleo.SinNucleo as e:
            print("   en Python:", e, flush=True)
    return vivir(nombre, cond, semilla, C)


# ---------------------------------------------------------------------- lectura, con la regla 9
CONF = 0.975        # dos miradas


def ic(d, conf: float = CONF) -> list[float]:
    d = np.asarray(d, float)
    if len(d) < 2:
        return [float("-inf"), float("inf")]
    h = float(stats.t.ppf(0.5 + conf / 2, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
    return [float(d.mean() - h), float(d.mean() + h)]


def comparar(a, b, signo: int = 1, techo: bool = False) -> dict:
    """a contra b, pareados. signo 1: más es mejor. gana, daña (10 % o más del valor de b), no daña o duda. techo, para proporciones medidas
    desde el 2026-12-27: también daña si lo que falla, 1 - acierto, crece la mitad o más (README 2.5, regla 9)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = signo * (a - b)
    i, ref = ic(d), abs(float(b.mean()))
    corte = min(0.1 * ref, 0.5 * (1.0 - float(b.mean()))) if techo else 0.1 * ref
    e = ("gana" if i[0] > 0 else "daña" if i[1] < 0 and d.mean() <= -corte else "no daña" if i[0] > -corte else "duda")
    return {"n": len(d), "pieza": float(a.mean()), "default": float(b.mean()), "mejora": float(d.mean()), "ic": i, "estado": e}


def fase(r: dict, nombre: str, cual: int = 0) -> dict | None:
    F = [f for f in r["fases"] if f["nombre"] == nombre]
    return F[cual] if len(F) > cual else None


def hasta_dominar(f: dict, C: dict) -> float:
    """Pasos hasta la racha; el tope si no llegó. El guion puede pisar los pasos que se queda después de dominar (en la quietud, 0): la fase
    lo dice, o en las vidas anteriores a ese campo, la racha misma."""
    d = C["desafios"][f["nombre"]]
    if not f["domina"]:
        return float(d["tope"])
    if "quedarse" not in f and str(d.get("racha")) in f.get("t_racha", {}):
        return float(f["t_racha"][str(d["racha"])])
    return float(f["pasos"] - f.get("quedarse", d.get("quedarse", 0)))
