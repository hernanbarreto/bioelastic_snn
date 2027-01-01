"""Breakout sobre la 0.7.0: ¿qué le falta para llegar sola a lo que le cabe? Diseño: semillas 430000 a 434999, una intervención por vez.

La misma red, enseñada, rompe unos 120 ladrillos por pelota. Sola, unos 10. «Premio» es la pieza en estudio, que el error del premio llegue a las ocultas (premio_ocultas 0.03).
Con ella puesta, cada intervención saca una dificultad. Todas se examinan en el juego de verdad, congeladas y sin ayuda.

  explorar      guía: en una fracción de los pasos de la primera mitad de la vida el acto es el del programa que sabe jugar, y la red aprende de lo que pasa como si fuera suyo.
                Si después, sola, llega mucho más alto, le faltaba encontrar la jugada
  mérito        el pago llega al devolver la pelota y no cuando rompe el ladrillo, unos cinco pasos después
  representar   ve además en qué columna va a caer la pelota
  necesidad     la energía no baja de 0: la deuda de los primeros miles de pasos cambia el premio y el azar
  sostener      nace enseñada, ocultas y elección. Si vivir la baja, lo que falla no es encontrar la jugada sino cómo aprende cuando ya la tiene
  tamaño        más unidades o más capas, pagando lo suyo o al precio de la red chica

    python experiments/diag_breakout07.py correr condición,... desde hasta [pasos] | ensenar desde hasta | leer [pasos]
"""
from __future__ import annotations

import collections
import json
import sys
import time

import diag_breakout_por_que as P          # fija el entorno antes de importar NumPy  # noqa: I001
import numpy as np

BK, XE, nucleo = P.BK, P.XE, P.nucleo
SAL = P.RAIZ / "results" / "diag" / "breakout07"
PR = {"premio_ocultas": 0.03}
T0 = 300_000


def tam(*n):
    return {"ocultas": tuple(n)}


# condición: (cerebro, mundo, opciones)
C = {
    "base": ({}, {}, {}), "premio": (PR, {}, {}),
    "premio, guía mitad": (PR, {}, {"guia": 0.5}), "premio, guía entera": (PR, {}, {"guia": 1.0}), "base, guía mitad": ({}, {}, {"guia": 0.5}),
    "premio, paga al golpe": (PR, {"pago_golpe": 0.05, "pago_ladrillo": 0.0}, {}), "premio, ve la caída": (PR, {"ve_caida": True}, {"ve": True}), "base, ve la caída": ({}, {"ve_caida": True}, {"ve": True}),
    "premio, sin deuda": (PR, {"piso": 0.0}, {}), "base, sin deuda": ({}, {"piso": 0.0}, {}),
    "nace enseñada": ({}, {}, {"nace": True}), "premio, nace enseñada": (PR, {}, {"nace": True}), "premio, ocultas enseñadas": (PR, {}, {"nace": "ocultas"}), "base, ocultas enseñadas": ({}, {}, {"nace": "ocultas"}),
    # lo que enseñado se pierde al vivir lo borra el error de anticipar en las ocultas: cuánto le llega, de 1 (hoy) a 0
    "premio, solo premio": ({**PR, "anticipa_ocultas": 0.0}, {}, {}), "premio x10, solo premio": ({"premio_ocultas": 0.3, "anticipa_ocultas": 0.0}, {}, {}),
    "premio, anticipa 0.1": ({**PR, "anticipa_ocultas": 0.1}, {}, {}), 
    **{f"{n}, plano": (k, {}, {"plano": 24.0}) for n, k in (("base", {}), ("premio", PR), ("premio, solo premio", {**PR, "anticipa_ocultas": 0.0}))}, "premio, nace enseñada, plano": (PR, {}, {"nace": True, "plano": 24.0}),
    # ocultas enseñadas que no se mueven y elección en cero: si sola llega alto, lo que falta es la representación; si no, aprender a elegir
    "ocultas enseñadas quietas": ({"anticipa_ocultas": 0.0}, {}, {"nace": "ocultas"}), "base, no anticipa": ({"anticipa_ocultas": 0.0}, {}, {}),
    "ocultas enseñadas, solo premio": ({**PR, "anticipa_ocultas": 0.0}, {}, {"nace": "ocultas"}),
    # con esas ocultas quietas, qué frena a la elección: una pieza menos por vez
    **{f"ocultas enseñadas quietas, {n}": ({"anticipa_ocultas": 0.0, **k}, {}, {"nace": "ocultas"}) for n, k in {
        "sin marco": {"marco": 0.0}, "sin averiguar": {"averigua": 0.0}, "sin explorar": {"averigua": 0.0, "explorar": 0.0, "sustento": False}, "sin soltar": {"soltar": 0.0}, "sin rastro": {"rastro": 0.0},
        "elige x3": {"genes": {"eta_actor": 0.06}}, "elige x0.3": {"genes": {"eta_actor": 0.006}}, "valora x3": {"genes": {"eta_critico": 0.06}}}.items()},
    # ¿se conforma? con la reserva llena un ladrillo no da premio; acá el premio es lo que ganó, tenga lo que tenga
    **{f"ocultas enseñadas quietas, {n}": ({"anticipa_ocultas": 0.0, **k}, {}, {"nace": "ocultas", "plano": 24.0}) for n, k in {"plano": {}, "plano, elige x3": {"genes": {"eta_actor": 0.06}}}.items()},
    # el paso de la elección, y con el paso de x3 cómo se reparte el mérito, el azar que queda y si llega enseguida
    "ocultas enseñadas quietas, elige x10": ({"anticipa_ocultas": 0.0, "genes": {"eta_actor": 0.2}}, {}, {"nace": "ocultas"}),
    **{f"ocultas enseñadas quietas, elige x3, {n}": ({"anticipa_ocultas": 0.0, **k, "genes": {"eta_actor": 0.06, **g}}, mu, {"nace": "ocultas"}) for n, k, g, mu in (
        ("lam 0.95", {}, {"lam": 0.95}, {}), ("lam 0.6", {}, {"lam": 0.6}, {}), ("paga al golpe", {}, {}, {"pago_golpe": 0.05, "pago_ladrillo": 0.0}), ("menos azar", {"pulso": 0.2}, {}, {}), ("valora x3", {}, {"eta_critico": 0.06}, {}))},
    # lo mismo, desde cero
    **{f"{b}, {n}": ({**k, "genes": g}, {}, {}) for b, k in (("base", {}), ("premio", PR)) for n, g in (("elige x3", {"eta_actor": 0.06}), ("elige x10", {"eta_actor": 0.2}), ("elige x10, lam 0.95", {"eta_actor": 0.2, "lam": 0.95}), ("lam 0.95", {"lam": 0.95}))},
    # le dicen en cada paso si el acto era el del programa que sabe: como premio, que pasa por el crítico, o como el error con que aprende a elegir.
    # Con las ocultas enseñadas: si así llega, lo que falla es la señal; si no, la regla. Desde cero: lo que esa señal rinde con las ocultas que se forma sola
    **{f"{n}, {q}": (k, {}, {**o, "senal": s}) for n, kb, o in (("ocultas enseñadas quietas", {"anticipa_ocultas": 0.0}, {"nace": "ocultas"}), ("base", {}, {}), ("premio", PR, {}))
       for q, s, k in (("acierto como premio", 1, kb), ("acierto como error", 2, kb), ("acierto como error, lam 0", 2, {**kb, "genes": {"lam": 0.0}}))},
    # sin marco, para que lo que espera el crítico dependa solo de lo que se ve. Hasta dónde mira, y comparar los tres actos con el paso siguiente que calcula el juego:
    # lo mejor que podría dar compararlos con el mapa propio
    **{f"ocultas enseñadas quietas, sin marco, {n}": ({"anticipa_ocultas": 0.0, "marco": 0.0, **k}, {}, {"nace": "ocultas", **o}) for n, k, o in (
        ("mira 10", {"horizonte": 0.0, "genes": {"gamma": 0.9}}, {}), ("mira 5", {"horizonte": 0.0, "genes": {"gamma": 0.8}}, {}), ("mira 33", {"horizonte": 0.0}, {}),
        # el crítico ve además cuánto le sobra para llegar a la pelota; lo que elige, no
        *((f"el crítico ve si llega{n}", k, {"ve_si_llega": True, **o}) for n, k, o in (("", {}, {}), (", elige x10", {"genes": {"eta_actor": 0.2}}, {}), (", compara", {}, {"compara": (10.0, False)}), (", compara y suma", {}, {"compara": (10.0, True)}))),
        *((f"capa propia 64 0.1 0.5, compara{q} desde 100 mil", {}, {"capa": (64, 0.1, 0.5), "compara": (10.0, s), "desde": 100_000}) for q, s in (("", False), (" y suma", True))),
        # el crítico que compara, aparte y repasando: unidades, pasos, horizonte y transiciones por paso
        *((f"aparte mira {g} repasa {k}{q}", {}, {"aparte": (64, 0.1, 0.5, 1 - 1 / g, k), **o}) for g in (10, 33) for k in (1, 8, 32) for q, o in (("", {}), (", compara", {"compara": (10.0, False)}), (", compara y suma", {"compara": (10.0, True)}))),
        # y solo donde los actos difieren más que un umbral, o más que lo que el crítico suele errar
        *((f"aparte mira 10 repasa 1, compara{q} si difieren {u}", {}, {"aparte": (64, 0.1, 0.5, 0.9, 1), "compara": (10.0, s), "si": v}) for q, s in (("", False), (" y suma", True)) for u, v in (("0.3", 0.3), ("0.2", 0.2), ("más que su duda", -1.0), ("dos dudas", -2.0))),
        ("compara y suma desde 100 mil", {}, {"compara": (10.0, True), "desde": 100_000}),
        # el crítico con una capa propia que aprende en línea de su propio error: unidades, y el paso de su lectura y de sus ocultas
        *((f"capa propia {n} {a} {b}{q}", {}, {"capa": (n, a, b), **o}) for n in (32, 64, 256) for a in (0.02, 0.1) for b in (0.1, 0.5, 2.0) for q, o in (("", {}), (", compara", {"compara": (10.0, False)}), (", compara y suma", {"compara": (10.0, True)}))),
        ("compara", {}, {"compara": (10.0, False)}), ("compara y suma", {}, {"compara": (10.0, True)}),
        ("mira 10, compara", {"horizonte": 0.0, "genes": {"gamma": 0.9}}, {"compara": (10.0, False)}), ("mira 10, compara y suma", {"horizonte": 0.0, "genes": {"gamma": 0.9}}, {"compara": (10.0, True)}),
        ("mira 10, elige x3", {"horizonte": 0.0, "genes": {"gamma": 0.9, "eta_actor": 0.06}}, {}), ("elige x10", {"genes": {"eta_actor": 0.2}}, {}), ("mira 10, elige x10", {"horizonte": 0.0, "genes": {"gamma": 0.9, "eta_actor": 0.2}}, {}))},
    "nace enseñada, sin marco": ({"marco": 0.0}, {}, {"nace": True}), "premio, sin marco": ({**PR, "marco": 0.0}, {}, {}),
    **{f"premio, {'-'.join(map(str, n))}{b}": ({**PR, **tam(*n)}, {}, {"barato": bool(b)}) for n in ((64, 64), (128, 128), (32, 32, 32), (64, 64, 64), (128, 128, 128)) for b in ("", ", mismo precio")},
    **{f"base, {'-'.join(map(str, n))}, mismo precio": (tam(*n), {}, {"barato": True}) for n in ((128, 128), (64, 64, 64))},
}


def ensenada(s: int) -> dict:
    """Dos ocultas de 32 y la elección, enseñadas por el programa; la salida sin sesgo, para que la elección de la red la pueda copiar entera."""
    f = SAL / "ensenada" / f"s{s}.json"
    if not f.exists():
        net, m, p, a = XE.RedTasas([BK.N_SENTIDOS, 32, 32, 3], "h3c", 0.1, 20_000 + s, salida="logodds", modos_eps=0.3, retro=0.0), P.mundo(s), BK.AgentePlanificadorVector(), -1
        o = m.observar()
        for _ in range(T0):
            a = int(net.train_batch(BK.codificar(o, a).astype(np.float32)[None], np.array([p.paso(o)]))[0])
            net.b[3][...] = 0.0
            o = m.paso(a)
        r = {"W": [net.W[i].ravel().tolist() for i in (1, 2, 3)], "b": [net.b[i].tolist() for i in (1, 2)], "juega": P.juega(net, lambda v: v, s + 500, 30_000)}
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(r))
        print("enseñada", s, r["juega"], flush=True)
    return json.loads(f.read_text())


def vida(c: str, s: int, T: int, decisiones=None) -> dict:
    k, mundo, op = C[c]
    k, X = dict(k), 30_000
    de_verdad = BK.ConfigBreakout(ve_caida=bool(op.get("ve")))
    if op.get("barato"):
        f = 64 / sum(k["ocultas"])
        k["precios"] = (de_verdad.basal, de_verdad.por_spike * f, de_verdad.por_sinapsis * f * f)
        mundo = {**mundo, "por_spike": k["precios"][1], "por_sinapsis": k["precios"][2]}
        de_verdad = BK.ConfigBreakout(por_spike=k["precios"][1], por_sinapsis=k["precios"][2])
    p = nucleo.pedido("breakout", s, T, cerebro=k, cfg=BK.ConfigBreakout(**mundo), examen=X, serie=10_000)
    p["examen_mundo"] = {"tipo": "breakout", "cfg": {q: getattr(de_verdad, q) for q in p["mundo"]["cfg"]}}
    if op.get("plano"):                      # el premio no depende de cuánta reserva hay: la reserva no se llena nunca
        p["plano"] = op["plano"]
        p["mundo"]["cfg"]["E_max"] = 1.0e9
    if decisiones:
        p["decisiones"], p["entradas"] = list(decisiones), True
    if op.get("compara"):
        p["compara"], p["compara_desde"] = list(op["compara"]), op.get("desde", 0)
        p["compara_si"] = op.get("si", 0.0)
    if op.get("aparte"):
        p["aparte"] = list(op["aparte"])
    if op.get("capa"):
        p["capa_critico"] = list(op["capa"])
    if op.get("ve_si_llega"):
        p["ve_si_llega"] = True
    if op.get("senal"):
        p["senal"] = op["senal"]
    if "guia" in op:
        p["guia"] = [T // 2, op["guia"]]
    if op.get("nace"):
        e = ensenada(430_000 + s % 4)
        p["ocultas_dadas"] = [[w, b] for w, b in zip(e["W"][:2], e["b"])]
        if op["nace"] is True:
            nf = 3 * (BK.N_SENTIDOS + 2 + 64 + (0 if k.get("marco") == 0.0 else 3))
            W = np.zeros((3, nf // 3))
            i = BK.N_SENTIDOS + 2 + 32
            W[:, i:i + 32] = 4.0 * np.array(e["W"][2]).reshape(3, 32)
            p["actor_dado"] = W.ravel().tolist()
    r = nucleo.vidas([p])[0]
    m = lambda E: float(np.mean([e[2] for e in E])) if E else float("nan")  # noqa: E731
    por = lambda x: sum(e[2] for e in x["episodios"]) / max(1, len(x["episodios"]))  # noqa: E731
    # la curva: ladrillos por episodio en cada décimo de la vida; perdidas por cada mil pasos, que no se dispara con unas pocas partidas largas
    return {"vida": m([e for e in r["episodios"] if e[1] > 0.8 * T]), **{q: por(r["examen"][q]) for q in ("mejor", "azar")}, "desvio": r["desvio"],
            "perdidas_mil": 1000 * len(r["examen"]["mejor"]["episodios"]) / X, "curva": [m([e for e in r["episodios"] if i * T / 10 < e[1] <= (i + 1) * T / 10]) for i in range(10)],
            "E": r["E_final"], "sin_energia": r["t_sin_energia"], "E_curva": [v[2] for v in r["serie"]], **({q: r[q] for q in ("decisiones", "entradas")} if decisiones else {})}


def ruta(c: str, T: int):
    return SAL / f"{T // 1000}k" / c.replace(", ", "_").replace(" ", "-")


def leer(T: int = T0) -> None:
    V = {c: {int(f.stem[1:]): json.loads(f.read_text()) for f in ruta(c, T).glob("s*.json")} for c in C}
    for c, R in V.items():
        if R:
            q = lambda k: np.array([r[k] for r in R.values()], float)  # noqa: B023, E731
            ref = V["premio" if c.startswith("premio") and c != "premio" else "base"]
            S = sorted(set(R) & set(ref))
            d = np.array([np.log(R[s]["mejor"] + 1) - np.log(ref[s]["mejor"] + 1) for s in S])
            print(f"  {c:34s} n{len(R):3d} | viviendo {q('vida').mean():6.1f} | con azar {q('azar').mean():6.1f} | lo mejor {q('mejor').mean():6.1f}, mediana {np.median(q('mejor')):6.1f} | pierde por mil {q('perdidas_mil').mean():5.2f} | se desvía {q('desvio').mean():.3f}"
                  + (f" | lo mejor, veces {np.exp(d.mean()):.2f} [{np.exp(d.mean() - 2.1 * d.std(ddof=1) / len(d) ** .5):.2f}, {np.exp(d.mean() + 2.1 * d.std(ddof=1) / len(d) ** .5):.2f}]" if len(S) > 3 and ref is not R else "")
                  + f" | curva {' '.join(f'{x:.0f}' for x in np.nanmean([r['curva'] for r in R.values()], 0))}")


def confirma() -> None:
    """premio07_criterios.json: una lectura, con las 60 parejas."""
    S = range(*json.loads((P.RAIZ / "experiments" / "premio07_criterios.json").read_text())["semillas"])
    A, B = ({s: json.loads(f.read_text()) for s in S if (f := ruta(c, T0) / f"s{s}.json").exists()} for c in ("base", "premio"))
    if min(len(A), len(B)) < len(S):
        raise SystemExit(f"faltan {len(S) - len(A)} y {len(S) - len(B)}: no se lee")
    gana = []
    for k, n in (("vida", "viviendo"), ("mejor", "lo mejor"), ("azar", "con azar"), ("perdidas_mil", "pierde por mil"), ("desvio", "se desvía")):
        a, b = (np.array([X[s][k] for s in S]) for X in (A, B))
        q = (b - a)[np.random.default_rng(0).integers(len(a), size=(20_000, len(a)))].mean(1)
        lo, hi = np.percentile(q, (1.25, 98.75))
        gana += [lo > 0] if n in ("viviendo", "lo mejor") else []
        print(f"{n:15s} {a.mean():.3f} → {b.mean():.3f}  {(b - a).mean():+.3f} [{lo:+.3f}, {hi:+.3f}]  medianas {np.median(a):.2f} → {np.median(b):.2f}")
    print("GANA" if all(gana) else "NO GANA")


if __name__ == "__main__":
    if sys.argv[1] == "leer":
        leer(*map(int, sys.argv[2:3]))
    elif sys.argv[1] == "confirma":
        confirma()
    elif False:
        leer(*map(int, sys.argv[2:3]))
    elif sys.argv[1] == "ensenar":
        for s in range(*map(int, sys.argv[2:4])):
            ensenada(s)
    else:
        a, b, *resto = map(int, sys.argv[3:])
        T, cs = resto[0] if resto else T0, sys.argv[2].split(";")
        for s in range(a, b):                      # por semilla: siempre hay pares para mirar
            for c in cs:
                f = ruta(c, T) / f"s{s}.json"
                if f.exists():
                    continue
                t0 = time.time()
                r = vida(c, s, T)
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps(r))
                print(c, s, {q: round(r[q], 2) for q in ("vida", "azar", "mejor", "desvio", "perdidas_mil", "E")}, f"{time.time() - t0:.0f} s", flush=True)
