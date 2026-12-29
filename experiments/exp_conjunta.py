"""La red conjunta sobre la 0.5.0: el premio por el resultado, el horizonte aprendido, el repaso hacia atrás y el azar que baja, y la misma sin cada una.
Criterios: experiments/conjunta_criterios.json.

    python experiments/exp_conjunta.py piloto [mundo,...] | diseno | confirma | leer piloto|diseno|confirma | verificar

Una vida por archivo, en results/conjunta/<etapa>/<mundo>/<brazo>/s<semilla>.json; retoma.
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import con_nucleo  # noqa: E402

if __name__ == "__main__":
    con_nucleo.preparar_entorno()

import exp_entera as XE  # noqa: E402
import exp_logro as L  # noqa: E402
import numpy as np  # noqa: E402

N, X = L.N, L.XD
C = json.loads((N.RAIZ / "experiments" / "conjunta_criterios.json").read_text())
SAL = N.RAIZ / "results" / "conjunta"
GUION = {"secuencia": "secuencia", "calle": "calle", "quietud": "quietud", "quietud_carro": "quietud_carro", **{f: f for f in ("familia", "familia_muda", "familia_espejo")}}
COMO = {"secuencia": "desafios"}                       # con qué nombre lo mide exp_logro


def brazo(b: str) -> dict:
    """v05 es el default 0.5.0 escrito entero (da las mismas vidas que sin argumentos); default, el vigente. Los demás van sobre él con separa (enmienda 2)."""
    if b in ("v05", "separa"):
        return dict(X.CONDICIONES["v05" if b == "v05" else "v05_sep"])
    if b == "default":
        return {}
    if b == "azar":                                   # escalón 2: el azar que baja, y con necesidad no, sobre la 0.6.0
        return {"pulso": 0.2, "pulso_por": "rama_nec"}
    if b in ("hr", "h", "r"):                         # escalón 1: horizonte y repaso, o uno solo
        return {**X.CONDICIONES["v05_sep"], **(C["piezas"]["horizonte"] if "h" in b else {}), **(C["piezas"]["repaso"] if "r" in b else {})}
    if b.startswith("cand"):                          # enmienda 4: sin el premio, y el azar no baja con necesidad
        fuera = b.removeprefix("cand").removeprefix("_sin_")
        q = {"horizonte": C["piezas"]["horizonte"], "repaso": C["piezas"]["repaso"], "azar": {"pulso": 0.2, "pulso_por": "rama_nec"}}
        if fuera and fuera not in q:
            raise ValueError(b)
        return {**X.CONDICIONES["v05_sep"], **{k: v for n, p in q.items() if n != fuera for k, v in p.items()}}
    fuera = b.removeprefix("sin_") if b != "todo" else None
    if fuera and fuera not in C["piezas"]:
        raise ValueError(b)
    return {**X.CONDICIONES["v05_sep"], **{k: v for n, p in C["piezas"].items() if n != fuera for k, v in p.items()}}


def guiones(m: str) -> dict:
    return XE.criterios(m)[1] if m in XE.E["guiones"] else X.criterios()


def vida_juego(m: str, k: dict, s: int) -> dict:
    """La vida y, al final, lo que sabe congelada, en una sola corrida."""
    from dataclasses import replace

    from bioelastic.mundo import nucleo
    from bioelastic.mundo.montana import ConfigMontana
    from bioelastic.mundo.pong import ConfigPong
    base, T, cfg = m.removesuffix("_lenta"), L.JUEGOS[m.removesuffix("_lenta")][0], None
    if m == "pong":
        cfg = replace(ConfigPong(), evolucion_desde=50_000)
    if m == "montana_lenta":
        cfg, T = ConfigMontana(lentitud=4), 4 * T
    r = nucleo.vida(base, s, T, cerebro=k, cfg=cfg, examen=L.EXAMEN[base] * (4 if m == "montana_lenta" else 1))
    if m == "pong":
        ev = [e for e in r["eventos"] if e[0] <= 50_000]                 # sostener se mide con la dificultad fija; el nivel, después
        out = {**L.dominio([e[1] == 1 for e in ev], [e[0] for e in ev], 50_000, L.JUEGOS[m][1]), "nivel": float(r["nivel_final"])}
    else:
        out = {**L.dominio(L.aciertos(base, r, r["cfg"]), [e[1] for e in r["episodios"]], T, L.JUEGOS[base][1]), "retorno": float(np.mean([e[2] for e in r["episodios"][-100:]]))}
    for x, nombre in (("mejor", "sabe"), ("azar", "sabe_azar")):
        A = L.aciertos(base, r["examen"][x], r["cfg"])
        out[nombre] = float(np.mean(A)) if A else 0.0
    return {**out, "gasto": N.P_SPK * r["spikes_por_paso"] + N.P_SYN * r["sinapsis_por_paso"], "E": float(r["E_final"])}


def vida(m: str, b: str, s: int) -> dict:
    k = X.con_cuerpo(brazo(b), m)
    if m == "w4":
        x = N.medidas("w4", N.vida_w4(k, s))
        t = float(x["vida"])
        muere = {"muere": float(t < 30_000), "muere_temprano": float(t < 10_000), "muere_al_destete": float(4_000 < t <= 5_000)}
        return {q: x[q] for q in ("vida", "anticipacion", "reglas_nuevas")} | {"gasto": -x["gasto"]} | (muere if b.startswith("cand") or s >= 92_000 else {})
    if m not in GUION:
        return vida_juego(m, k, s)
    K, nombre = guiones(m), f"conjunta_{b}"
    X.CONDICIONES[nombre] = k
    r = X.vivir_motor(GUION[m], nombre, s, K)
    if not m.startswith("familia"):
        return L.medir_desafios(COMO.get(m, m), r)
    d = [float(X.hasta_dominar(f, K)) for f in r["fases"]]
    return {"domina": sum(d), "tercero": d[2], "llega": float(all(f["domina"] for f in r["fases"])), "final": float(np.mean([v["acierto"] for v in r["sabe_final"].values()])),
            "gasto": sum(f["energia_aprender"] for f in r["fases"]) / r["pasos"]}


def correr(etapa: str, mundos: dict, brazos) -> None:
    for m, (a, b) in mundos.items():
        for s in range(a, b):
            for x in C["confirmacion"]["solo"].get(m, brazos) if etapa == "confirma" else brazos:
                f = SAL / etapa / m / x / f"s{s}.json"
                if not f.exists():
                    t = time.time()
                    N.XF._guardar(f, vida(m, x, s))
                    print(etapa, m, x, s, f"{time.time() - t:.1f}s", flush=True)


def del_piloto(solo=()) -> dict:
    P = C["piloto"]
    a, b = P["semillas"]
    return {m: (a, a + P["menos_vidas"].get(m, b - a)) for m in P["mundos"] if not solo or m in solo}


def leer(etapa: str, mundos: dict, brazos=(), con: str = "todo") -> dict:
    """Cada medida: la media de los brazos, todo contra la 0.5.0, y todo contra todo menos cada pieza (positivo: con la pieza hay más)."""
    out = {}
    for m, (a, b) in mundos.items():
        V = {x: {int(f.stem[1:]): json.loads(f.read_text()) for f in (SAL / etapa / m / x).glob("s*.json")} for x in (C["confirmacion"]["solo"].get(m) if etapa == "confirma" else None) or brazos or C["brazos"]}
        S = sorted(set.intersection(*(set(v) for v in V.values())))
        if len(S) < b - a:
            print(f"\n== {m}: {len(S)} de {b - a}, sin leer")
            continue
        o = out[m] = {"n": len(S), "media": {x: {q: float(np.mean([V[x][s][q] for s in S])) for q in V[x][S[0]]} for x in V}}
        print(f"\n== {m}, {len(S)} vidas por brazo")
        for q in V[con][S[0]]:
            print(f"   {q:14s}", "  ".join(f"{x} {o['media'][x][q]:.4g}" for x in V))
        if "domina" in V[con][S[0]]:
            print("   domina, décimo peor", "  ".join(f"{x} {np.percentile([V[x][s]['domina'] for s in S], 90):.0f}" for x in V), "| no dominan", "  ".join(f"{x} {sum(V[x][s]['llega'] < 1 for s in S)}" for x in V))
        for x in V:
            if x != con:
                o[f"{con} - {x}"] = {q: {"dif": float((d := np.array([V[con][s][q] - V[x][s][q] for s in S])).mean()), "ic": N.XV.ic(d, C["confianza"])} for q in V[con][S[0]]}
                print(f"   {con} - {x}: " + " · ".join(f"{q} {j['dif']:+.3g} [{j['ic'][0]:+.3g}, {j['ic'][1]:+.3g}]{'*' if j['ic'][0] * j['ic'][1] > 0 else ''}" for q, j in o[f"{con} - {x}"].items()))
    N.XF._guardar(SAL / f"informe_{etapa}.json", out)
    return out


def verificar() -> None:
    """El núcleo contra Python con las cuatro piezas, bit a bit: W4 10 000 pasos, y la calle y la secuencia con topes cortos."""
    from verificar_nucleo_necesaria import diferencias
    D = X.criterios()
    for x in D["desafios"].values():
        if "tope" in x:
            x.update(tope=5000, quedarse=1000)
    for g in ("calle", "secuencia"):
        D["guiones"][g]["examen"] = 500
    X.CONDICIONES["_ver"] = brazo("cand")
    for m in ("w4", "calle", "secuencia"):
        r = []
        for motor in "01":
            os.environ["BIOELASTIC_NUCLEO"] = motor
            v = N.vida_w4(X.con_cuerpo(brazo("cand"), "w4"), 90100, 10_000) if m == "w4" else X.vivir_motor(m, "_ver", 90100, D)
            r.append(json.loads(json.dumps(v, default=float)))
        d = [x for x in diferencias(*r) if "pasos_por_segundo" not in x]
        print(m, "igual" if not d else d[:6], flush=True)


if __name__ == "__main__":
    q = sys.argv[1]
    if q == "piloto":
        correr("piloto", del_piloto(sys.argv[2].split(",") if len(sys.argv) > 2 else ()), C["brazos"])
        leer("piloto", del_piloto())
    elif q == "diseno" or sys.argv[1:3] == ["leer", "diseno"]:
        D = C["enmienda_1"]["diseno"]
        M = {m: (D["semillas"][0], D["semillas"][0] + n) for m, n in D["mundos"].items()}
        if q == "diseno":
            correr("diseno", M, D["brazos"])
        leer("diseno", M, D["brazos"])
    elif q == "confirma" or sys.argv[1:3] == ["leer", "confirma"]:
        M = {m: tuple(v) for m, v in C["confirmacion"]["mundos"].items()}
        if q == "confirma":
            for m, v in M.items():
                correr("confirma", {m: v}, C["confirmacion"]["brazos"])
        leer("confirma", M, C["confirmacion"]["brazos"])
    elif q == "escalon1" or sys.argv[1:3] == ["leer", "escalon1"]:       # escalon1 w4|mundo,... [desde hasta]: dos procesos se reparten las semillas
        E = C["escalones"]["escalon_1"]
        resto = sys.argv[2 if q == "escalon1" else 3:]
        for m in resto[0].split(","):
            B, v = (E["brazos"], E["w4"]["semillas"]) if m == "w4" else (E["si_pasa"]["brazos"], E["si_pasa"]["mundos"][m])
            if q == "escalon1":
                correr("escalon1", {m: tuple(int(x) for x in resto[1:3]) or tuple(v)}, B)
            else:
                leer("escalon1", {m: tuple(v)}, B, "hr")
    elif q == "escalon2" or sys.argv[1:3] == ["leer", "escalon2"]:       # igual que escalon1
        E = C["escalones"]["escalon_2b"]
        resto = sys.argv[2 if q == "escalon2" else 3:]
        for m in resto[0].split(","):
            v = E["w4"]["semillas"] if m == "w4" else E["si_pasa"]["mundos"][m]
            if q == "escalon2":
                correr("escalon2", {m: tuple(int(x) for x in resto[1:3]) or tuple(v)}, ("default", "azar"))
            else:
                leer("escalon2", {m: tuple(v)}, ("default", "azar"), "azar")
    elif q == "riesgo" or sys.argv[1:3] == ["leer", "riesgo"]:
        M, B = {m: tuple(v) for m, v in C["enmienda_4"]["mundos"].items()}, C["enmienda_4"]["brazos"]
        solo = sys.argv[-1].split(",") if sys.argv[-1] not in ("riesgo",) else list(M)
        M = {m: v for m, v in M.items() if m in solo}
        if q == "riesgo":
            for m, v in M.items():
                correr("riesgo", {m: v}, B)
        leer("riesgo", M, B, "cand")
    elif q == "leer":
        leer(sys.argv[2], del_piloto())
    else:
        verificar()
