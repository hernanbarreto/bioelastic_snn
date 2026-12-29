"""El resultado del propio desafío como premio (README 6.38; bioelastic/mundo/senales.py, Logro). Criterios: experiments/logro_criterios.json.

    python experiments/exp_logro.py piloto | elegir | etapa1 | examen | informe [etapa1] | verificar

Una vida por archivo, en results/logro/<etapa>/<mundo>/<brazo>/; guarda solo lo que se mide, y retoma. Brazos: <base>_g97 o _g99, y con la pieza
<base>_g97_<forma><peso>; base: v04 o red (la reducida).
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

import exp_desafios as XD  # noqa: E402
import exp_necesaria as N  # noqa: E402
import numpy as np  # noqa: E402

K = json.loads((N.RAIZ / "experiments" / "logro_criterios.json").read_text())
SAL = N.RAIZ / "results" / "logro"
V04 = dict(explorar=1000.0, silencio=True, sustento=True, retro=0.0, eta=0.1)
BASES = {"v04": V04, "red": dict(V04, sin=("modo", "rafaga", "reactivacion"))}
GUION = {"desafios": "secuencia", "calle": "calle", "quietud": "quietud", "quietud_carro": "quietud_carro"}
JUEGOS = {"carro": (50_000, 10), "montana": (100_000, 10), "acrobot": (200_000, 10), "atrapar": (50_000, 40), "pong": (150_000, 60)}


def cerebro(brazo: str) -> dict:
    base, g, *forma = brazo.split("_")
    k = dict(BASES[base], genes={"gamma": {"g97": 0.97, "g99": 0.99}[g]})
    if forma:
        f, w = forma[0].rstrip("0123456789."), float(forma[0].lstrip("abcdefghijklmnopqrstuvwxyz"))
        k["logro"] = {"piso": dict(piso=w), "contra": dict(contra=w), "ambas": dict(piso=w, contra=w)}[f]
    return k


# ---------------------------------------------------------------------- lo que se mide
def dominio(aciertos, t, T: int, racha: int) -> dict:
    """aciertos: 1 o 0 por intento, en orden; t: el paso en que terminó cada uno."""
    a, t = np.asarray(aciertos, int), np.asarray(t, float)
    c, k = 0, None
    for i, x in enumerate(a):
        c = c + 1 if x else 0
        if c == racha:
            k = i
            break
    fin = a[t > 0.8 * T]
    return {"domina": float(T if k is None else t[k]), "llega": float(k is not None), "falla_despues": float(1 - a[k + 1:].mean()) if k is not None and k + 1 < len(a) else 1.0,
            "sostiene": float(k is not None and len(fin) > 0 and bool(fin.all())), "acierto_final": float(fin.mean()) if len(fin) else 0.0}


def vida_juego(m: str, k: dict, s: int, pasos: int | None = None) -> dict:
    from bioelastic.mundo import nucleo
    T, racha = JUEGOS[m]
    T = pasos or T
    if m == "pong":
        from dataclasses import replace

        from bioelastic.mundo.pong import ConfigPong
        cfg = replace(ConfigPong(), evolucion_desde=50_000)
        r = nucleo.vida(m, s, T, cerebro=k, cfg=cfg)
        ev = [e for e in r["eventos"] if e[0] <= 50_000]                 # sostener se mide con la dificultad fija; el nivel, después
        out = {**dominio([e[1] for e in ev], [e[0] for e in ev], 50_000, racha), "nivel": float(r["nivel_final"])}
    else:
        r = nucleo.vida(m, s, T, cerebro=k)
        E = r["episodios"]
        limite = r["cfg"].get("limite")
        ok = {"carro": lambda e: not e[4] and e[3] >= limite, "montana": lambda e: e[4], "acrobot": lambda e: e[4], "atrapar": lambda e: e[2] > 0}[m]
        out = {**dominio([bool(ok(e)) for e in E], [e[1] for e in E], T, racha), "retorno": float(np.mean([e[2] for e in E[-100:]]))}
    return {**out, "gasto": N.P_SPK * r["spikes_por_paso"] + N.P_SYN * r["sinapsis_por_paso"], "E": float(r["E_final"])}


EXAMEN = {"carro": 10_000, "montana": 4_000, "acrobot": 5_000, "atrapar": 2_000, "pong": 8_000}


def aciertos(m: str, r: dict, cfg: dict) -> list[bool]:
    """Los intentos de un tramo, en orden: el acierto de `medidas` de los criterios."""
    if m == "pong":
        return [e[1] == 1 for e in r["eventos"]]
    ok = {"carro": lambda e: not e[4] and e[3] >= cfg["limite"], "montana": lambda e: e[4], "acrobot": lambda e: e[4], "atrapar": lambda e: e[2] > 0}[m]
    return [bool(ok(e)) for e in r["episodios"]]


def vida_examen(m: str, k: dict, s: int) -> dict:
    """La misma vida de la etapa 1, y al final lo que sabe: congelada, con el azar de siempre y eligiendo lo mejor. Separa lo que aprendió de lo
    que el azar de la elección tapa."""
    from bioelastic.mundo import nucleo
    cfg = None
    if m == "pong":
        from dataclasses import replace

        from bioelastic.mundo.pong import ConfigPong
        cfg = replace(ConfigPong(), evolucion_desde=50_000)
    r = nucleo.vida(m, s, JUEGOS[m][0], cerebro=k, cfg=cfg, examen=EXAMEN[m])
    out = {}
    for x, e in r["examen"].items():
        A = aciertos(m, e, r["cfg"])
        out[x], out[f"{x}_perfecta"] = float(np.mean(A)) if A else 0.0, float(bool(A) and all(A))
    return out


def medir_desafios(m: str, r: dict) -> dict:
    C, F = XD.criterios(), r["fases"]
    hasta = lambda f: float(XD.hasta_dominar(f, C))  # noqa: E731
    gasto = sum(f["energia_aprender"] for f in F) / r["pasos"]
    if m == "desafios":
        V = F[5:]
        return {"domina": sum(hasta(f) for f in F[:5]), "llega": float(all(f["domina"] for f in F[:5])), "carro": hasta(F[0]), "bajo": hasta(F[1]), "alto": hasta(F[2]),
                "visitas": float(np.mean([np.mean([f["acierto"] for f in V if f["nombre"] == x]) for x in ("carro", "bajo", "alto")])),
                "sostiene": float(all(f["acierto"] == 1.0 for f in V)), "sin_fallar": float(np.mean([f["acierto"] == 1.0 for f in V])),
                "final": float(np.mean([v["acierto"] for v in r["sabe_final"].values()])), "gasto": gasto}
    if m == "calle":
        return {"domina": hasta(F[1]), "llega": float(F[1]["domina"]), "volver": hasta(F[2]), "primeros": float(np.mean(F[2]["primeros"])), "gasto": gasto}
    q = [x for x in r["serie"] if x["fase"] == 1]
    q = q[len(q) // 2:]
    return {"domina": hasta(F[0]), "llega": float(F[0]["domina"]), "sostiene": float(sum(x["fallos"] for x in q) == 0), "fallos": float(np.mean([x["fallos"] for x in q])),
            "acierto": float(F[1]["acierto"]), "gasto": float(np.mean([x["energia_aprender"] for x in q])), "cambio_decide": float(np.mean([x["cambio_decide"] for x in q]))}


def vida(m: str, brazo: str, s: int) -> dict:
    if m in JUEGOS:
        return vida_juego(m, cerebro(brazo), s)
    if m in GUION:
        nombre = f"logro_{brazo}"
        XD.CONDICIONES[nombre] = cerebro(brazo)
        return medir_desafios(m, XD.vivir_motor(GUION[m], nombre, s))
    r = N.vida_w4(cerebro(brazo), s)
    x = N.medidas("w4", r)
    return {"vida": x["vida"], "anticipacion": x["anticipacion"], "reglas_nuevas": x["reglas_nuevas"], "gasto": -x["gasto"]}


def correr(etapa: str, mundos: dict, brazos) -> None:
    for m, (a, b) in mundos.items():
        for s in range(a, b):
            for br in brazos:
                f = SAL / etapa / m / br / f"s{s}.json"
                if not f.exists():
                    t = time.time()
                    N.XF._guardar(f, vida(m, br, s))
                    print(etapa, m, br, s, f"{time.time() - t:.1f}s", flush=True)


def leer(etapa: str, m: str, brazo: str) -> dict:
    return {int(f.stem[1:]): json.loads(f.read_text()) for f in (SAL / etapa / m / brazo).glob("s*.json")}


FORMAS = ("piso", "contra", "ambas")


def brazos_piloto() -> list[str]:
    return [f"v04_{g}{x}" for g in ("g97", "g99") for x in ("", *(f"_{f}{w}" for f in FORMAS for w in K["piloto"]["pesos"]))]


def elegir() -> dict:
    """El peso de cada forma y horizonte, con la regla preinscripta."""
    P, out = K["piloto"], {}
    media = lambda m, b, x: float(np.mean([v[x] for v in leer("piloto", m, b).values()]))  # noqa: E731
    for g in ("g97", "g99"):
        for b in [b for b in brazos_piloto() if b.startswith(f"v04_{g}")]:
            r = [media(m, b, "domina") / media(m, f"v04_{g}", "domina") for m in P["mundos"]]
            q = [media(m, b, "sostiene") for m in P["mundos"]]
            out[b] = {"razon": float(np.mean(r)), "por_mundo": dict(zip(P["mundos"], np.round(r, 3).tolist())), "sostiene": dict(zip(P["mundos"], np.round(q, 3).tolist())),
                      "domina": {m: round(media(m, b, "domina")) for m in P["mundos"]}}
            print(b, round(out[b]["razon"], 3), out[b]["domina"], "sostiene", out[b]["sostiene"])
    elegidos = {}
    for g in ("g97", "g99"):
        for f in FORMAS:
            c = sorted((f"v04_{g}_{f}{w}" for w in P["pesos"]), key=lambda b: out[b]["razon"])
            if out[c[1]]["razon"] - out[c[0]]["razon"] < 0.02:
                c.sort(key=lambda b: -sum(out[b]["sostiene"].values()))
            elegidos[f"{g}_{f}"] = c[0]
    print("elegidos", elegidos)
    N.XF._guardar(SAL / "piloto.json", {"brazos": out, "elegidos": elegidos})
    return elegidos


def brazos_etapa1() -> list[str]:
    e = json.loads((SAL / "piloto.json").read_text())["elegidos"]
    return ["v04_g97", "v04_g99", *e.values()]


def informe(etapa: str, brazos, mundos: dict, contra=("v04_g97",)) -> dict:
    out = {}
    for m, (a, b) in mundos.items():
        V = {x: v for x in brazos if len(v := leer(etapa, m, x)) >= b - a}
        if len(V) < 2:
            continue
        ss = list(range(a, b))
        print(f"\n== {m}, {len(ss)} vidas por brazo")
        out[m] = {}
        for x in V[next(iter(V))][ss[0]]:
            print(f"   {x:14s}", "  ".join(f"{n.removeprefix('v04_')} {np.mean([V[n][s][x] for s in ss]):.4g}" for n in V))
        for n in V:
            for c in contra:
                if n != c and c in V:
                    out[m][f"{n} - {c}"] = {x: {"dif": float((d := np.array([V[n][s][x] - V[c][s][x] for s in ss])).mean()), "ic": N.XV.ic(d, K["confianza"])} for x in V[n][ss[0]]}
                    print(f"   {n} - {c}: " + " · ".join(f"{x} {j['dif']:+.3g} [{j['ic'][0]:+.3g}, {j['ic'][1]:+.3g}]{'*' if j['ic'][0] * j['ic'][1] > 0 else ''}"
                                                              for x, j in out[m][f"{n} - {c}"].items()))
    N.XF._guardar(SAL / f"informe_{etapa}.json", out)
    return out


def verificar() -> None:
    """El núcleo contra Python con la pieza, bit a bit, donde los tests no llegan: W4, 10 000 pasos, y la calle con topes cortos."""
    from verificar_nucleo_necesaria import diferencias
    D = XD.criterios()
    for x in D["desafios"].values():
        x.update(tope=8000, quedarse=1000)
    D["guiones"]["calle"]["examen"] = 1000
    for br in ("v04_g99_ambas6", "red_g97_ambas2"):
        for m in ("w4", "calle"):
            r = []
            for motor in "01":
                os.environ["BIOELASTIC_NUCLEO"] = motor
                XD.CONDICIONES["_ver"] = cerebro(br)
                v = N.vida_w4(cerebro(br), 90100, 10_000) if m == "w4" else XD.vivir_motor("calle", "_ver", 90100, D)
                r.append(json.loads(json.dumps(v, default=float)))
            d = [x for x in diferencias(*r) if "pasos_por_segundo" not in x]
            print(m, br, "igual" if not d else d[:4], flush=True)


if __name__ == "__main__":
    q = sys.argv[1]
    if q == "piloto":
        correr("piloto", {m: K["piloto"]["semillas"] for m in K["piloto"]["mundos"]}, brazos_piloto())
        elegir()
    elif q == "elegir":
        elegir()
    elif q == "etapa1":
        correr("etapa1", K["etapa_1"]["mundos"], brazos_etapa1())
        informe("etapa1", brazos_etapa1(), K["etapa_1"]["mundos"], ("v04_g97", "v04_g99"))
    elif q == "examen":
        E = {m: K["etapa_1"]["mundos"][m] for m in (sys.argv[2:] or ("carro", "montana", "pong"))}
        de = {m: brazos_etapa1() if m == "carro" else [x for x in brazos_etapa1() if x.endswith(("g97", "g99", "contra2"))] for m in E}      # enmienda 3
        for m, (a, b) in E.items():
            for s in range(a, b):
                for br in de[m]:
                    f = SAL / "examen" / m / br / f"s{s}.json"
                    if not f.exists():
                        N.XF._guardar(f, vida_examen(m, cerebro(br), s))
        informe("examen", brazos_etapa1(), E, ("v04_g97", "v04_g99"))
    elif q == "verificar":
        verificar()
    else:
        informe("etapa1", brazos_etapa1(), K["etapa_1"]["mundos"], ("v04_g97", "v04_g99"))
