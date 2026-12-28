"""Qué funciones del default son necesarias: se saca cada una y se mide qué se pierde (README 6.38; regla 11 de 2.5).

    python experiments/exp_necesaria.py potencia                    # probabilidad de demostrar que no se pierde nada, por medida
    python experiments/exp_necesaria.py costo                       # horas de CPU por tanda
    python experiments/exp_necesaria.py piloto [--tandas 1,2,3]
    python experiments/exp_necesaria.py medir COND[,COND] [--mirada corta|entera|ampliada] [--mundos w4,carro]
    python experiments/exp_necesaria.py informe [--mirada entera]
    python experiments/exp_necesaria.py reducida fijar | correr [--mundos w4,pong] | informe     # las que sobran, sacadas a la vez

Las condiciones, las semillas, los márgenes y las reglas salen de experiments/necesaria_criterios.json. Una vida por archivo, y
retoma: results/necesaria/<mundo>/<cond>/s<semilla>.json. El default se corre una vez por semilla y lo comparten todas.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "experiments"))

import con_nucleo as CN  # noqa: E402

if __name__ == "__main__":
    CN.preparar_entorno()       # las vidas de los juegos van al núcleo en Rust, que repite la referencia bit a bit

import numpy as np  # noqa: E402

import examen as EX  # noqa: E402
import exp_factorial as XF  # noqa: E402
import exp_version as XV  # noqa: E402

CRITERIOS = RAIZ / "experiments" / "necesaria_criterios.json"
SALIDA = RAIZ / "results" / "necesaria"
P_SPK, P_SYN = 1.0e-6, 4.0e-8
BANCOS = ("smnist_mir", "pmnist_agem")
JUEGOS = ("carro", "montana", "breakout", "acrobot")
DESAFIOS = {"desafios": "secuencia", "calle": "calle"}     # los guiones de la vida de desafíos (README 6.36)
PASOS_ACROBOT, UMBRAL_ACROBOT = 200_000, -200.0          # los de README 6.35


def criterios() -> dict:
    return json.loads(CRITERIOS.read_text())


def cerebro(cond: str, C: dict | None = None) -> dict:
    if cond == "default":
        return {}
    if cond in XV.VERSIONES:                # la mejor versión anterior de cada mundo
        return dict(XV.VERSIONES[cond])
    C = C or criterios()
    return (C["reducida"] if cond in ("reducida", "paga_igual") else C.get("devueltas", {}).get(cond.removesuffix("_paga")) or C["condiciones"][cond])["cerebro"]


# ---------------------------------------------------------------------- vidas
def vida(mundo: str, cond: str, s: int, pasos: int | None = None, cobro: float | None = None) -> dict:
    """Una vida. pasos acorta la vida, solo para los tests."""
    k, nombre, caro = cerebro(cond), f"nec_{cond}", 1.0
    if cond in ("paga_igual", "con_sesgos_paga"):                # la red reducida, que paga lo mismo que el default (enmienda 5)
        caro = cobro or criterios()["paga_igual"]["cobro"][mundo]
    if mundo == "w4":
        return vida_w4(k, s, pasos)
    if mundo in BANCOS:
        return vida_banco(mundo, k, s)
    if mundo in DESAFIOS:
        return vida_desafios(DESAFIOS[mundo], k, nombre, s, caro)
    if mundo == "acrobot":
        import exp_bateria as XB
        from bioelastic.mundo import acrobot as AC
        XB.JUEGOS["acrobot"] = {"mod": AC, "cfg": AC.ConfigAcrobot, "mundo": AC.MundoAcrobot, "controles": {}}
        pasos = pasos or PASOS_ACROBOT
    if mundo == "pong_fija":                # solo la dificultad fija
        mundo, pasos = "pong", pasos or 50_000
    if mundo == "pong":
        XV.PIEZAS[nombre] = k
        return CN.de_la_bateria(mundo, XV.version, nombre, s, pasos, caro) or _solo(caro) or XV.vida_pong(nombre, s, pasos)
    if mundo in JUEGOS:
        XF.CELDAS[nombre] = k
        return CN.de_la_bateria(mundo, XF.version, nombre, s, pasos, caro) or _solo(caro) or XF.vida_juego(mundo, nombre, s, pasos, observar=False)
    raise ValueError(mundo)


def vida_w4(k: dict, s: int, pasos: int | None = None) -> dict:
    import exp_necesidad as XN
    d = EX.condicion_w4({"cerebro": k}, "necesaria_w4")
    if pasos:
        d["horizonte"] = pasos
    t0 = time.time()
    r = XN.vida("necesaria_w4", s, d)
    sirve = ("vida", "murio", "causa", "spikes", "sinapsis", "pred_real_acierto", "pred_real_acierto_tercios", "acierto_por_tipo",
             "balance_por_paso", "energia_aprender_por_paso", "energia_total", "compuerta_media", "modo_aprender_media",
             "spk_percibir", "spk_aprender", "spk_lateral", "spk_sonda", "spk_sueno", "eventos", "suenos", "asambleas",
             "pasos_acotados", "cpu_s")
    return {**{x: r[x] for x in sirve if x in r}, "segundos": time.time() - t0}


def _solo(cobro: float) -> None:
    """El cobro distinto está solo en el camino del núcleo."""
    if cobro != 1.0:
        raise RuntimeError("paga_igual necesita el núcleo en Rust")


def vida_desafios(guion: str, k: dict, nombre: str, s: int, cobro: float = 1.0) -> dict:
    """La vida de desafíos (6.36), sobre el default que duerme."""
    import exp_desafios as XD
    XD.CONDICIONES[nombre], XD.COBRO[nombre] = k, cobro
    r = XD.vivir_motor(guion, nombre, s)
    r["fases"] = [{x: v for x, v in f.items() if x not in ("t_fallos", "intentos", "injerto")} for f in r["fases"]]
    return {x: r[x] for x in ("pasos", "fases", "sabe_final", "segundos", "codigo", "motor") if x in r}


def vida_banco(banco: str, k: dict, s: int) -> dict:
    """Los bancos solo juzgan las partes del sueño: la red es la del default, con otro sueño."""
    import exp_externo as XE
    if set(k) - {"sueno"}:
        raise ValueError(f"en los bancos solo se saca del sueño, no {sorted(k)}")
    ap, hp = EX.externo_aprendiz({"cerebro": {}}, banco, EX.criterios())
    hp = {**hp, **{x: v for x, v in (k.get("sueno") or {}).items() if x not in ("seguro", "bloque", "repasos_por_paso")}}
    r = XE.correr(banco, ap, hp, s)
    return {x: r[x] for x in ("A", "F", "A_diag", "en_linea", "spikes_por_inferencia", "cpu_s")}


def pares(mundo: str, conds, rango) -> None:
    """Las vidas que faltan de esas condiciones y del default, en un mundo y un rango."""
    for s in range(*rango):
        for c in ("default", *conds):
            f = SALIDA / mundo / c / f"s{s}.json"
            if not f.exists():
                XF._guardar(f, vida(mundo, c, s))
                print(mundo, c, s, flush=True)


def comparar(mundo: str, cond: str, rango, C: dict) -> dict:
    """Los juicios de esa condición contra el default, con todas las vidas del rango."""
    A, B, ss = leer(mundo, cond, rango), leer(mundo, "default", rango), range(*rango)
    return {x: juzgar([A[s][x] for s in ss], [B[s][x] for s in ss], margen(C, f"{mundo}:{x}", float(np.nanmean([B[s][x] for s in ss]))),
                      C["confianza"]) for x in A[rango[0]]}


def correr(conds, semillas: dict, mundos=None, C: dict | None = None) -> None:
    """Las vidas que faltan, por semilla: así cada corte deja pares completos."""
    C = C or criterios()
    por = {}
    for c in conds:
        for m in C["condiciones"][c]["mundos"]:
            if m in semillas and (mundos is None or m in mundos):
                por.setdefault(m, ["default"]).append(c)
    for m, cs in por.items():
        for s in range(*semillas[m]):
            for c in cs:
                f = SALIDA / m / c / f"s{s}.json"
                if not f.exists():
                    r = vida(m, c, s)
                    XF._guardar(f, r)
                    print(m, c, s, {x: round(v, 5) for x, v in medidas(m, r).items()}, flush=True)


# ---------------------------------------------------------------------- medidas y veredicto
def medidas(mundo: str, r: dict) -> dict:
    """Más alto es mejor en todas; el gasto y la rapidez van con signo menos."""
    if mundo == "w4":
        t = r["acierto_por_tipo"]
        nueva = t.get("nueva") if t and t.get("n_nueva", 0) >= 200 else None
        return {"vida": float(r["vida"]), "anticipacion": r["pred_real_acierto"],
                "anticipacion_inicial": r["pred_real_acierto_tercios"][0],
                "reglas_nuevas": float("nan") if nueva is None else nueva,
                "gasto": -(P_SPK * r["spikes"] + P_SYN * r["sinapsis"]) / r["vida"]}
    if mundo in BANCOS:
        return {"final": r["A"], "cpu": -r["cpu_s"]}
    if mundo in DESAFIOS:
        import exp_desafios as XD
        C, F = XD.criterios(), r["fases"]
        hasta = lambda x, cual=0: -float(XD.hasta_dominar(XD.fase(r, x, cual), C))  # noqa: E731
        gasto = -sum(f["energia_aprender"] for f in F) / r["pasos"]
        if mundo == "calle":
            return {"rapidez_cruce": hasta("cruce"), "volver": hasta("bajo", 1), "primeros": float(np.mean(F[2]["primeros"])), "gasto": gasto}
        n = len(C["guiones"]["secuencia"]["fases"])
        V = [np.mean([f["acierto"] for f in F[n:] if f["nombre"] == x]) for x in r["sabe_final"]]
        R = {f"rapidez_{x}": hasta(x) for x in ("carro", "bajo", "alto")}
        return {**R, "rapidez": sum(R.values()), "acierto": float(np.mean(V)),
                "final": float(np.mean([x["acierto"] for x in r["sabe_final"].values()])), "gasto": gasto}
    if mundo == "acrobot":
        from bioelastic.mundo.juegos import media_movil_episodios, paso_hasta
        E = XF.XB.episodios_de(r)
        t = paso_hasta(E, UMBRAL_ACROBOT, 100, 2, True)
        return {"final": float(media_movil_episodios(E, 100, 2)[-1]), "rapidez": -float(r["pasos"] if t is None else t),
                "gasto": -(P_SPK * r["spikes_por_paso"] + P_SYN * r["sinapsis_por_paso"])}
    if mundo == "pong_fija":
        return {k: v for k, v in medidas("pong", r).items() if k != "nivel"}
    x = {k: v[0] for k, v in XF.medidas(mundo, r).items()}
    gasto = -(P_SPK * r["spikes_por_paso"] + P_SYN * r["sinapsis_por_paso"])
    if mundo == "pong":
        return {"nivel": x["pong_mundo"], "tasa_final": x["pong_vida"], "sesion": x["pong_sesion"], "rapidez": x["pong_rapidez"],
                "gasto": gasto}
    return {"final": x[f"{mundo}_final"], "rapidez": x[f"{mundo}_rapidez"], "gasto": gasto}


def juzgar(a, b, margen: float, confianza: float) -> dict:
    """Sacar la pieza (a) contra el default (b), pareadas. margen: la pérdida que importa (función margen)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    d = a[ok] - b[ok]
    if len(d) < 2:
        return {"n": len(d), "juicio": "en duda"}
    lo, hi = XV.ic(d, confianza)
    m = float(d.mean())
    v = "pierde" if hi < 0 and m <= -margen else "no pierde" if lo > -margen else "en duda"
    return {"n": len(d), "default": float(b[ok].mean()), "diferencia": m, "ic": [lo, hi], "margen": margen, "juicio": v,
            "mejora": bool(lo > 0), "pierde_menos_que_el_margen": bool(hi < 0 and v == "no pierde")}


def margen(C: dict, clave: str, valor: float) -> float:
    """La pérdida que importa (regla 9): una fracción del valor del default y, en las proporciones, que los errores crezcan la mitad."""
    m = [C["margen"] * abs(valor)]
    if clave in C["medidas"]["proporciones"]:
        m.append(C["margen_error"] * (1.0 - valor))
    return min(m + [C["margen_absoluto"][clave]] if clave in C["margen_absoluto"] else m)


def veredicto(J: dict, C: dict, mirada: str = "entera") -> str:
    """J: {mundo: {medida: juicio}}. La mirada corta solo puede decir que la pieza hace falta. «queda»: una pérdida demostrada menor que el
    margen, que no deja darla por sobrante (enmienda 2)."""
    M = C["medidas"]
    if any(j["juicio"] == "pierde" and x != "cpu" for r in J.values() for x, j in r.items()):
        return "hace falta"
    if mirada != "corta" and any(j.get("ic", [0, 0])[1] < 0 for r in J.values() for x, j in r.items() if x != "cpu"):
        return "queda"
    decisivas = [J[m].get(x, {"juicio": "en duda"})["juicio"] for m in J for nivel in ("nivel_1", "capacidad", "gasto")
                 for x in M[nivel].get(m, []) if x != "cpu"]
    if mirada != "corta" and decisivas and all(j == "no pierde" for j in decisivas):
        return "sobra"
    return "faltan vidas"


def leer(mundo: str, cond: str, semillas) -> dict:
    out = {}
    for s in range(*semillas):
        f = SALIDA / mundo / cond / f"s{s}.json"
        if f.exists():
            out[s] = medidas(mundo, json.loads(f.read_text()))
    return out


def rango(C: dict, mirada: str, m: str) -> list[int]:
    if mirada in ("piloto", "entera", "ampliada"):
        return C["semillas"][mirada].get(m, [0, 0])
    a, b = C["semillas"]["entera"][m]
    return [a, min(b, a + C["semillas"]["corta"])]


def informe(mirada: str = "entera", C: dict | None = None) -> dict:
    C = C or criterios()
    out = {}
    for c, k in C["condiciones"].items():
        J, completa = {}, True
        for m in k["mundos"]:
            r = rango(C, mirada, m)
            A, B = leer(m, c, r), leer(m, "default", r)
            ss = sorted(set(A) & set(B))
            completa &= len(ss) == r[1] - r[0]
            if len(ss) < 2:
                continue
            J[m] = {}
            for x in A[ss[0]]:
                a, b = [A[s][x] for s in ss], [B[s][x] for s in ss]
                J[m][x] = juzgar(a, b, margen(C, f"{m}:{x}", float(np.nanmean(b))), C["confianza"])
        if J:
            # nadie decide a mitad de una mirada, ni con las piloto
            out[c] = {"veredicto": veredicto(J, C, mirada) if completa and mirada != "piloto" else "sin decidir", "mundos": J}
    XF._guardar(SALIDA / f"informe_{mirada}.json", out)
    return out


# ---------------------------------------------------------------------- la red reducida
def fijar_reducida(sobran: list[str], C: dict) -> dict:
    """Todas las piezas que sobran, sacadas a la vez: se unen los `sin` y los genes; dos valores distintos de un argumento son un error."""
    k: dict = {}
    sin = lambda c: set(C["condiciones"][c]["cerebro"].get("sin", []))  # noqa: E731
    # la que ya está entera dentro de otra no se cuenta dos veces
    sobran = [c for c in sobran if not (set(C["condiciones"][c]["cerebro"]) == {"sin"} and any(sin(c) < sin(d) for d in sobran))]
    for c in sobran:
        for a, v in C["condiciones"][c]["cerebro"].items():
            if a == "sin":
                k["sin"] = sorted({*k.get("sin", []), *v})
            elif a == "genes":
                k["genes"] = {**k.get("genes", {}), **v}
            elif k.setdefault(a, v) != v:
                raise ValueError(f"{a}: {k[a]!r} y {v!r}")
    return {"piezas": sobran, "cerebro": k}


def correr_reducida(mundos=None, C: dict | None = None) -> None:
    C = C or criterios()
    for m, r in sorted(C["semillas"]["red_reducida"].items(), key=lambda x: x[0] == "breakout"):      # Breakout, en Python, al final
        if mundos is None or m in mundos:
            conds = ["default", "reducida"] + ([C["mejor_anterior"][m]] if m in C["mejor_anterior"] else [])
            for s in range(*r):
                for c in conds:
                    f = SALIDA / "red_reducida" / m / c / f"s{s}.json"
                    if not f.exists():
                        v = vida(m, c, s)
                        XF._guardar(f, v)
                        print(m, c, s, f"{v.get('segundos', 0):.1f}s", flush=True)


def informe_reducida(sueltas: dict, C: dict | None = None) -> dict:
    """sueltas: {pieza: {mundo: {medida: juicio}}} de las tandas, para la suma de lo que perdió cada una."""
    C = C or criterios()
    out = {"piezas": C["reducida"]["piezas"], "mundos": {}, "suma_de_perdidas": {}}
    for m, r in C["semillas"]["red_reducida"].items():
        V = {}
        for d in (SALIDA / "red_reducida" / m).glob("*"):
            V[d.name] = {s: medidas(m, json.loads(f.read_text())) for s in range(*r) if (f := d / f"s{s}.json").exists()}
        if not {"default", "reducida"} <= set(V):
            continue
        out["mundos"][m] = {}
        for b in [x for x in V if x != "reducida"]:
            ss = sorted(set(V["reducida"]) & set(V[b]))
            y = {x: juzgar([V["reducida"][s][x] for s in ss], [V[b][s][x] for s in ss],
                           margen(C, f"{m}:{x}", float(np.nanmean([V[b][s][x] for s in ss]))), C["confianza"]) for x in V[b][ss[0]]}
            out["mundos"][m][b] = {"completo": len(ss) == r[1] - r[0], "medidas": y}
    for c in C["reducida"]["piezas"]:
        for m, y in sueltas.get(c, {}).items():
            for x, j in y.items():
                if x in C["medidas"]["nivel_1"].get(m, []) and j["diferencia"] < 0:
                    q = out["suma_de_perdidas"].setdefault(f"{m}:{x}", {"suma": 0.0, "margen": j["margen"], "piezas": {}})
                    q["suma"] += j["diferencia"]
                    q["piezas"][c] = j["diferencia"]
    for q in out["suma_de_perdidas"].values():
        q["llega_al_margen"] = bool(-q["suma"] >= q["margen"])
    juicios = [j for m in out["mundos"].values() for j in m["default"]["medidas"].values()]
    out["completa"] = len(out["mundos"]) == len(C["semillas"]["red_reducida"]) and all(v["completo"] for m in out["mundos"].values() for v in m.values())
    out["resultado"] = ("incompleta" if not out["completa"] else "daña" if any(j["juicio"] == "pierde" for j in juicios) or
                        any(q["llega_al_margen"] for q in out["suma_de_perdidas"].values()) else
                        "repetir lo que perdió" if any(j["ic"][1] < 0 for j in juicios) else "no pierde nada demostrado")
    XF._guardar(SALIDA / "informe_reducida.json", out)
    return out


# ---------------------------------------------------------------------- tamaño y costo
def potencia(sd: float, perdida_que_importa: float, n: int, confianza: float, perdida: float = 0.0) -> float:
    """Probabilidad de excluir la pérdida que importa cuando la pérdida real es `perdida` (t no central)."""
    from scipy import stats
    ncp = (perdida_que_importa - perdida) / (sd / np.sqrt(n))
    return float(stats.nct.sf(stats.t.ppf(0.5 + confianza / 2, n - 1), n - 1, ncp))


def tabla_potencia(C: dict | None = None) -> dict:
    C = C or criterios()
    out = {}
    for k, sd in C["desvios_pareados"].items():
        mg = margen(C, k, C["valores_default"][k])
        n = [C["semillas"][x][k.split(":")[0]] for x in ("entera", "ampliada")]
        out[k] = {"margen": mg, "sd": sd, **{f"n{b - a}": [round(potencia(sd, mg, b - a, C["confianza"], q * mg), 3)
                                                              for q in (0.0, 0.3)] for a, b in n}}
    return out


def costo(C: dict | None = None) -> dict:
    """Horas de CPU por tanda, cada condición en su mirada entera; el default va aparte, una vez por mundo."""
    C = C or criterios()
    seg, S = C["segundos_por_vida"], C["semillas"]
    h = lambda m, r: seg[m] * (r[1] - r[0]) / 3600  # noqa: E731
    out = {"default": sum(h(m, r) for m, r in S["entera"].items())}
    for k in C["condiciones"].values():
        x = sum(h(m, S["entera"][m]) for m in k["mundos"])
        t = f"tanda {k['tanda']}" + (" (condicionales)" if "solo_si" in k or k.get("ajuste") == "traza" and "eta_actor" in
                                     k["cerebro"]["genes"] else "")
        out[t] = out.get(t, 0.0) + x
    pil = [k for k in C["condiciones"].values() if k["tanda"] <= 3]
    out["piloto"] = sum(h(m, r) * (1 + sum(m in k["mundos"] for k in pil)) for m, r in S["piloto"].items())
    out["red reducida"] = sum(h(m, r) * (3 if m in C["mejor_anterior"] else 2) for m, r in S["red_reducida"].items())
    return {k: round(v, 1) for k, v in sorted(out.items())}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("potencia")
    sub.add_parser("costo")
    p = sub.add_parser("piloto")
    p.add_argument("--tandas", default="1,2,3")
    m = sub.add_parser("medir")
    m.add_argument("conds")
    m.add_argument("--mundos", default=None)
    m.add_argument("--mirada", default="entera", choices=["corta", "entera", "ampliada"])
    i = sub.add_parser("informe")
    i.add_argument("--mirada", default="entera", choices=["piloto", "corta", "entera", "ampliada"])
    d = sub.add_parser("reducida")
    d.add_argument("que", choices=["fijar", "correr", "informe"])
    d.add_argument("--mundos", default=None)
    a = ap.parse_args()
    C = criterios()
    if a.cmd == "potencia":
        for k, v in tabla_potencia(C).items():
            print(k, v)
    elif a.cmd == "costo":
        print(json.dumps(costo(C), indent=1, ensure_ascii=False))
    elif a.cmd == "piloto":
        ts = {int(x) for x in a.tandas.split(",")}
        correr([c for c, k in C["condiciones"].items() if k["tanda"] in ts], C["semillas"]["piloto"], C=C)
    elif a.cmd == "reducida":
        V = json.loads((SALIDA / "veredictos_finales.json").read_text())
        if a.que == "fijar":
            if "reducida" in C:
                raise SystemExit("ya está fijada")
            C["reducida"] = fijar_reducida([c for c, v in V.items() if v["veredicto"] == "sobra"], C)
            CRITERIOS.write_text(json.dumps(C, ensure_ascii=False, indent=1) + "\n")
            print(C["reducida"])
        elif a.que == "correr":
            correr_reducida(a.mundos.split(",") if a.mundos else None, C)
        else:
            I = informe_reducida({c: v["mundos"] for c, v in V.items()}, C)
            print(json.dumps({k: I[k] for k in ("piezas", "resultado", "suma_de_perdidas")}, ensure_ascii=False, indent=1))
            for m, y in I["mundos"].items():
                for b, z in y.items():
                    for x, j in z["medidas"].items():
                        print(f"{m} contra {b} {x} n={j['n']} {j.get('default', 0):.5g} {j.get('diferencia', 0):+.4g} {j.get('ic')} {j['juicio']}")
    elif a.cmd == "medir":
        cs = a.conds.split(",")
        ms = {m for c in cs for m in C["condiciones"][c]["mundos"]}
        correr(cs, {m: rango(C, a.mirada, m) for m in ms}, a.mundos.split(",") if a.mundos else None, C)
    else:
        for c, r in informe(a.mirada, C).items():
            print(c, r["veredicto"], {f"{m}:{x}": (round(j.get("diferencia", 0.0), 5), j["juicio"])
                                      for m, y in r["mundos"].items() for x, j in y.items()})


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior("0.3.0")      # medido contra ese default (README 6.37)
    main()
