"""Qué funciones del default son necesarias: se saca cada una y se mide qué se pierde (README 6.38; regla 11 de 2.5).

    python experiments/exp_necesaria.py potencia                    # probabilidad de demostrar que no se pierde nada, por medida
    python experiments/exp_necesaria.py costo                       # horas de CPU por tanda
    python experiments/exp_necesaria.py piloto [--tandas 1,2,3]
    python experiments/exp_necesaria.py medir COND[,COND] [--mirada corta|entera|ampliada] [--mundos w4,carro]
    python experiments/exp_necesaria.py informe [--mirada entera]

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
JUEGOS = ("carro", "montana", "breakout")


def criterios() -> dict:
    return json.loads(CRITERIOS.read_text())


def cerebro(cond: str, C: dict | None = None) -> dict:
    return {} if cond == "default" else (C or criterios())["condiciones"][cond]["cerebro"]


# ---------------------------------------------------------------------- vidas
def vida(mundo: str, cond: str, s: int, pasos: int | None = None) -> dict:
    """Una vida. pasos acorta la vida, solo para los tests."""
    k, nombre = cerebro(cond), f"nec_{cond}"
    if mundo == "w4":
        return vida_w4(k, s, pasos)
    if mundo in BANCOS:
        return vida_banco(mundo, k, s)
    if mundo == "pong":
        XV.PIEZAS[nombre] = k
        return CN.de_la_bateria(mundo, XV.version, nombre, s, pasos) or XV.vida_pong(nombre, s, pasos)
    if mundo in JUEGOS:
        XF.CELDAS[nombre] = k
        return CN.de_la_bateria(mundo, XF.version, nombre, s, pasos) or XF.vida_juego(mundo, nombre, s, pasos, observar=False)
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


def vida_banco(banco: str, k: dict, s: int) -> dict:
    """Los bancos solo juzgan las partes del sueño: la red es la del default, con otro sueño."""
    import exp_externo as XE
    if set(k) - {"sueno"}:
        raise ValueError(f"en los bancos solo se saca del sueño, no {sorted(k)}")
    ap, hp = EX.externo_aprendiz({"cerebro": {}}, banco, EX.criterios())
    hp = {**hp, **{x: v for x, v in (k.get("sueno") or {}).items() if x not in ("seguro", "bloque", "repasos_por_paso")}}
    r = XE.correr(banco, ap, hp, s)
    return {x: r[x] for x in ("A", "F", "A_diag", "en_linea", "spikes_por_inferencia", "cpu_s")}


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
    """J: {mundo: {medida: juicio}}. La mirada corta solo puede decir que la pieza hace falta."""
    M = C["medidas"]
    if any(j["juicio"] == "pierde" and x != "cpu" for r in J.values() for x, j in r.items()):
        return "hace falta"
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
    elif a.cmd == "medir":
        cs = a.conds.split(",")
        ms = {m for c in cs for m in C["condiciones"][c]["mundos"]}
        correr(cs, {m: rango(C, a.mirada, m) for m in ms}, a.mundos.split(",") if a.mundos else None, C)
    else:
        for c, r in informe(a.mirada, C).items():
            print(c, r["veredicto"], {f"{m}:{x}": (round(j.get("diferencia", 0.0), 5), j["juicio"])
                                      for m, y in r["mundos"].items() for x, j in y.items()})


if __name__ == "__main__":
    main()
