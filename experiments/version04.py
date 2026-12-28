"""La versión 0.4.0 entera contra el default 0.3.0: la vuelta que aprende y la exploración corregida (README 6.35 y 6.37).
Criterios: experiments/version04_criterios.json. Todo corre en el núcleo en Rust menos los bancos externos y Breakout.

  BIOELASTIC_NUCLEO=1 python experiments/version04.py calibrar [banco ...] | medir [mundo ...] | ampliar mundo | veredicto
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["PRUEBA"] = "sus"            # los juegos, con los pasos y las medidas del dos por dos
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import examen as EX  # noqa: E402
import exp_externo as XE  # noqa: E402
import exp_factorial as XF  # noqa: E402
import exp_necesaria as N  # noqa: E402
import juegos_capas as J  # noqa: E402

C = json.loads((Path(__file__).resolve().parent / "version04_criterios.json").read_text())
SAL = J.RAIZ / "results" / "capas" / "version04"
VIEJAS = ("sin_sueno", "logodds_sin_modos", "h3c_sin_modos")


def _guardar(f, d):
    f.parent.mkdir(parents=True, exist_ok=True)
    f.with_suffix(".tmp").write_text(json.dumps(d))
    f.with_suffix(".tmp").replace(f)
    return d


def calibrar(banco):
    """La tasa de la vuelta en un banco, con la regla y la grilla del default (exp_externo.calibrar_vm)."""
    def fila(e):
        R = []
        for s in XE.SEMILLAS_PILOTO:
            f = SAL / "cal" / f"{banco}_{e:g}_{s}.json"
            r = json.loads(f.read_text()) if f.exists() else _guardar(f, {k: v for k, v in XE.correr(
                banco, "h3c_lo_vm", {**XE._hp_vm("h3c_lo_vm", e), "retro": 0.0}, s).items() if k in ("A", "en_linea", "cpu_s")})
            print("  ", banco, e, s, r, flush=True)
            R.append(r)
        return {"eta": e, **{k: float(np.mean([r[k] for r in R])) for k in ("A", "en_linea")}}
    base = sorted(XE.GRILLAS_VM["h3c_lo_vm"]["eta"])
    F = {e: fila(e) for e in base}
    while True:
        el = XE.elegir_vm(list(F.values()))
        abajo, borde = el == min(F), el in (min(F), max(F))
        fuera = sum(e < base[0] for e in F) if abajo else sum(e > base[-1] for e in F)
        nuevo = XE._paso("eta", el, abajo) if borde and fuera < 2 else None
        if nuevo is None or nuevo in F:
            return el, list(F.values())
        F[nuevo] = fila(nuevo)


def una(mundo, brazo, s):
    k = dict(C["brazos"][brazo])
    if mundo == "w4":
        return N.medidas("w4", N.vida_w4(k, s))
    if mundo == "breakout":
        XF.CELDAS[f"v04_{brazo}"] = k
        return N.medidas("breakout", XF.vida_juego("breakout", f"v04_{brazo}", s, observar=False))
    if mundo in J.CRIT["juegos"]:
        r = J.una(mundo, k, s)
        return {**r, "gasto": -r["gasto"]}
    banco = mundo.removesuffix("_comun")
    ap, hp = EX.externo_aprendiz({"cerebro": {}}, banco, EX.criterios())
    if brazo == "v04":
        hp = {**hp, "retro": k["retro"], "eta": json.loads((SAL / "tasas.json").read_text())[banco]}
    if mundo != banco:
        hp["eta"] = k.get("eta", 0.3)
    r = XE.correr(banco, ap, hp, s)
    return {"final": r["A"], "en_linea": r["en_linea"], "cpu": -r["cpu_s"], "eta": hp["eta"]}


def medir(mundo, ampliar=False):
    m = C["mundos"][mundo]
    a, z = m["semillas"][0], m["ampliada"] if ampliar else m["semillas"][1]
    for s in range(a, z + 1, m["lote"]):
        for b in m["brazos"]:
            f = SAL / mundo / f"{b}_{s}_{s + m['lote'] - 1}.json"
            if not f.exists():
                R = _guardar(f, [{**una(mundo, b, i), "semilla": i} for i in range(s, s + m["lote"])])
                print("  ", mundo, b, s, {k: round(float(np.nanmean([r[k] for r in R])), 4) for k in R[0] if k != "semilla"}, flush=True)


def leer(mundo):
    D = {b: {} for b in C["mundos"][mundo]["brazos"]}
    for b in D:
        for f in (SAL / mundo).glob(f"{b}_4*.json"):
            D[b].update({r["semilla"]: r for r in json.loads(f.read_text())})
    s = sorted(set.intersection(*(set(v) for v in D.values())))
    return s, D


def margen(clave, y):
    """La pérdida que importa (regla 9), con y contado desde el peor valor posible."""
    m = [C["margen"] * abs(y)]
    if clave in C["proporciones"]:
        m.append(C["margen_error"] * (1 - y))
    return min(m + [C["margen_absoluto"][clave]] if clave in C["margen_absoluto"] else m)


def comparar(mundo, D, s, a, b, k):
    x, y = (np.array([D[q][i][k] for i in s], float) for q in (a, b))
    clave = f"{mundo}:{k}"
    j = N.juzgar(x, y, margen(clave, float(np.nanmean(y)) - C["piso"].get(clave, 0.0)), C["confianza"])
    j["juicio"] = {"pierde": "daña", "no pierde": "no daña", "en duda": "faltan vidas"}[j["juicio"]]
    return {"contra": b, **j}


def veredicto():
    V, falta = {}, []
    for mundo, m in C["mundos"].items():
        s, D = leer(mundo)
        if len(s) < m["semillas"][1] - m["semillas"][0] + 1:
            falta.append(mundo)
            continue
        V[mundo] = {"n": len(s), "medias": {b: {k: float(np.nanmean([D[b][i][k] for i in s])) for k in (*m["deciden"], *m["informadas"])} for b in D}}
        for k in (*m["deciden"], *m["informadas"]):
            viejas = [b for b in D if b in VIEJAS]
            J_ = {"default": comparar(mundo, D, s, "v04", "default", k)}
            if "sin_vuelta" in D:
                J_["misma_tasa"] = comparar(mundo, D, s, "v04", "sin_vuelta", k)
            if viejas:
                J_["mejor_anterior"] = comparar(mundo, D, s, "v04", max(viejas, key=lambda b: V[mundo]["medias"][b][k]), k)
            V[mundo][k] = J_
            for q, j in J_.items():
                print(f"{mundo:18s} {k:20s} {q:14s} ({j['contra']}) n {j['n']}  {j['default']:.4g} -> {j['default'] + j['diferencia']:.4g}  "
                      f"{j['diferencia']:+.4g} [{j['ic'][0]:+.4g}, {j['ic'][1]:+.4g}] margen {j['margen']:.3g}: {j['juicio']}{', gana' if j['mejora'] else ''}")
    def busca(q, juicio, solo_deciden=False):
        return [f"{w}:{k}" for w, r in V.items() for k, j in r.items() if k not in ("n", "medias", "gasto", "cpu") and q in j
                and (not solo_deciden or k in C["mundos"][w]["deciden"]) and (j[q]["mejora"] if juicio == "gana" else j[q]["juicio"] == juicio)]
    res = {q: {"gana": busca(q, "gana", True), "daña": busca(q, "daña"), "faltan vidas": busca(q, "faltan vidas", True)}
           for q in ("default", "misma_tasa", "mejor_anterior")}
    suma = {f"{w}:{k}": round(j["mejor_anterior"]["diferencia"] / j["mejor_anterior"]["margen"], 3) for w, r in V.items() for k, j in r.items()
            if k in C["mundos"][w]["deciden"] and "mejor_anterior" in j and j["mejor_anterior"]["diferencia"] < 0}
    entra = "sin decidir" if set(falta) - {"breakout"} else bool(res["default"]["gana"] and res["misma_tasa"]["gana"] and not any(r["daña"] for r in res.values()))
    print(json.dumps({"falta": falta, "resumen": res, "perdidas_sobre_el_margen": suma, "entra": entra}, indent=1, ensure_ascii=False))
    _guardar(SAL / "veredicto.json", {"falta": falta, "resumen": res, "perdidas_sobre_el_margen": suma, "entra": entra, "mundos": V})


def main(q, *mundos):
    if q == "calibrar":
        E = {b: calibrar(b) for b in mundos or EX.criterios()["externo"]["eta_default"]}
        print(json.dumps(E, indent=1))
        f = SAL / "tasas.json"
        _guardar(f, {**(json.loads(f.read_text()) if f.exists() else {}), **{b: e for b, (e, _) in E.items()}})
    elif q == "veredicto":
        veredicto()
    else:
        for w in mundos or C["mundos"]:
            medir(w, q == "ampliar")


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior("0.3.0")      # medido contra ese default (README 6.37)
    main(*sys.argv[1:])
