"""Hipocampo con tope: calibración, curva de memoria en los bancos y comprobación en los mundos.
Criterios en `experiments/tope_criterios.json`.

    python experiments/exp_tope.py calibrar          # semillas piloto; `fijar` aplica la regla y la escribe
    python experiments/exp_tope.py fijar
    python experiments/exp_tope.py bancos [smnist_mir ...]
    python experiments/exp_tope.py mundos [carro ...]
    python experiments/exp_tope.py analizar

Caché por corrida en `results/tope/<medicion|piloto>/<mundo>/<brazo>/s<semilla>.json`.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RAIZ), str(RAIZ / "experiments")]

import exp_externo as XE  # noqa: E402
import exp_factorial as XF  # noqa: E402
import exp_version as XV  # noqa: E402
from bioelastic.mundo.cerebro import SUENO_DEFECTO  # noqa: E402

CRITERIOS = RAIZ / "experiments" / "tope_criterios.json"
SALIDA = RAIZ / "results" / "tope"
FRACCIONES = {"mitad": 1 / 2, "cuarto": 1 / 4, "decimo": 1 / 10}


def crit() -> dict:
    return json.loads(CRITERIOS.read_text())


def tope_de(banco: str, fraccion: float) -> float:
    """El tope, en múltiplos de la corteza, que deja la fracción pedida de los bytes que el banco usa hoy."""
    z = [784, *XE.BANCOS[banco]["ocultas"], 10]
    corteza = 4 * sum(a * b + b for a, b in zip(z[:-1], z[1:]))
    return fraccion * crit()["medicion"]["bytes_de_hoy"][banco] / corteza


def corrida_banco(banco: str, acotado: dict | None, s: int) -> dict:
    import examen as EX
    hp = {"eta": EX.criterios()["externo"]["eta_default"][banco], "eps": 0.3, **EX.hp_sueno()}
    if acotado is not None:
        hp["acotado"] = acotado
    r = XE.correr(banco, "h3c_lo_vm_se", hp, s)
    return {"segundos": r["cpu_s"], "codigo": XF.XB.codigo(), "sueno": r["sueno"],
            **{k: r[k] for k in ("banco", "aprendiz", "hp", "semilla", "A", "F", "A_diag", "en_linea")}}


def _hacer(f: pathlib.Path, fn) -> None:
    if not f.exists():
        r = fn()
        XF._guardar(f, r)
        print("/".join(f.parts[-4:]), f"{r['segundos']:.0f}s", flush=True)


def corrida_mundo(mundo: str, brazo: str, acotado: dict | None, s: int) -> dict:
    if acotado is not None:
        XV.PIEZAS[brazo] = {"sueno": {**SUENO_DEFECTO, "acotado": acotado}}
    return (XV.vida_pong(brazo, s) if mundo == "pong" else XV.vida_w4(brazo, s) if mundo == "w4" else
            XV.vida_juego(mundo, brazo, s))


def calibrar() -> None:
    q = tope_de("smnist_mir", 1 / 4)
    B = {"hoy": None, "holgado_eventos": {"reloj": "eventos"}, "holgado_cambio": {"reloj": "cambio"},
         "cuarto_firme": {"tope": q}, "cuarto_azar": {"tope": q, "suelta": "azar"}}
    for s in range(470, 480):
        for b, ac in B.items():
            _hacer(SALIDA / "piloto" / "smnist_mir" / b / f"s{s}.json", lambda: corrida_banco("smnist_mir", ac, s))
        for b, ac in {"default": None, "sin_sueno": None, "eventos": {"reloj": "eventos"}, "cambio": {"reloj": "cambio"}}.items():
            _hacer(SALIDA / "piloto" / "carro" / b / f"s{s}.json", lambda: corrida_mundo("carro", b, ac, s))


def _x(d: str, mundo: str, brazo: str, f) -> dict:
    return {int(p.stem[1:]): f(json.loads(p.read_text())) for p in (SALIDA / d / mundo / brazo).glob("s*.json")}


def _dif(a: dict, b: dict) -> dict:
    ss = sorted(set(a) & set(b))
    return XF.XB.ic_media([a[s] - b[s] for s in ss])


def fijar() -> dict:
    A = lambda b: _x("piloto", "smnist_mir", b, lambda r: r["A"])  # noqa: E731
    reloj, azar = _dif(A("holgado_cambio"), A("holgado_eventos")), _dif(A("cuarto_azar"), A("cuarto_firme"))
    if reloj["n"] < 10 or azar["n"] < 10:
        raise SystemExit("faltan corridas piloto")
    d = crit()
    d["fijado"] = {"reloj": "cambio" if reloj["media"] >= -0.01 else "eventos",
                   "suelta": "azar" if azar["ic95"][0] > 0 else "firme",
                   "reloj_cambio_menos_eventos": reloj, "azar_menos_firme": azar}
    CRITERIOS.write_text(json.dumps(d, indent=1, ensure_ascii=False))
    print(json.dumps(d["fijado"], indent=1))
    return d["fijado"]


def _pieza(**kw) -> dict:
    fij = crit().get("fijado")
    if not fij:
        raise SystemExit("primero calibrar y fijar")
    return {"reloj": fij["reloj"], "suelta": fij["suelta"], **kw}


def brazos_banco(banco: str) -> dict:
    B = {"hoy": None, "tope1": _pieza()}
    for n, f in FRACCIONES.items():
        B[n] = _pieza(tope=tope_de(banco, f))
        if banco == "smnist_mir" or n == "decimo":
            B[f"{n}_{'firme' if B[n]['suelta'] == 'azar' else 'azar'}"] = {
                **B[n], "suelta": "firme" if B[n]["suelta"] == "azar" else "azar"}
    return B


def bancos(cuales) -> None:
    sem = crit()["medicion"]["bancos"]["semillas"]
    for banco in cuales or sem:
        for s in range(*sem[banco]):
            for b, ac in brazos_banco(banco).items():
                _hacer(SALIDA / "medicion" / banco / b / f"s{s}.json", lambda: corrida_banco(banco, ac, s))


def mundos(cuales) -> None:
    sem = crit()["medicion"]["mundos"]["semillas"]
    for m in cuales or sem:
        for s in range(*sem[m]):
            for b, ac in {"default": None, "tope1": _pieza(), **({"sin_sueno": None} if m == "carro" else {})}.items():
                _hacer(SALIDA / "medicion" / m / b / f"s{s}.json", lambda: corrida_mundo(m, b, ac, s))


def analizar() -> dict:
    out = {"bancos": {}, "mundos": {}}
    for banco in crit()["medicion"]["bancos"]["semillas"]:
        D = SALIDA / "medicion" / banco
        for d in sorted(p for p in D.glob("*") if p.is_dir()) if D.exists() else ():
            a, h = _x("medicion", banco, d.name, lambda r: r["A"]), _x("medicion", banco, "hoy", lambda r: r["A"])
            ss = sorted(set(a) & set(h))
            if len(ss) < 2:
                continue
            x = np.array([a[s] - h[s] for s in ss])
            by = _x("medicion", banco, d.name, lambda r: r["sueno"]["bytes_memoria"])
            out["bancos"][f"{banco}/{d.name}"] = {
                "A": float(np.mean([a[s] for s in ss])), "bytes": float(np.mean(list(by.values()))),
                **(XV.juicio(x, float(np.mean([h[s] for s in ss])), 0.1, 0.95) if d.name != "hoy" else {"n": len(ss)})}
    for m in crit()["medicion"]["mundos"]["semillas"]:
        M = {b: _x("medicion", m, b, lambda r: XV.medidas(m, r)) for b in ("tope1", "default", "sin_sueno")}
        for b in ("default", "sin_sueno"):
            ss = sorted(set(M["tope1"]) & set(M[b]))
            if len(ss) < 2:
                continue
            for k in M[b][ss[0]]:
                a, h = (np.array([M[z][s][k][0] for s in ss]) for z in ("tope1", b))
                out["mundos"][f"{k} contra {b}"] = {"tope1": float(a.mean()),
                                                    **XV.juicio(a - h, float(h.mean()), 0.1, 0.95)}
    XF._guardar(SALIDA / "resumen.json", out)
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return out


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior("0.3.0")      # medido contra ese default (README 6.37)
    cmd, resto = sys.argv[1], sys.argv[2:]
    {"calibrar": calibrar, "fijar": fijar, "analizar": analizar,
     "bancos": lambda: bancos(resto), "mundos": lambda: mundos(resto)}[cmd]()
