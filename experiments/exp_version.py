"""Versión nueva de la red: el default más las piezas que ayudan, por la regla 9 de README 2.5.
Criterios en `experiments/version_criterios.json`.

    python experiments/exp_version.py pong --conds sin_sueno,sueno --semillas 8000-8089
    python experiments/exp_version.py decidir            # la decisión preinscrita sobre el sueño de episodios
    python experiments/exp_version.py correr MUNDO --conds default,version_23 --semillas A-B
    python experiments/exp_version.py analizar CANDIDATO

MUNDO: pong, breakout, montana, carro, acrobot, atrapar, w4, smnist_mir, pmnist_agem o pmnist_hlop. En los bancos no hay
actos: ahí el silencio y el crítico de la entrada no actúan, solo la retroalimentación que aprende.

Las dos condiciones se corren pareadas por semilla y en la misma máquina, sin usar la caché del examen. Caché por
vida en `results/version/<mundo>/<cond>/s<semilla>.json`.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "experiments"))

import exp_bateria as XB  # noqa: E402
import exp_factorial as XF  # noqa: E402
import exp_pong as XP  # noqa: E402
from bioelastic.mundo import acrobot as AC  # noqa: E402
from bioelastic.mundo import atrapar as AT  # noqa: E402
from bioelastic.mundo.juegos import AgenteCerebro, media_movil_episodios, paso_hasta, vivir  # noqa: E402
from bioelastic.mundo.pong import VERSIONES  # noqa: E402

CRITERIOS = RAIZ / "experiments" / "version_criterios.json"
SALIDA = RAIZ / "results" / "version"
SUENO = json.loads((RAIZ / "experiments" / "examen_sueno_episodios.json").read_text())["cerebro"]
SILENCIO = {"explorar": 1000.0, "silencio": True}
# desde la versión 0.3.0 el default duerme: «default» y «sueno» son la misma red, «sin_sueno» es el default anterior, y toda
# pieza que no diga lo contrario va sobre la red que duerme
PIEZAS = {"default": {}, "sueno": SUENO, "sin_sueno": {"sueno": None}, "silencio": SILENCIO,
          "silencio_sin_sueno": {**SILENCIO, "sueno": None}, "critico": {"critico_entrada": True},
          "critico_sin_sueno": {"critico_entrada": True, "sueno": None}}
PIEZAS.update({f"retro_{k}": {"retro": v} for k, v in (("0", 0.0), ("1e-4", 1e-4))})
# la versión siguiente: el default más las piezas 2, 3 y, si promete, 5 (version_criterios.json)
PIEZAS["version_23"] = {**SILENCIO, **PIEZAS["critico"]}
PIEZAS.update({f"version_235_{k}": {**PIEZAS["version_23"], **PIEZAS[f"retro_{k}"]} for k in ("0", "1e-4")})


def version(cond: str) -> str:
    """Registra la condición como versión del cerebro, solo cuando se usa."""
    if not PIEZAS[cond]:
        return "default"
    VERSIONES[f"version_{cond}"] = PIEZAS[cond]
    return f"version_{cond}"


def vida_pong(cond: str, s: int, pasos: int | None = None) -> dict:
    """La vida de Pong del examen (sesión, 50 000 pasos fijos y el mundo que evoluciona hasta 150 000), con la
    cuenta del cerebro."""
    pc = XP._criterios()
    caja, original = {}, XP.fabrica

    def fabrica(c, cfg, semilla, rl=None):
        caja["ag"] = original(c, cfg, semilla, rl)
        return caja["ag"]

    XP.fabrica = fabrica
    try:
        r = XP.una_vida(version(cond), s, pasos or pc["pasos_vida_evolucion"],
                        pc["pasos_sesion"], False, desde=pc["evolucion_desde"], fija=pc["pasos_vida"])
    finally:
        XP.fabrica = original
    r["cond"] = cond
    r["cuenta"] = {k: float(v) for k, v in caja["ag"].red.cuenta.items()}
    return r


JUEGOS = {k: (v["mod"], v["cfg"], v["mundo"]) for k, v in XB.JUEGOS.items() if k != "montana_moldeada"}
JUEGOS.update(acrobot=(AC, AC.ConfigAcrobot, AC.MundoAcrobot), atrapar=(AT, AT.ConfigAtrapar, AT.MundoAtrapar))
BANCOS = ("smnist_mir", "pmnist_agem", "pmnist_hlop")
MUNDOS = ("pong", *JUEGOS, "w4", *BANCOS)


def _mundos_nuevos() -> dict:
    return json.loads((RAIZ / "experiments" / "silencio_criterios.json").read_text())["mundos"]


def vida_juego(juego: str, cond: str, s: int, pasos: int | None = None) -> dict:
    mod, cfg, mundo = JUEGOS[juego]
    pasos = pasos or (XB._criterios()[juego] if juego in XB.JUEGOS else _mundos_nuevos()[juego])["pasos_vida"]
    t0 = time.time()
    ag = AgenteCerebro(mod.Interfaz, s, version(cond))
    r = vivir(ag, mundo(cfg(), s), pasos)
    return {"juego": juego, "cond": cond, "semilla": s, "pasos": r["pasos"], "segundos": time.time() - t0,
            "codigo": XB.codigo(), "ep": XB.compactar(r["episodios"]), "spikes_por_paso": r["spikes_por_paso"],
            "sinapsis_por_paso": r["sinapsis_por_paso"], "E_final": r["E_final"],
            "cuenta": {k: float(v) for k, v in ag.red.cuenta.items()}}


def vida_w4(cond: str, s: int) -> dict:
    import examen as EX
    return {**EX._w4({"nombre": cond, "cerebro": PIEZAS[cond]}, s, EX.criterios()), "codigo": XB.codigo()}


def corrida_banco(banco: str, cond: str, s: int) -> dict:
    import exp_externo as XE
    eta = json.loads((RAIZ / "experiments" / "examen_criterios.json").read_text())["externo"]["eta_default"][banco]
    con_sueno = PIEZAS[cond].get("sueno", SUENO["sueno"]) is not None
    hp = {"eta": eta, "eps": 0.3}
    if con_sueno:
        hp.update(json.loads((RAIZ / "experiments" / "examen_sueno_episodios.json").read_text())["externo"]["hp"])
    if "retro" in PIEZAS[cond]:
        hp["retro"] = PIEZAS[cond]["retro"]
    r = XE.correr(banco, "h3c_lo_vm_se" if con_sueno else "h3c_lo_vm", hp, s)
    return {"cond": cond, "segundos": r["cpu_s"], "codigo": XB.codigo(),
            **{k: r[k] for k in ("banco", "aprendiz", "hp", "semilla", "A", "F", "A_diag", "en_linea",
                                 "spikes_por_inferencia")}}


def medidas(mundo: str, r: dict) -> dict:
    """{medida: (valor, binario o None)}, más alto es mejor."""
    if mundo in BANCOS:
        return XF.medidas("externo/" + mundo, r)
    if mundo in ("acrobot", "atrapar"):
        E, u = XB.episodios_de(r), _mundos_nuevos()[mundo]["umbral_retorno"]
        t = paso_hasta(E, u, 100, 2, True)
        return {f"{mundo}_final": (float(media_movil_episodios(E, 100, 2)[-1]), t is not None),
                f"{mundo}_rapidez": (-float(r["pasos"] if t is None else t), t is not None),
                f"{mundo}_spikes": (-r["spikes_por_paso"], None)}
    return XF.medidas(mundo, r)


def correr(mundo: str, conds: list[str], semillas: list[int], d: str = "") -> None:
    for s in semillas:
        for c in conds:
            f = SALIDA / d / mundo / c / f"s{s}.json"
            if f.exists():
                continue
            r = (vida_pong(c, s) if mundo == "pong" else vida_w4(c, s) if mundo == "w4" else
                 corrida_banco(mundo, c, s) if mundo in BANCOS else vida_juego(mundo, c, s))
            XF._guardar(f, r)
            print(mundo, c, s, f"{r['segundos']:.0f}s",
                  " ".join(f"{k}={v[0]:.3g}" for k, v in medidas(mundo, r).items()), flush=True)


def analizar(cand: str, d: str = "", confianza: float = 0.95, margen: float = 0.1) -> dict:
    """Cada medida del candidato contra el default, con los tres resultados de la regla 9."""
    out = {}
    for mundo in MUNDOS:
        M = {c: {int(f.stem[1:]): medidas(mundo, json.loads(f.read_text()))
                 for f in (SALIDA / d / mundo / c).glob("s*.json")} for c in (cand, "default")}
        ss = sorted(set(M[cand]) & set(M["default"]))
        if len(ss) < 2:
            continue
        if cand == "sueno" and not d and mundo == "pong" and len(ss) not in (90, 180):
            print(f"pong: {len(ss)} pares, sin leer: la preinscripción mira solo a los 90 y a los 180")
            continue
        for k in M["default"][ss[0]]:
            a, b = (np.array([M[c][s][k][0] for s in ss]) for c in (cand, "default"))
            out[k] = {"mundo": mundo, "candidato": float(a.mean()),
                      **juicio(a - b, float(b.mean()), margen, confianza)}
    (SALIDA / d / f"resumen_{cand}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for k, v in out.items():
        print(f"{k:24s} n={v['n']:<4d} {v['candidato']:.4g} contra {v['default']:.4g}  {v['diferencia']:+.4g} "
              f"[{v['ic'][0]:+.4g}, {v['ic'][1]:+.4g}]  {v['juicio']}{', gana' if v['gana'] else ''}")
    return out


def ic(x, confianza: float) -> list:
    from scipy import stats
    x = np.asarray(x, float)
    h = float(stats.t.ppf(0.5 + confianza / 2, len(x) - 1)) * float(x.std(ddof=1)) / np.sqrt(len(x))
    return [float(x.mean() - h), float(x.mean() + h)]


def juicio(dif, base: float, margen: float, confianza: float) -> dict:
    """Los tres resultados de la regla 9. dif: candidato - default por semilla, más alto es mejor; base: media del
    default; margen: la fracción del valor del default que importa."""
    lo, hi = ic(dif, confianza)
    m, corte = float(np.mean(dif)), -margen * abs(base)
    v = ("daña" if hi < 0 and m <= corte else "no daña" if lo > corte else "faltan vidas")
    return {"n": len(dif), "default": base, "diferencia": m, "ic": [lo, hi], "confianza": confianza,
            "margen": corte, "juicio": v, "gana": bool(lo > 0)}


def decidir() -> dict:
    cr = json.loads(CRITERIOS.read_text())["sueno_pong"]
    M = {c: {int(f.stem[1:]): XF.medidas("pong", json.loads(f.read_text()))
             for f in (SALIDA / "pong" / c).glob("s*.json")} for c in ("sueno", "sin_sueno")}
    a0, a1 = cr["semillas"]
    ss = sorted(s for s in set(M["sueno"]) & set(M["sin_sueno"]) if a0 <= s < a1)
    out = {"n": len(ss)}
    if len(ss) not in cr["miradas"]:
        print(f"{len(ss)} pares: solo se decide con {cr['miradas']}")
        return out
    for k in ("pong_mundo", "pong_vida", "pong_sesion"):
        a, b = (np.array([M[c][s][k][0] for s in ss]) for c in ("sueno", "sin_sueno"))
        out[k] = juicio(a - b, float(b.mean()), cr["margen"], cr["confianza"])
    XF._guardar(SALIDA / "pong" / f"decision_{len(ss)}.json", out)
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pong")
    a.add_argument("--conds", default="sin_sueno,sueno")
    a.add_argument("--semillas", required=True)
    b = sub.add_parser("correr")
    b.add_argument("mundo", choices=MUNDOS)
    b.add_argument("--conds", required=True)
    b.add_argument("--semillas", required=True)
    e = sub.add_parser("analizar")
    e.add_argument("candidato", choices=list(PIEZAS))
    for x in (b, e):
        x.add_argument("--dir", default="", help="subcarpeta de results/version, por ejemplo piloto")
    sub.add_parser("decidir")
    args = ap.parse_args()
    if args.cmd == "pong":
        correr("pong", args.conds.split(","), XB._rango(args.semillas))
    elif args.cmd == "correr":
        correr(args.mundo, args.conds.split(","), XB._rango(args.semillas), args.dir)
    elif args.cmd == "analizar":
        analizar(args.candidato, args.dir)
    else:
        decidir()


if __name__ == "__main__":
    main()
