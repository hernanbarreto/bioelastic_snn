"""Examen único de la red (README 5.9): una configuración del cerebro contra el default vigente en toda
la batería, con presupuesto corto y fijo.

Mundos y medidas (cada una «más alto es mejor»; el binario alimenta el McNemar de la regla simétrica):

  pong_sesion   Pong, sesión comparable con DishBrain (10 000 pasos): golpes por peloteo en los minutos
                6 a 20; binario: tasa de golpe sobre el percentil 95 del azar (6.19)
  pong_vida     Pong, vida de 50 000 pasos con dificultad fija: tasa de golpe final; binario: llega a 0.9
  pong_mundo    Pong, mundo que evoluciona (50 000 a 150 000): nivel final; binario: nivel >= 10
  breakout      Breakout de MinAtar, 200 000 pasos: ladrillos por episodio (últimos 100); binario: llega a 3
  montana       MountainCar con el premio escaso, 100 000 pasos: retorno (últimos 100); binario: -160
  carro         CartPole, 50 000 pasos: pasos en pie (últimos 100); binario: 110
  w4            W4 (6.10, el diseño de la prueba de la velocidad por modo), 30 000 pasos, los criterios
                de la regla 8: vida, anticipación y balance por paso del libro de energía; binario: vive
                los 30 000 pasos
  externo       los tres bancos externos de una pasada (9.1): acierto en línea (sin binario)

Con la regla simétrica de 5.2, pareada por semilla contra el default en las mismas semillas, cada medida
mejora, empata o empeora; un mundo mejora si alguna medida mejora y ninguna empeora, y empeora si
alguna empeora. Juicio: «empeora» si empeora algún mundo; «inducida» si mejora un solo mundo; «general»
si mejora dos o más y no empeora ninguno; «sin efecto» si todo empata. Toda corrección futura se juzga
con este examen: si mejora un solo juego, se la considera inducida y no entra. Además, contra las
referencias de RL ya medidas en cada banco (DQN, A2C, PPO, AC(lambda)), sin parear (t de Welch).

Configuración (JSON, por argumento o archivo): {"nombre": ..., "cerebro": {kwargs de CerebroTasas sobre
el default}, "externo": {"aprendiz": ..., "hp": {...}} (opcional)}. El cerebro vacío es el default. En
los bancos externos, si no se da "externo", se deriva de salida, modos y rala, con la tasa del default
calibrada para cada banco; otras claves del cerebro no tienen equivalente y el banco queda «no aplica».

    python experiments/examen.py correr '{"nombre": "sin_modos", "cerebro": {"modos": 0.0, "eta": 0.1}}'
    python experiments/examen.py correr config.json [--semillas 5] [--mundos breakout,montana]
    python experiments/examen.py informe NOMBRE

Semillas registradas en `experiments/examen_criterios.json`, separadas de todas las ya usadas. Caché por
mundo y semilla en `results/examen/<nombre>/`; el default se corre una vez y queda en caché.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import os
import pathlib
import sys
import time

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "experiments"))

from bioelastic.mundo.cerebro import DEFECTO_030, DEFECTO_050, REPASO_DEFECTO, SUENO_DEFECTO, CerebroTasas, resolver  # noqa: E402
from bioelastic.mundo.pong import BASE, VERSIONES  # noqa: E402

DEFECTO = {k: inspect.signature(CerebroTasas).parameters[k].default for k in DEFECTO_030}

CRITERIOS = RAIZ / "experiments" / "examen_criterios.json"
SALIDA = RAIZ / "results" / "examen"
MUNDOS = ("pong", "breakout", "montana", "carro", "w4", "externo")


def criterios() -> dict:
    return json.loads(CRITERIOS.read_text())


# ------------------------------------------------------------------ configuración
def leer_config(arg: str) -> dict:
    p = pathlib.Path(arg)
    c = json.loads(p.read_text()) if p.exists() else json.loads(arg)
    if "nombre" not in c:
        raise ValueError("la configuración necesita un nombre")
    c.setdefault("cerebro", {})
    return c


def huella(c: dict) -> str:
    return hashlib.sha256(json.dumps({k: c.get(k) for k in ("cerebro", "externo")}, sort_keys=True).encode()).hexdigest()[:12]


def registrar_version(c: dict) -> str:
    """La configuración entra a pong.VERSIONES en este proceso (sin tocar el código): la usan Pong y los
    juegos de la batería."""
    nombre = "default" if not c["cerebro"] else f"examen_{c['nombre']}"
    if nombre != "default":
        VERSIONES[nombre] = dict(c["cerebro"])
    return nombre


def _carpeta(c: dict) -> pathlib.Path:
    d = SALIDA / c["nombre"]
    d.mkdir(parents=True, exist_ok=True)
    f = d / "config.json"
    h = huella(c)
    if f.exists():
        prev = json.loads(f.read_text())
        if prev.get("huella") != h:
            raise ValueError(f"results/examen/{c['nombre']} ya tiene otra configuración: usá otro nombre")
    else:
        f.write_text(json.dumps({**c, "huella": h}, indent=1))
    return d


def _guardar(f: pathlib.Path, d: dict):
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, default=float))
    os.replace(tmp, f)


# ------------------------------------------------------------------ mundos
def _pong(version: str, s: int, cr: dict) -> dict:
    import exp_pong as XP
    pc = json.loads((RAIZ / "experiments" / "pong_criterios.json").read_text())
    p = cr["pong"]
    r = XP.una_vida(version, s, p["pasos_vida_evolucion"], pc["pasos_sesion"], False,
                    desde=p["evolucion_desde"], fija=p["pasos_vida"])
    u, q95, nb = pc["criterio_tasa"], pc["azar_tasa_resto_p95"], pc["nivel_binario"]
    return {
        "pong_sesion": {"valor": r["sesion"]["resto"]["largo_medio"], "binario": r["sesion"]["resto"]["tasa_golpe"] > q95},
        "pong_vida": {"valor": r["vida"]["resto"]["tasa_golpe"], "binario": XP.llega(r, u)},
        "pong_mundo": {"valor": float(r["evolucion"].get("nivel_final", 0)),
                       "binario": r["evolucion"].get("nivel_final", 0) >= nb},
        "segundos": r["segundos"]}


def _juego(juego: str, version: str, s: int, cr: dict) -> dict:
    import exp_bateria as XB
    cb = XB._criterios()
    r = XB.una_vida(juego, version, s, cb[juego]["pasos_vida"])
    m = XB.metricas_vida(juego, r, cb)
    return {juego: {"valor": m["final"], "binario": m["llega"]}, "segundos": r["segundos"]}


def diseno_w4() -> dict:
    """El diseño de W4 de la prueba formal de 6.14, leído de su archivo (no depende de NECESIDAD)."""
    return json.loads((RAIZ / "results" / "mundo" / "criterios_necesidad_vm.json").read_text())["diseno"]


def condicion_w4(c: dict, nombre: str = "examen_w4") -> dict:
    """Registra la configuración como condición de exp_necesidad y devuelve el diseño de W4 con que se corre."""
    import exp_necesidad as XN
    d = copy.deepcopy(diseno_w4())
    cer = dict(c["cerebro"])
    # el default de CerebroTasas, o el que fijó base_anterior en este proceso
    spec = {"periodo_critico": "crianza", "salida": "logodds", "modos": "eps_modos", "sueno": "defecto", **DEFECTO, **BASE}
    plast = cer.pop("plasticidad", "completa")
    comp = cer.pop("compuerta", "alostatica_informacion")
    for k in ("tau", "kappa", "theta", "delta", "tau_lento"):
        if k in cer:
            d[k] = cer.pop(k)
    if "ocultas" in cer:
        d["ocultas"] = list(cer.pop("ocultas"))
    if "amp" in cer:
        d["red_tasas"]["amp"] = cer.pop("amp")
    if "periodo_critico" in cer:
        spec["periodo_critico"] = cer.pop("periodo_critico")
    spec.update(cer)
    XN.CONDICIONES[nombre] = (plast, comp, spec)
    return d


def _w4(c: dict, s: int, cr: dict) -> dict:
    import exp_necesidad as XN
    d = condicion_w4(c)
    t0 = time.time()
    r = XN.vida("examen_w4", s, d)
    H = d["horizonte"]
    return {"w4_vida": {"valor": float(r["vida"]), "binario": r["vida"] >= H},
            "w4_anticipacion": {"valor": float(r["pred_real_acierto"]), "binario": r["vida"] >= H},
            "w4_balance": {"valor": float(r["balance_por_paso"]), "binario": r["vida"] >= H},
            "segundos": time.time() - t0}


def hp_sueno() -> dict:
    """El sueño del default en la red de los bancos: lo mismo, menos los ratos seguros, que son del mundo."""
    return {k: v for k, v in SUENO_DEFECTO.items() if k not in ("seguro", "bloque", "repasos_por_paso")}


def externo_aprendiz(c: dict, banco: str, cr: dict) -> tuple[str, dict] | None:
    """El aprendiz de exp_externo.py que corresponde a la configuración, o None si no tiene
    equivalente. La tasa por defecto es la del default calibrada para cada banco."""
    cer = resolver({"salida": "logodds", "modos": 0.3, "rala": 0, "rala_activas": 16, "sueno": "defecto", **DEFECTO, **BASE, **c["cerebro"]})
    # sin acción no hay suficiencia, ramas, hábito ni marco, ni horizonte, ni camino que repasar: de la red entera queda el repaso, que con ramas se reparte en la vigilia
    entera = bool(cer["ramas"])
    for k in ("soltar_por", "marco_rama", "logro", "reparte_sabe", *DEFECTO_050):
        cer.pop(k, None)
    vuelta = {} if cer["retro"] is None else {"retro": cer["retro"]}
    eta = cr["externo"]["eta_default" if vuelta else "eta_030"][banco]
    if "externo" in c:
        hp = dict(c["externo"].get("hp", {}))
        hp.setdefault("eta", eta)
        return c["externo"]["aprendiz"], hp
    # en los bancos no hay acción: explorar, silencio y sustento no tienen nada que hacer
    extra = set(cer) - {"salida", "modos", "rala", "rala_activas", "sueno", *DEFECTO}
    if extra:
        return None
    if cer["sueno"]:
        # el sueño del default tiene su red en los bancos; otro sueño, o el sueño con otra red, no
        if cer["sueno"] != (REPASO_DEFECTO if entera else SUENO_DEFECTO) or cer["salida"] != "logodds" or not cer["modos"] > 0 or cer["rala"] > 0:
            return None
        return "h3c_lo_vm_go" if entera else "h3c_lo_vm_se", {"eta": eta, "eps": cer["modos"], **vuelta, **hp_sueno()}
    nombre = "h3c" + ("_lo" if cer["salida"] == "logodds" else "") + ("_vm" if cer["modos"] > 0 else "") + \
        ("_ra" if cer["rala"] > 0 else "")
    if vuelta and nombre != "h3c_lo_vm":
        return None
    hp = {"eta": eta, **vuelta}
    if cer["modos"] > 0:
        hp["eps"] = cer["modos"]
    if cer["rala"] > 0:
        hp.update(N=cer["rala"], k=cer["rala_activas"])
    nombre = {"h3c_lo_vm_ra": "h3c_lo_vm_ra", "h3c_lo_vm": "h3c_lo_vm", "h3c_lo": "h3c_lo", "h3c": "h3c"}.get(nombre)
    return (nombre, hp) if nombre else None


def _externo(c: dict, banco: str, s: int, cr: dict) -> dict | None:
    import exp_externo as XE
    ap = externo_aprendiz(c, banco, cr)
    if ap is None:
        return None
    r = XE.correr(banco, ap[0], ap[1], s)
    return {f"externo_{banco}": {"valor": r["en_linea"], "binario": None}, "aprendiz": ap, "segundos": r["cpu_s"]}


def correr(c: dict, semillas: int | None = None, mundos=MUNDOS) -> pathlib.Path:
    cr = criterios()
    d = _carpeta(c)
    version = registrar_version(c)
    for mundo in mundos:
        if mundo == "externo":
            for banco, n in cr["externo"]["semillas_por_banco"].items():
                for s in cr["semillas"][:semillas or n]:
                    f = d / "externo" / banco / f"s{s}.json"
                    if f.exists():
                        continue
                    r = _externo(c, banco, s, cr)
                    _guardar(f, r if r is not None else {"no_aplica": True})
                    print(c["nombre"], banco, s, flush=True)
            continue
        for s in cr["semillas"][:semillas or cr["semillas_por_mundo"]]:
            f = d / mundo / f"s{s}.json"
            if f.exists():
                continue
            if mundo == "pong":
                r = _pong(version, s, cr)
            elif mundo == "w4":
                r = _w4(c, s, cr)
            else:
                r = _juego(mundo, version, s, cr)
            r["codigo"] = _codigo()
            _guardar(f, r)
            print(c["nombre"], mundo, s, {k: v["valor"] for k, v in r.items() if isinstance(v, dict)}, flush=True)
    return d


def _codigo() -> str:
    from exp_bateria import codigo
    return codigo()


# ------------------------------------------------------------------ comparación
def _cargar(d: pathlib.Path) -> dict:
    """{medida: {semilla: {valor, binario}}}"""
    out: dict = {}
    for f in d.rglob("s*.json"):
        r = json.loads(f.read_text())
        if r.get("no_aplica"):
            continue
        s = int(f.stem[1:])
        for k, v in r.items():
            if isinstance(v, dict) and "valor" in v:
                out.setdefault(k, {})[s] = v
    return out


def _ic(x) -> list:
    from scipy import stats
    x = np.asarray(x, float)
    if len(x) < 2:
        return [float("nan"), float("nan")]
    h = float(stats.t.ppf(0.975, len(x) - 1)) * float(x.std(ddof=1)) / np.sqrt(len(x))
    return [float(x.mean() - h), float(x.mean() + h)]


def comparar_pareado(A: dict, B: dict) -> dict | None:
    """Regla simétrica de 5.2 (la de Pong y la batería): diferencia pareada con IC 95 % y McNemar exacto
    unilateral en las dos direcciones sobre el binario, si lo hay."""
    from scipy import stats
    ss = sorted(set(A) & set(B))
    if not ss:
        return None
    dif = np.array([A[s]["valor"] - B[s]["valor"] for s in ss], float)
    lo, hi = _ic(dif) if len(ss) > 1 else [float(dif[0])] * 2
    if len(ss) > 1 and np.allclose(dif, dif[0]):
        lo = hi = float(dif[0])
    x = y = 0
    pa = pb = 1.0
    if A[ss[0]].get("binario") is not None:
        ba = np.array([bool(A[s]["binario"]) for s in ss])
        bb = np.array([bool(B[s]["binario"]) for s in ss])
        x, y = int((ba & ~bb).sum()), int((~ba & bb).sum())
        if x + y:
            pa = float(stats.binomtest(x, x + y, 0.5, alternative="greater").pvalue)
            pb = float(stats.binomtest(y, x + y, 0.5, alternative="greater").pvalue)
    v = "empata"
    if lo > 0 and pb >= 0.05:
        v = "mejora"
    elif hi < 0 and pa >= 0.05:
        v = "empeora"
    return {"n": len(ss), "candidato": float(np.mean([A[s]["valor"] for s in ss])),
            "default": float(np.mean([B[s]["valor"] for s in ss])), "diferencia": float(dif.mean()),
            "ic95": [lo, hi], "mcnemar_solo_candidato": x, "mcnemar_solo_default": y, "veredicto": v}


def comparar_welch(A: list, ref: list) -> dict:
    from scipy import stats
    a, b = np.asarray(A, float), np.asarray(ref, float)
    d = a.mean() - b.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)) if len(a) > 1 and len(b) > 1 else float("nan")
    h = float(stats.t.ppf(0.975, len(a) + len(b) - 2)) * se if se == se else float("nan")
    v = "empata" if not (h == h) else ("mejor" if d - h > 0 else "peor" if d + h < 0 else "empata")
    return {"referencia": float(b.mean()), "n_referencia": len(b), "diferencia": float(d), "ic95": [d - h, d + h],
            "veredicto": v}


def referencias_rl(cr: dict) -> dict:
    """Las referencias de RL ya medidas en cada banco (valores por semilla de medición)."""
    out: dict = {}
    pc = json.loads((RAIZ / "experiments" / "pong_criterios.json").read_text())
    dp = RAIZ / "results" / "pong" / "medicion"
    for rl in ("dqn", "a2c", "ppo"):
        R = [json.loads(f.read_text()) for f in sorted((dp / rl).glob("s*.json"))] if (dp / rl).exists() else []
        if not R:
            continue
        out.setdefault("pong_sesion", {})[rl] = [r["sesion"]["resto"]["largo_medio"] for r in R]
        out.setdefault("pong_vida", {})[rl] = [r["vida"]["resto"]["tasa_golpe"] for r in R]
        ev = [r["evolucion"]["nivel_final"] for r in R if r.get("evolucion")]
        if ev:
            out.setdefault("pong_mundo", {})[rl] = ev
    del pc
    import exp_bateria as XB
    cb = XB._criterios()
    for juego in ("breakout", "montana", "carro"):
        dj = RAIZ / "results" / "juegos" / juego / "medicion"
        for rl in ("dqn", "acl"):
            fs = sorted((dj / rl).glob("s*.json")) if (dj / rl).exists() else []
            if fs:
                out.setdefault(juego, {})[rl] = [XB.metricas_vida(juego, json.loads(f.read_text()), cb)["final"]
                                                 for f in fs]
    return out


def informe(nombre: str) -> dict:
    cr = criterios()
    d = SALIDA / nombre
    c = json.loads((d / "config.json").read_text())
    A = _cargar(d)
    # las configuraciones examinadas antes de la versión 0.3.0 se comparan con el default de entonces («contra»)
    B = _cargar(SALIDA / c.get("contra", "default")) if nombre != "default" else A
    refs = referencias_rl(cr)
    filas = {}
    for med in sorted(A):
        fila = {"mundo": med.split("_")[0], "candidato_ic95": _ic([v["valor"] for v in A[med].values()]),
                "candidato": float(np.mean([v["valor"] for v in A[med].values()])), "n": len(A[med])}
        if nombre != "default" and med in B:
            fila["contra_default"] = comparar_pareado(A[med], B[med])
        if med in refs:
            fila["contra_rl"] = {rl: comparar_welch([v["valor"] for v in A[med].values()], vals)
                                 for rl, vals in refs[med].items()}
        filas[med] = fila
    mundos = {}
    for med, f in filas.items():
        v = (f.get("contra_default") or {}).get("veredicto")
        if v is None:
            continue
        m = mundos.setdefault(f["mundo"], [])
        m.append(v)
    estado = {m: ("empeora" if "empeora" in vs else "mejora" if "mejora" in vs else "empata") for m, vs in mundos.items()}
    mej = [m for m, e in estado.items() if e == "mejora"]
    emp = [m for m, e in estado.items() if e == "empeora"]
    juicio = ("empeora" if emp else "general" if len(mej) >= 2 else "inducida" if len(mej) == 1 else "sin efecto")
    out = {"nombre": nombre, "config": c, "mundos": estado, "mejora_en": mej, "empeora_en": emp,
           "juicio": juicio if nombre != "default" else None, "medidas": filas}
    (d / "informe.json").write_text(json.dumps(out, indent=1, default=float))
    (d / "informe.md").write_text(markdown(out))
    return out


def _f(x, k=3) -> str:
    return "—" if x is None or x != x else f"{x:.{k}g}"


def markdown(out: dict) -> str:
    L = [f"# Examen: {out['nombre']}", "",
         f"Configuración: `{json.dumps(out['config'].get('cerebro', {}), sort_keys=True)}`", ""]
    if out["juicio"]:
        L += [f"Juicio: **{out['juicio']}**. Mejora en: {', '.join(out['mejora_en']) or 'ninguno'}. "
              f"Empeora en: {', '.join(out['empeora_en']) or 'ninguno'}.", ""]
    L += ["| Medida | n | Candidato [IC 95 %] | Default | Diferencia [IC 95 %] | McNemar | Veredicto | Contra RL |",
          "|---|---|---|---|---|---|---|---|"]
    for med, f in out["medidas"].items():
        cd = f.get("contra_default") or {}
        rl = "; ".join(f"{k} {_f(v['referencia'])} ({v['veredicto']})" for k, v in (f.get("contra_rl") or {}).items())
        ic = f["candidato_ic95"]
        L.append(f"| {med} | {f['n']} | {_f(f['candidato'])} [{_f(ic[0])}, {_f(ic[1])}] | {_f(cd.get('default'))} | "
                 f"{_f(cd.get('diferencia'))} [{_f((cd.get('ic95') or [None])[0])}, {_f((cd.get('ic95') or [None, None])[1])}] | "
                 f"{cd.get('mcnemar_solo_candidato', '—')} contra {cd.get('mcnemar_solo_default', '—')} | "
                 f"{cd.get('veredicto', '—')} | {rl or '—'} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("correr")
    a.add_argument("config", help="JSON o archivo con {nombre, cerebro, externo}")
    a.add_argument("--semillas", type=int, default=None, help="cuántas semillas registradas usar (ampliar)")
    a.add_argument("--mundos", default=",".join(MUNDOS))
    a.add_argument("--sin_default", action="store_true", help="no correr el default en las mismas semillas")
    b = sub.add_parser("informe")
    b.add_argument("nombre")
    args = ap.parse_args()
    if args.cmd == "correr":
        c = leer_config(args.config)
        mundos = tuple(args.mundos.split(","))
        if c["cerebro"] or "externo" in c:
            if not args.sin_default:
                correr({"nombre": "default", "cerebro": {}}, args.semillas, mundos)
        correr(c, args.semillas, mundos)
        out = informe(c["nombre"])
        print((SALIDA / c["nombre"] / "informe.md").read_text())
        print(json.dumps({"juicio": out["juicio"], "mundos": out["mundos"]}, indent=1))
    else:
        out = informe(args.nombre)
        print((SALIDA / args.nombre / "informe.md").read_text())


if __name__ == "__main__":
    main()
