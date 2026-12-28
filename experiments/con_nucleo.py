"""Las vidas de los corredores con el núcleo en Rust (README 4.4), en el mismo formato de caché que en Python.

`exp_curiosidad` usa `juego` y `pong8`; `exp_factorial` y `exp_version`, `vida` directamente. Con BIOELASTIC_NUCLEO=0 en el entorno, o si el mundo o la
condición no están en el núcleo, devuelven None y el corredor sigue con la referencia. El núcleo repite la referencia bit a bit con
OPENBLAS_CORETYPE=Haswell y OPENBLAS_NUM_THREADS=1, puestos antes de importar NumPy: `preparar_entorno` en la primera línea del corredor. W4
y los desafíos los corren exp_necesidad y exp_desafios con la misma variable.
"""
from __future__ import annotations

import os
import time

ENTORNO = {"OPENBLAS_CORETYPE": "Haswell", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}


def preparar_entorno() -> None:
    import sys
    if "numpy" in sys.modules and any(os.environ.get(k) != v for k, v in ENTORNO.items()):
        raise RuntimeError("con_nucleo.preparar_entorno() va antes de importar NumPy")
    os.environ.update(ENTORNO)
    os.environ.setdefault("BIOELASTIC_NUCLEO", "1")


def activo() -> bool:
    return os.environ.get("BIOELASTIC_NUCLEO") == "1" and all(os.environ.get(k) == v for k, v in ENTORNO.items())


def vida(mundo: str, version: str, semilla: int, pasos: int, serie: int = 0, cfg=None, explorar_azar: int | None = None) -> dict | None:
    """La vida de esa versión (pong.VERSIONES) en el núcleo, con el tiempo que llevó; None si el núcleo no la tiene."""
    if not activo():
        return None
    from bioelastic.mundo import nucleo
    try:
        p = nucleo.pedido(mundo, semilla, pasos, version=version, cfg=cfg, serie=serie, explorar_azar=explorar_azar)
    except (nucleo.SinNucleo, KeyError):         # KeyError: el mundo no está
        return None
    t0, c0 = time.time(), time.process_time()
    r = nucleo.vidas([p], hilos=1)[0]
    return {**r, "segundos": time.time() - t0, "cpu_s": time.process_time() - c0}


def juego(mundo: str, cond: str, version: str, semilla: int, pasos: int, serie: int, codigo: str, explorar_azar: int | None = None) -> dict | None:
    """Lo que devuelve exp_curiosidad.vida_juego. Las ocultas saturadas y la sonda de Breakout, que solo describen,
    no las cuenta el núcleo."""
    r = vida(mundo, version, semilla, pasos, serie, explorar_azar=explorar_azar)
    if r is None:
        return None
    from exp_bateria import compactar
    return {"juego": mundo, "cond": cond, "semilla": semilla, "pasos": r["pasos"], "segundos": r["segundos"], "cpu_s": r["cpu_s"],
            "codigo": codigo, "motor": "nucleo", "ep": compactar(r["episodios"]), "spikes_por_paso": r["spikes_por_paso"],
            "sinapsis_por_paso": r["sinapsis_por_paso"], "E_final": r["E_final"], "serie": r["serie"], "saturadas": None,
            "cuenta": {k: float(v) for k, v in r["cuenta"].items()}, **({"sonda": {}} if mundo == "breakout" else {})}


def pong8(cond: str, version: str, semilla: int, pasos: int, fija: int, sesion: int, cfg, serie: int, codigo: str) -> dict | None:
    """Lo que devuelve exp_curiosidad.vida_pong, sin la sonda ni las ocultas saturadas, que solo describen."""
    r = vida("pong", version, semilla, pasos, serie, cfg)
    if r is None:
        return None
    import numpy as np
    from bioelastic.mundo import pong as PG
    from exp_pong import metricas_evolucion, recortar
    filas = [list(v) for v in r["serie"]]
    tasas = [v[1] / (v[1] + v[2]) if v[1] + v[2] else float("nan") for v in filas]
    nf = sum(1 for v in filas if v[0] <= fija)
    out = {"mundo": "pong8", "cond": cond, "semilla": semilla, "pasos": r["pasos"], "pasos_fija": fija, "segundos": r["segundos"],
           "cpu_s": r["cpu_s"], "codigo": codigo, "motor": "nucleo", "sesion": PG.metricas(recortar(r, sesion)),
           "vida": PG.metricas(recortar(r, fija), corte=0.8), "serie": filas, "tasas": tasas[:nf],
           "spikes_por_paso": r["spikes_por_paso"], "sinapsis_por_paso": r["sinapsis_por_paso"], "E_final": r["E_final"],
           "saturadas": None,
           "spikes_fija": float(np.mean([v[3] for v in filas if v[0] <= fija])) if nf else r["spikes_por_paso"],
           "evolucion": metricas_evolucion(r, fija) if pasos > fija else {},
           "cuenta": {k: float(v) for k, v in r["cuenta"].items()}, "sonda": {}}
    if out["evolucion"]:
        out["evolucion"]["spikes_por_paso"] = float(np.mean([v[3] for v in filas if v[0] > fija]))
    return out


class _Vivida:
    """Lo que los corredores leen del agente después de la vida: la cuenta del cerebro."""

    def __init__(self, cuenta: dict):
        self.red = self
        self.cuenta = cuenta


def _caro(cfg, cobro: float):
    from dataclasses import replace
    return replace(cfg, por_spike=cfg.por_spike * cobro, por_sinapsis=cfg.por_sinapsis * cobro)


def de_la_bateria(juego: str, version_de, cond: str, semilla: int, pasos: int | None, cobro: float = 1.0) -> dict | None:
    """Lo que devuelven exp_version.vida_pong (juego «pong») y exp_factorial.vida_juego, armado por esas mismas funciones: acá solo se
    cambia quién vive la vida. `version_de` registra la condición y da su versión. cobro: por cuánto se multiplican el precio de un spike y el
    de una sinapsis en el mundo."""
    from dataclasses import replace
    import exp_bateria as XB
    import exp_factorial as XF
    import exp_pong as XP
    import exp_version as XV
    v = version_de(cond)
    if juego == "pong":
        pc = XP._criterios()
        cfg = _caro(replace(XP.ConfigPong(), evolucion_desde=pc["evolucion_desde"]), cobro)
        r = vida("pong", v, semilla, pasos or pc["pasos_vida_evolucion"], XP.VENTANA_SERIE, cfg)
        mod, quien, correr = XP, XP, "jugar"
    else:
        r = vida(juego, v, semilla, pasos or XB._criterios()[juego]["pasos_vida"], cfg=_caro(XB.JUEGOS[juego]["cfg"](), cobro) if cobro != 1.0 else None)
        mod, quien, correr = XB, XF, "vivir"
    if r is None:
        return None
    antes = mod.fabrica, getattr(quien, correr)
    mod.fabrica = lambda *a, **k: _Vivida(r["cuenta"])
    setattr(quien, correr, lambda *a, **k: r)
    try:
        out = XV.vida_pong(cond, semilla, pasos) if juego == "pong" else XF.vida_juego(juego, cond, semilla, pasos, observar=False)
    finally:
        mod.fabrica = antes[0]
        setattr(quien, correr, antes[1])
    return {**out, "segundos": r["segundos"], "cpu_s": r["cpu_s"], "motor": "nucleo"}
