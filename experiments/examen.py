"""La configuración de un cerebro, llevada a W4 y a los bancos de imágenes.

condicion_w4        la registra como condición de exp_necesidad y da el diseño de W4 con que se corre
externo_aprendiz    el aprendiz de exp_externo que le corresponde, con la tasa calibrada para cada banco (examen_criterios.json)
"""
from __future__ import annotations

import copy
import inspect
import json
import pathlib
import sys

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RAIZ), str(RAIZ / "experiments")]

from bioelastic.mundo.cerebro import APAGADAS, REPASO_DEFECTO, SUENO_DEFECTO, CerebroTasas, resolver  # noqa: E402

DEFECTO = {k: inspect.signature(CerebroTasas).parameters[k].default for k in ("suficiencia", "ramas", "soltar", "marco", "eta", "explorar", "silencio", "sustento", "retro")}
CRITERIOS = RAIZ / "experiments" / "examen_criterios.json"


def criterios() -> dict:
    return json.loads(CRITERIOS.read_text())


def diseno_w4() -> dict:
    """El diseño de W4 de la prueba formal de 6.14, leído de su archivo (no depende de NECESIDAD)."""
    return json.loads((RAIZ / "results" / "mundo" / "criterios_necesidad_vm.json").read_text())["diseno"]


def condicion_w4(c: dict, nombre: str = "examen_w4") -> dict:
    """Registra la configuración como condición de exp_necesidad y devuelve el diseño de W4 con que se corre."""
    import exp_necesidad as XN
    d = copy.deepcopy(diseno_w4())
    cer = dict(c["cerebro"])
    # el default de CerebroTasas
    spec = {"periodo_critico": "crianza", "salida": "logodds", "modos": "eps_modos", "sueno": "defecto", **DEFECTO}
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


def hp_sueno() -> dict:
    """El sueño del default en la red de los bancos: lo mismo, menos los ratos seguros, que son del mundo."""
    return {k: v for k, v in SUENO_DEFECTO.items() if k not in ("seguro", "bloque", "repasos_por_paso")}


def externo_aprendiz(c: dict, banco: str, cr: dict) -> tuple[str, dict] | None:
    """El aprendiz de exp_externo.py que corresponde a la configuración, o None si no tiene
    equivalente. La tasa por defecto es la del default calibrada para cada banco."""
    cer = resolver({"salida": "logodds", "modos": 0.3, "rala": 0, "rala_activas": 16, "sueno": "defecto", **DEFECTO, **c["cerebro"]})
    # sin acción no hay suficiencia, ramas, hábito ni marco, ni horizonte, ni camino que repasar: de la red entera queda el repaso, que con ramas se reparte en la vigilia
    entera = bool(cer["ramas"])
    for k in ("soltar_por", "marco_rama", "logro", "reparte_sabe", *APAGADAS):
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
