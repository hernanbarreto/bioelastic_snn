"""El default 0.4.0 (README 6.37), con DEFECTO_040: la vuelta aprende y la red explora. El 0.3.0 se reproduce con DEFECTO_030."""
import pathlib
import sys

import numpy as np
import pytest

from bioelastic.mundo import pong as P
from bioelastic.mundo.agente import Agente
from bioelastic.mundo.cerebro import DEFECTO_030, DEFECTO_040, SUENO_DEFECTO, CerebroTasas, resolver
from bioelastic.mundo.genoma import Genoma

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
G = Genoma.defecto().valores()
V04 = dict(explorar=1000.0, silencio=True, sustento=True, retro=0.0, eta=0.1)


def cerebro(**kw):
    return CerebroTasas(10, 3, G, np.random.default_rng(0), sentidos=np.arange(8), **{**DEFECTO_040, **kw})


def columna(c):
    """Cuánto pasa cada unidad de la oculta 2 lo que recibe de su par de abajo, al nacer."""
    return float(np.mean(np.diag(c.red.W[2])))


def test_el_0_4_0_es_lo_que_se_midio():
    import json
    import version04 as V
    assert V.C["brazos"]["v04"] == V04
    c = cerebro()
    assert c.prof is not None and columna(c) < 0.3 and c.w_exp == 1000.0 and c.silencio and c.sustento
    assert c.red.eta == 0.1 and c.sn is not None
    assert json.dumps(DEFECTO_030, sort_keys=True) == json.dumps(dict(DEFECTO_040, eta=0.3, explorar=0.0, silencio=False, sustento=False, retro=None), sort_keys=True)


@pytest.mark.parametrize("version, base", [("v030", None), ("default", "0.3.0"), ("sin_sueno", None), ("default", "0.2.0")])
def test_las_versiones_anteriores_no_llevan_las_piezas_nuevas(version, base):
    if base:
        P.base_anterior(base)
    try:
        red = P.AgentePong(P.ConfigPong(), 0, version).red
    finally:
        P.BASE.clear()
    assert red.prof is None and red.w_exp == 0.0 and red.red.eta == 0.3
    assert (red.sn is None) == (version == "sin_sueno" or base == "0.2.0")


def test_w4_sigue_al_default_y_a_la_base():
    import examen as EX
    import exp_necesidad as XN
    P.base_anterior("0.4.0")
    try:
        d = EX.condicion_w4({"cerebro": {}}, "p04")
    finally:
        P.BASE.clear()
    args = XN.fabrica("p04", 0, d, 4).args
    spec = XN.CONDICIONES["p04"][2]
    assert {k: spec[k] for k in V04} == V04 and resolver(args)["sueno"] == SUENO_DEFECTO and args["ramas"] == 0
    assert {k: args[k] for k in V04} == V04
    P.base_anterior("0.3.0")
    try:
        EX.condicion_w4({"cerebro": {}}, "p03")
    finally:
        P.BASE.clear()
    assert {k: XN.CONDICIONES["p03"][2][k] for k in DEFECTO_030} == DEFECTO_030


def test_profundidad_manda_y_el_agente_congelado_no_explora():
    assert columna(cerebro(profundidad={})) > 0.7
    assert cerebro(plasticidad="reservorio", explorar=0.0, silencio=False, sustento=False).prof is None
    red = Agente(semilla=0, congelado=True).red
    assert red.prof is None and red.w_exp == 0.0
