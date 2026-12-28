"""El default 0.5.0 (README 6.41): la red entera. El 0.4.0 se reproduce con DEFECTO_040."""
import pathlib
import sys

import numpy as np
import pytest

from bioelastic.mundo import atrapar, breakout, buscar, carro
from bioelastic.mundo import desafios as D
from bioelastic.mundo import pong as P
from bioelastic.mundo.agente import Agente
from bioelastic.mundo.cerebro import DEFECTO_040, RECUERDOS, REPASO_DEFECTO, SUENO_DEFECTO, con_cuerpo, resolver
from bioelastic.mundo.juegos import AgenteCerebro

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
CLAVES = ("suficiencia", "ramas", "sueno", "soltar", "soltar_por", "marco", "marco_rama")


def test_el_default_es_la_red_medida():
    """La misma configuración que entera_got_mej_dsp, en cada cuerpo."""
    import exp_desafios as X
    from bioelastic.mundo import nucleo
    for mundo, opuestos in (("juegos", ((0, 2),)), ("carro", ((0, 1),)), ("w4", ())):
        assert nucleo.config_cerebro(con_cuerpo({}, opuestos)) == nucleo.config_cerebro(X.con_cuerpo(X.CONDICIONES["entera_got_mej_dsp"], mundo))


def test_va_junta_o_no_va():
    on = resolver({"marco_ejes": ((0, 2),)})
    assert on["ramas"] == RECUERDOS and on["suficiencia"] and on["sueno"] == REPASO_DEFECTO and on["soltar"] and on["marco"] and on["marco_rama"]
    off = {"suficiencia": None, "ramas": 0, "sueno": SUENO_DEFECTO, "soltar": 0.0, "marco": 0.0}
    for pide in (dict(ramas=0), dict(suficiencia=True), dict(plasticidad="reservorio"), dict(consolidacion={"variables": 2}), dict(marco=6.0),
                 dict(sueno=SUENO_DEFECTO), dict(sin=("reactivacion",)), DEFECTO_040):
        r = resolver({"marco_ejes": None if "marco" in pide else ((0, 2),), **pide})
        assert {k: r[k] for k in off if k not in pide} == {k: v for k, v in off.items() if k not in pide}, pide
        assert not r["marco_rama"]


def test_el_cuerpo_dice_que_actos_se_oponen_y_el_que_no_dice_no_tiene_marco():
    pares = {atrapar: ((0, 2),), breakout: ((0, 2),), carro: ((0, 1),), buscar: ((1, 2), (3, 4))}
    for m, ejes in pares.items():
        assert m.Interfaz.OPUESTOS == ejes
        assert tuple(AgenteCerebro(m.Interfaz, 0).red.ejes.ejes) == ejes
    assert P.AgentePong(P.ConfigPong(), 0).red.ejes.ejes == [(0, 2)] and D.agente(0).red.ejes.ejes == [(0, 2)]

    class Muda(atrapar.Interfaz):
        OPUESTOS = ()
    red, w4 = AgenteCerebro(Muda, 0).red, Agente(semilla=0).red
    for r in (red, w4):
        assert r.ejes is None and r.ram is not None and r.rho > 0
    assert con_cuerpo({"marco": 6.0}, ((0, 2),)) == {"marco": 6.0}         # el experimento manda


@pytest.mark.parametrize("version, base", [("v040", None), ("default", "0.4.0")])
def test_la_0_4_0_no_lleva_las_piezas_nuevas(version, base):
    if base:
        P.base_anterior(base)
    try:
        r = P.AgentePong(P.ConfigPong(), 0, version).red
    finally:
        P.BASE.clear()
    assert r.ram is None and r.suf is None and r.ejes is None and r.rho == 0.0 and r.sn is not None and not r.goteo
    assert r.w_exp == 1000.0 and r.prof is not None and r.red.eta == 0.1


def test_el_default_vive_en_python_y_usa_sus_piezas():
    ag, m = D.agente(3), D.MundoDesafios([{"juego": "atrapar", "pasos": 5200}], 3)
    o = m.observar()
    while not m.fin:
        o = m.paso(ag.paso(o), ag.spikes, ag.sinapsis)
    r = ag.red
    assert np.isfinite(r.W_a.w).all() and r.ejes.visto.sum() > 0 and r.cuenta["syn_ramas"] > 0 and r.gana + r.pierde > 0
