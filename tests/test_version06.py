"""El default 0.6.0, con DEFECTO_060 (registro 6.43): la red entera con un horizonte que sale de su experiencia y el repaso hacia atrás. El 0.5.0 se reproduce con DEFECTO_050."""
import pathlib
import sys

import numpy as np
import pytest

from bioelastic.mundo import desafios as D
from bioelastic.mundo import nucleo
from bioelastic.mundo import pong as P
from bioelastic.mundo.agente import Agente
from bioelastic.mundo.cerebro import DEFECTO_030, DEFECTO_040, DEFECTO_050, DEFECTO_060, HORIZONTE_Y_REPASO, RECUERDOS, con_cuerpo, resolver

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
CUERPOS = (("juegos", ((0, 2),)), ("carro", ((0, 1),)), ("w4", ()))
NUEVAS = ("horizonte", "consecuencia", "rastro")


@pytest.mark.parametrize("mundo, opuestos", CUERPOS)
def test_es_la_red_medida_y_la_0_5_0_sigue_estando(mundo, opuestos):
    """La misma configuración que se midió, en cada cuerpo; y con DEFECTO_050, la de la 0.5.0."""
    import exp_conjunta as J
    import exp_desafios as X
    c = lambda k: nucleo.config_cerebro(con_cuerpo(k, opuestos))  # noqa: E731
    for k, escrita in ((dict(DEFECTO_060), J.brazo("hr")), (dict(DEFECTO_050), X.CONDICIONES["v05"])):
        assert c(k) == nucleo.config_cerebro(X.con_cuerpo(escrita, mundo))
    for base in (DEFECTO_040, DEFECTO_030):
        r = c(dict(base))
        assert r["ramas"] is None and (r["horizonte"], r["rastro"], r["consecuencia"]) == (0.0, 0.0, False)


def test_va_junta_y_cada_pieza_se_apaga_sola():
    on = resolver(DEFECTO_060)
    assert on["ramas"] == {**RECUERDOS, "separa": True} and on["logro"] is None and {k: on[k] for k in NUEVAS} == {k: HORIZONTE_Y_REPASO[k] for k in NUEVAS}
    for k in HORIZONTE_Y_REPASO:
        no = DEFECTO_050[k]
        r = resolver({**DEFECTO_060, k: no})
        assert ("separa" not in r["ramas"]) if k == "separa" else r[k] == no
        assert {q: r[q] for q in NUEVAS if q != k} == {q: on[q] for q in NUEVAS if q != k}
    for pide in (dict(ramas=0), dict(suficiencia=True), dict(ramas=dict(RECUERDOS), suficiencia=True, sueno=None), dict(plasticidad="reservorio")):
        r = resolver(pide)
        assert r["horizonte"] == r["rastro"] == 0.0 and not r["consecuencia"] and not (r["ramas"] or {}).get("separa")


@pytest.mark.parametrize("version, base", [("v050", None), ("default", "0.5.0")])
def test_el_agente_de_la_0_5_0_no_lleva_las_piezas_nuevas(version, base):
    if base:
        P.base_anterior(base)
    try:
        ag = P.AgentePong(P.ConfigPong(), 0, version)
    finally:
        P.BASE.clear()
    r = ag.red
    assert r.ram is not None and not r.ram.separa and (r.horizonte, r.rastro) == (0.0, 0.0)


def test_lo_que_se_midio_y_no_entro_esta_apagado():
    """El premio por mejorar y el azar que baja: en W4 la red moría más (registro 6.43)."""
    for ag in (P.AgentePong(P.ConfigPong(), 0), D.agente(0), Agente(semilla=0)):
        assert ag.logro is None and ag.red.pulso == 1.0 and ag.red.ram.separa and ag.red.horizonte == 1.0 and ag.red.rastro == 10.0


def test_vive_en_python_y_usa_sus_piezas():
    ag, m = D.agente(3), D.MundoDesafios([{"juego": "atrapar", "pasos": 5200}], 3)
    o = m.observar()
    while not m.fin:
        o = m.paso(ag.paso(o), ag.spikes, ag.sinapsis)
    r = ag.red
    assert np.isfinite(r.W_a.w).all() and r.intervalo > 0 and r.cuenta["repasos_camino"] > 0
