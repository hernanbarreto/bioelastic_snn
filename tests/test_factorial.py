"""El observador del factorial (README, velocidad por modo contra tasa) no cambia la vida que mide."""
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
pytest.importorskip("gymnasium")
pytest.importorskip("minatar")
import exp_factorial as XF  # noqa: E402

from bioelastic.mundo.pong import BASE, base_anterior  # noqa: E402

FUERA = ("segundos", "codigo", "observado")


@pytest.fixture(autouse=True)
def default_030():
    """El factorial se midió sobre los defaults anteriores a la 0.4.0."""
    base_anterior("0.3.0")
    yield
    BASE.clear()


@pytest.mark.parametrize("juego", ["montana", "breakout"])
def test_el_observador_no_cambia_la_vida(juego):
    a = XF.vida_juego(juego, "m3_t03", 3, pasos=6000)
    b = XF.vida_juego(juego, "m3_t03", 3, pasos=6000, observar=False)
    assert {k: v for k, v in a.items() if k not in FUERA} == {k: v for k, v in b.items() if k not in FUERA}
    assert len(a["observado"]) == 1 and a["observado"][0]["deriva_politica"] is not None


def test_las_celdas_son_el_factorial_y_una_es_el_default():
    from bioelastic.mundo.juegos import AgenteCerebro
    from bioelastic.mundo.montana import Interfaz
    d = AgenteCerebro(Interfaz, 0).red
    c = AgenteCerebro(Interfaz, 0, XF.version("m3_t03")).red
    assert d.red.eta == c.red.eta and d.vm.eps == c.vm.eps and np.array_equal(d.red.W[1], c.red.W[1])
    assert {(v["modos"], v["eta"]) for v in XF.CELDAS.values()} == {(0.0, 0.1), (0.0, 0.3), (0.3, 0.1), (0.3, 0.3)}


@pytest.mark.parametrize("vias,celda", [("000", "m0_t01"), ("333", "m3_t03")])
def test_el_cruce_con_las_tres_vias_en_una_corteza_es_la_celda(vias, celda):
    import diag_factorial as D
    a = D.vida("cruce", f"cruce_{vias}", 5, pasos=5000)
    b = XF.vida_juego("montana", celda, 5, pasos=5000)
    assert a["E_final"] == b["E_final"] and a["spikes_por_paso"] == b["spikes_por_paso"]
    assert a["observado"] == b["observado"]


def test_el_critico_de_la_entrada_es_la_variante_y_se_deshace():
    import diag_factorial as D
    from bioelastic.mundo.cerebro import CerebroTasas
    antes = CerebroTasas.actuar
    with D.critico_de_la_entrada():
        a = XF.vida_juego("montana", "m3_t03", 5, pasos=5000)
    assert CerebroTasas.actuar is antes
    b = D.vida("m3_t03", "critico_sin_ocultas", 5, pasos=5000)
    assert a["ep"] == b["ep"] and a["E_final"] == b["E_final"]
