"""El observador del factorial (README, velocidad por modo contra tasa) no cambia la vida que mide."""
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
pytest.importorskip("gymnasium")
pytest.importorskip("minatar")
import exp_factorial as XF  # noqa: E402

FUERA = ("segundos", "codigo", "observado")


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
    c = AgenteCerebro(Interfaz, 0, "fac_m3_t03").red
    assert d.red.eta == c.red.eta and d.vm.eps == c.vm.eps and np.array_equal(d.red.W[1], c.red.W[1])
    assert {(v["modos"], v["eta"]) for v in XF.CELDAS.values()} == {(0.0, 0.1), (0.0, 0.3), (0.3, 0.1), (0.3, 0.3)}
