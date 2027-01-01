"""Un gasto que vuelve no es una pérdida (cerebro.py, invierte y rastro_sigue): apagada no cambia nada, y en Python y en el núcleo es la misma vida."""
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
from bioelastic.mundo import bateria as B  # noqa: E402
from bioelastic.mundo import carro, juegos, nucleo, pong  # noqa: E402
from bioelastic.mundo.cerebro import CerebroTasas, con_cuerpo  # noqa: E402
from bioelastic.mundo.genoma import Genoma  # noqa: E402

PIEZAS = ({"invierte": "cobros"}, {"invierte": "neto", "rastro_sigue": True}, {"rastro_sigue": True})


def _exacto():
    try:
        nucleo.verificar()
    except nucleo.OrdenDistinto:
        pytest.skip("este proceso suma en otro orden")


def luz():
    n = B.MES + 1500
    h = np.arange(n) % B.DIA
    p = np.where(h < 12, 20.0, np.where((h >= 34) & (h < 42), 60.0, 40.0))
    return B.MundoBateria(B.cinta(p, p * 200, 30), B.MES)


def vivir(ag, m, pasos):
    o, reg = m.observar(), []
    for _ in range(pasos):
        a = ag.paso(o)
        s, y = float(ag.spikes), float(ag.sinapsis)
        o = m.paso(a, s, y)
        reg.append([a, s, y, o.E, ag.V_prev])
    return reg


@pytest.fixture
def version():
    def pon(k):
        pong.VERSIONES["prueba"] = k
        return "prueba"
    yield pon
    pong.VERSIONES.pop("prueba", None)


@pytest.mark.parametrize("k", PIEZAS)
def test_la_misma_vida_en_el_nucleo(k, version):
    _exacto()
    v = version(k)
    r = nucleo.vidas([nucleo.pedido_bateria(luz(), 530001, cerebro=k, registrar=True)])[0]
    ag = juegos.AgenteCerebro(B.Interfaz, 530001, v)
    assert r["registro"] == vivir(ag, luz(), 1500)
    if "invierte" in k:
        assert ag.red.i_err == r["invierte"]["error"] and list(ag.red.w_i) == r["invierte"]["w"] and any(r["invierte"]["w"])
        assert r["invierte"]["juzga"] == ag.red.cuenta.get("gastos_con_juicio", 0) and r["invierte"]["vuelven"] == ag.red.cuenta.get("gastos_que_vuelven", 0)
    r = nucleo.vida("carro", 530002, 1500, cerebro=k, registrar=True)
    assert r["registro"] == vivir(juegos.AgenteCerebro(carro.Interfaz, 530002, v), carro.MundoCarro(carro.ConfigCarro(), 530002), 1500)
    c = pong.ConfigPong()
    r = nucleo.vida("pong", 530003, 1500, cerebro=k, registrar=True)
    assert r["registro"] == vivir(pong.AgentePong(c, 530003, v), pong.MundoPong(c, 530003), 1500)


def red(**k):
    return CerebroTasas(4, 3, Genoma.defecto().valores(), np.random.default_rng(0), sentidos=np.arange(3), **con_cuerpo(k, ()))


def test_que_gasto_vuelve():
    """Vuelve si lo que espera cobrar sube por lo menos lo que perdió, y solo si su predicción viene acertando más que decir la media."""
    def juzga(sube, err, var, invierte="cobros"):
        q = red(invierte=invierte)
        q.gamma, q.w_i[:] = 1.0, [0.0, sube, 0.0, 0.0]
        q._x_i, q._E_prev, q.i_err, q.i_var = np.array([1.0, 0, 0, 0]), 0.5, err, var
        q.mira_gasto(np.array([0.0, 1.0, 0, 0]), 0.5 - q.precios[0] - 0.1)
        return q._vuelve
    assert juzga(0.11, 0.1, 0.2) == pytest.approx(0.1)
    assert juzga(0.09, 0.1, 0.2) == 0.0          # trae menos de lo que costó
    assert juzga(0.11, 0.2, 0.1) == 0.0          # no sabe: es una pérdida


def test_una_perdida_que_vuelve_no_es_un_fallo():
    q = red(invierte="cobros")
    q.suf.premio = 0.1
    q._E_prev = 0.5
    q._vuelve = 0.1
    q._resultado(0, False, 0.0, 0.4 - q.precios[0])
    assert q.suf.fallos == 0 and q.pierde == 0.0 and q._hubo == 0
    q._vuelve = 0.0
    q._resultado(0, False, 0.0, 0.3 - 2 * q.precios[0])
    assert q.suf.fallos == 1 and q.pierde > 0.0
