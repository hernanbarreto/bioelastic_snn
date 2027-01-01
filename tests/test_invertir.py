"""Un gasto que vuelve no es una pérdida (cerebro.py, invierte): apagada no cambia nada, y en Python y en el núcleo es la misma vida."""
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
from bioelastic.mundo import bateria as B  # noqa: E402
from bioelastic.mundo import carro, juegos, nucleo, pong  # noqa: E402
from bioelastic.mundo.cerebro import CerebroTasas, con_cuerpo  # noqa: E402
from bioelastic.mundo.genoma import Genoma  # noqa: E402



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


def test_la_misma_vida_en_el_nucleo(version):
    _exacto()
    k = {"invierte": True}
    v = version(k)
    r = nucleo.vidas([nucleo.pedido_bateria(luz(), 530001, cerebro=k, registrar=True)])[0]
    ag = juegos.AgenteCerebro(B.Interfaz, 530001, v)
    assert r["registro"] == vivir(ag, luz(), 1500)
    i = r["invierte"]
    assert (ag.red.i_err, ag.red.i_var, ag.red.suspenso, len(ag.red.gastos), ag.red.volvio) == (i["error"], i["sin_saber"], i["suspenso"], i["esperan"], i["volvio"])
    assert i["gastos"] == ag.red.cuenta["gastos"] > 50
    r = nucleo.vida("carro", 530002, 1500, cerebro=k, registrar=True)
    assert r["registro"] == vivir(juegos.AgenteCerebro(carro.Interfaz, 530002, v), carro.MundoCarro(carro.ConfigCarro(), 530002), 1500)
    c = pong.ConfigPong()
    r = nucleo.vida("pong", 530003, 1500, cerebro=k, registrar=True)
    assert r["registro"] == vivir(pong.AgentePong(c, 530003, v), pong.MundoPong(c, 530003), 1500)


def test_una_vida_de_w4(monkeypatch):
    _exacto()
    import exp_necesidad as N
    import examen as EX
    from test_nucleo_tasas import _iguales
    d = EX.condicion_w4({"cerebro": {"invierte": True}}, "_nucleo")
    d["horizonte"] = 3000
    R = []
    for motor in "01":
        monkeypatch.setenv("BIOELASTIC_NUCLEO", motor)
        R.append(N.vida("_nucleo", 5, d))
    _iguales(*R)


def red(**k):
    return CerebroTasas(4, 3, Genoma.defecto().valores(), np.random.default_rng(0), sentidos=np.arange(3), invierte=True, **con_cuerpo(k, ()))


def paso(q, da, a=0, err=0.1, var=0.2, espera=(-0.1, 0.0, 0.3)):
    """Hizo el acto a, del que esperaba espera[a], y el mundo le dio o le quitó da."""
    q.i_err, q.i_var, q._a_prev, q._x_i, q._E_prev = err, var, a, np.array([1.0, 0, 0, 0]), 0.5
    q._spk = q._syn = 0
    q.C_i[:, 0] = espera
    q.mira_gasto(np.array([0.0, 1.0, 0, 0]), 0.5 - q.precios[0] + da)
    return q._vuelve


def test_que_es_un_gasto():
    """Lo pagó sabiendo, pudiendo no pagar, y sus pronósticos aciertan."""
    assert paso(red(), -0.1) == pytest.approx(0.1)
    assert paso(red(), -0.1, err=0.2, var=0.1) == 0.0                           # no sabe qué trae cada acto
    assert paso(red(), -0.1, espera=(0.05, 0.0, 0.3)) == 0.0                    # no lo esperaba: es un golpe
    assert paso(red(), -0.1, espera=(-0.1, 0.06, -0.1)) == 0.0                  # con cualquier otro también pasaba algo: la pelota que se escapa


def test_cada_cobro_se_siente_contra_un_gasto():
    q = red()
    paso(q, -0.1), paso(q, -0.2, espera=(-0.2, 0.0, 0.0))
    assert q.suspenso == pytest.approx(0.3) and len(q.gastos) == 2
    assert paso(q, 0.5, a=2) == pytest.approx(-0.1) and q.suspenso == pytest.approx(0.2)         # cobró 0.5 y siente 0.4: devuelve el más viejo
    q.cuenta["pasos"] += int(q.tau) + 1
    assert paso(q, 0.0, a=1) == pytest.approx(-0.2) and q.suspenso == 0.0 and not q.gastos        # el que no volvió se siente entonces
    assert paso(q, 0.5, a=2) == 0.0


def test_si_lo_que_gasta_no_vuelve_es_una_perdida():
    """Caerse por un acto del que lo esperaba, y cobrar después una migaja: al principio le cree, y enseguida no."""
    q, cree = red(), []
    for _ in range(12):
        cree.append(paso(q, -0.1) > 0)
        paso(q, 0.002, a=2)
    assert cree[0] and not any(cree[8:]) and q.suspenso == 0.0


def test_un_gasto_no_es_un_fallo_y_vender_perdiendo_si():
    q = red()
    q.suf.premio = 0.1
    q._E_prev, q._vuelve = 0.5, 0.1
    q._resultado(0, False, 0.0, 0.4 - q.precios[0])
    assert q.suf.fallos == 0 and q.pierde == 0.0 and q._hubo == 0
    q._vuelve = -0.1
    q._resultado(0, False, 0.0, 0.45 - 2 * q.precios[0])
    assert q.suf.fallos == 1 and q.pierde > 0.0
