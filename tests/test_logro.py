"""El resultado del propio desafío como premio (README 6.42; senales.Logro): qué siente, cuándo premia y que los dos motores dan lo mismo."""
import os

import numpy as np
import pytest

from bioelastic.mundo import nucleo
from bioelastic.mundo.cerebro import DEFECTO_070
from bioelastic.mundo.juegos import AgenteCerebro, vivir
from bioelastic.mundo.pong import VERSIONES, AgentePong, ConfigPong, jugar
from bioelastic.mundo.senales import Logro

PRECIOS = (0.0004, 1e-6, 4e-8)
GASTO = PRECIOS[0] + 1000 * PRECIOS[1]


def _vida(l: Logro, hechos, E=0.5, tope=0.7, r=0.0):
    """hechos: lo que el mundo da (+) o quita (-) en cada paso. Devuelve los premios."""
    out = [l.paso(E, 0, 0, r)]
    for h in hechos:
        E = min(E - GASTO + h, tope)
        out.append(l.paso(E, 1000, 0, r))
    return out[1:]


def test_con_la_reserva_llena_acertar_premia_y_errar_no():
    l = Logro(PRECIOS, piso=2.0)
    _vida(l, [0.15] * 8)                                   # come hasta llenarse
    assert l.tope == 0.7
    r = _vida(Logro(PRECIOS, piso=2.0), [0.15] * 8 + [0.0] * 3 + [0.15, 0.0, -0.1])
    assert r[7] == pytest.approx(2.0)                      # ya llena: no sabe cuánto cobró, y vale lo que recuerda
    assert r[8:11] == [0.0] * 3 and r[11] == pytest.approx(2.0)
    assert r[13] == 0.0                                    # el piso no castiga: eso lo hace el impulso


def test_el_piso_no_baja_un_premio_mayor():
    assert min(_vida(Logro(PRECIOS, piso=2.0), [0.15] * 3, r=7.0)) == 7.0


def test_contra_lo_esperado_se_apaga_al_dominar_y_vuelve_si_falla():
    l = Logro(PRECIOS, contra=3.0)
    r = _vida(l, [0.15] * 200)
    assert r[0] == pytest.approx(3.0) and abs(r[-1]) < 0.01 and l.m > 0.99
    r = _vida_sigue(l, [-0.15] * 60)
    assert r[0] == pytest.approx(-6.0, abs=0.1) and -0.6 < r[-1] < 0.0        # acostumbrada a fallar, el fallo pesa poco


def _vida_sigue(l, hechos):
    E, out = l.E_prev, []
    for h in hechos:
        E = min(E - GASTO + h, 0.7)
        out.append(l.paso(E, 1000, 0, 0.0))
    return out


def test_la_sequia_es_un_resultado_y_antes_del_primer_cobro_no_hay_ninguno():
    l = Logro(PRECIOS, contra=3.0)
    assert not any(_vida(l, [0.0] * 500)) and l.sequias == 0
    _vida_sigue(l, [0.3] * 5)
    r = _vida_sigue(l, [0.0] * 1000)
    assert l.sequias >= 2 and min(r) < 0.0


def test_no_depende_de_la_escala_de_los_premios():
    a, b = (_vida(Logro(tuple(k * p for p in PRECIOS), piso=2.0, contra=1.0), [0.0] * 3, E=0.5 * k) for k in (1, 1))
    assert a == b
    for k in (1.0, 0.1):
        l = Logro(tuple(k * p for p in PRECIOS), contra=1.0)
        E, out = 0.0, []
        l.paso(E, 0, 0, 0.0)
        for h in [0.1, 0.0, -0.05, 0.1, 0.1, -0.1]:
            E += k * (h - GASTO)
            out.append(l.paso(E, 1000, 0, 0.0))
        ref = out if k == 1.0 else ref
        assert np.allclose(out, ref)


LOGROS = [dict(piso=20.0), dict(contra=3.0), dict(piso=3.0, contra=3.0)]


@pytest.fixture
def motor(monkeypatch):
    if os.environ.get("OPENBLAS_CORETYPE") != "Haswell":
        pytest.skip("el núcleo es fiel con OPENBLAS_CORETYPE=Haswell")


@pytest.mark.parametrize("logro", LOGROS)
def test_los_dos_motores_dan_la_misma_vida(motor, logro):
    from bioelastic.mundo import carro
    from bioelastic.mundo import montana
    VERSIONES["_logro"] = dict(logro=logro, periodo_critico=500)
    try:
        for nombre, m, C, M in (("carro", carro, carro.ConfigCarro, carro.MundoCarro), ("montana", montana, montana.ConfigMontana, montana.MundoMontana)):
            p = vivir(AgenteCerebro(m.Interfaz, 3, "_logro"), M(C(), 3), 4000)
            n = nucleo.vida(nombre, 3, 4000, version="_logro")
            assert n["E_final"] == p["E_final"] and n["spikes_por_paso"] == p["spikes_por_paso"]
        c = ConfigPong()
        p, n = jugar(AgentePong(c, 3, "_logro"), c, 3, 4000), nucleo.vida("pong", 3, 4000, version="_logro")
        assert n["E_final"] == p["E_final"] and n["spikes_por_paso"] == p["spikes_por_paso"] and [tuple(e) for e in p["eventos"]] == n["eventos"]
        assert n["E_final"] != nucleo.vida("pong", 3, 4000, cerebro=dict(periodo_critico=500))["E_final"]
    finally:
        del VERSIONES["_logro"]


def test_apagado_es_la_red_de_siempre(motor):
    ag = AgentePong(ConfigPong(), 0)
    assert ag.logro is None and ag.red.logro is None
    a = nucleo.vida("pong", 5, 3000)["E_final"]
    assert a == nucleo.vida("pong", 5, 3000, cerebro=dict(logro=None))["E_final"] != nucleo.vida("pong", 5, 3000, cerebro=dict(logro=dict(contra=2.0)))["E_final"]


def test_el_examen_sin_azar_es_el_de_la_referencia(motor, monkeypatch):
    """Al terminar la vida, una copia congelada juega en un mundo nuevo: con su azar y eligiendo lo mejor."""
    import pathlib
    import sys

    from bioelastic.mundo import carro
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
    from exp_desafios import congelar
    monkeypatch.setitem(VERSIONES, "_070", {**DEFECTO_070, "actos": False})          # con azar hasta el final: la que aprobó ya elige siempre lo mejor
    ag = AgenteCerebro(carro.Interfaz, 3, "_070")
    vivir(ag, carro.MundoCarro(carro.ConfigCarro(), 3), 6000)
    n = nucleo.vida("carro", 3, 6000, version="_070", examen=1500)["examen"]
    for x in ("azar", "mejor"):
        q = congelar(ag)
        q.E_prev, q.V_prev, q.accion, q.red._E_prev, q.red.suf = None, None, -1, None, None
        q.red.pendientes, q.red._alarma, q.red.w_exp = 0, False, 0.0
        if x == "mejor":
            q.emo.temperatura = lambda: 0.0
        p = vivir(q, carro.MundoCarro(carro.ConfigCarro(), 500_003), 1500)
        assert [list(e) for e in n[x]["episodios"]] == [list(e) for e in p["episodios"]]
    assert n["azar"]["episodios"] != n["mejor"]["episodios"]
