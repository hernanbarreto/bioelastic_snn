"""Una vida de desafíos con una sola red y la suficiencia como reposo (mundo/desafios.py, mundo/suficiencia.py)."""
import pathlib
import sys

import numpy as np
import pytest

from bioelastic.mundo import desafios as D
from bioelastic.mundo import juegos as J
from bioelastic.mundo import montana as MC
from bioelastic.mundo.pong import VERSIONES
from bioelastic.mundo.suficiencia import Suficiencia

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
JUEGOS = [{"juego": "pong"}, {"juego": "pong", "nivel": 6}, {"juego": "pong", "cruce": True}, {"juego": "carro"},
          {"juego": "montana"}, {"juego": "atrapar"}]


@pytest.fixture
def versiones():
    antes = dict(VERSIONES)
    yield VERSIONES
    VERSIONES.clear()
    VERSIONES.update(antes)


# ---------------------------------------------------------------- el mundo
@pytest.mark.parametrize("ojo", ["comun", "propio"])
def test_un_ojo_para_todos_y_determinismo(ojo):
    g = [dict(j, pasos=300) for j in JUEGOS]
    a, b, rng = D.MundoDesafios(g, 3, ojo), D.MundoDesafios(g, 3, ojo), np.random.default_rng(0)
    while not a.fin:
        u = int(rng.integers(3))
        o, p = a.paso(u, 900.0, 100.0), b.paso(u, 900.0, 100.0)
        assert np.array_equal(o.lineas, p.lineas) and o[1:] == p[1:]
        assert o.lineas.shape == (D.N_OJO[ojo],) and o.lineas.min() >= 0 and o.lineas.max() <= 1
        assert o.simbolo in (-1, 0, 1, 2, 3)
    assert a.t == 300 * len(g) and [f["t0"] for f in a.fases] == [300 * i for i in range(len(g))]


def test_la_energia_sigue_de_un_desafio_a_otro():
    m = D.MundoDesafios([{"juego": "montana", "pasos": 50}, {"juego": "pong", "pasos": 50}], 0)
    for _ in range(50):
        o = m.paso(1, 1000.0, 0.0)
    assert len(m.fases) == 2 and o.E == pytest.approx(0.5 - 50 * 0.0014)
    assert m.gasto == pytest.approx(50 * 0.0014)
    assert m.paso(1, 1000.0, 0.0).E == pytest.approx(0.5 - 51 * 0.0014)


def test_pasa_al_dominar_o_en_el_tope():
    m = D.MundoDesafios([{"juego": "atrapar", "racha": 5, "tope": 500, "quedarse": 90}, {"juego": "atrapar", "racha": 5, "tope": 90}], 0)
    while len(m.fases) == 1:
        m.paso(m.control())
    assert m.fases[0]["domina"] and m.fases[0]["t_domina"] == 45 and m.t == 135
    while not m.fin:
        m.paso(0)
    assert m.t == 225


@pytest.mark.parametrize("d", [{"juego": "pong"}, {"juego": "pong", "cruce": True}, {"juego": "carro"}, {"juego": "montana"},
                               {"juego": "atrapar"}])
def test_se_puede_dominar_y_vivir_de_eso(d):
    """El control programado no falla y su balance es positivo pagando el gasto de la red."""
    m = D.MundoDesafios([dict(d, pasos=4000)], 1)
    ing = 0.0
    for _ in range(4000):
        m.j.m.E = E = 0.3
        g = m.gasto
        ing += m.paso(m.control(), 900.0, 0.0).E - E + (m.gasto - g)
    assert all(r for _, r in m.fases[0]["intentos"]) and ing > m.gasto


def test_el_cruce_es_local():
    a, b = D._Pong({"juego": "pong"}, 0), D._Pong({"juego": "pong", "cruce": True}, 0)
    for j in (a, b):
        j.s_previo = 5
    assert [a.acto(x) for x in range(3)] == [b.acto(x) for x in range(3)] == [0, 1, 2]
    a.s_previo = b.s_previo = 6
    assert [a.acto(x) for x in range(3)] == [0, 1, 2] and [b.acto(x) for x in range(3)] == [2, 1, 0]


# ---------------------------------------------------------------- la señal
def _vida(s, fallos, pasos, g=0.001, cada=100, E=0.0):
    """Cobra 0.15 cada `cada` pasos, o pierde 0.1 si ese intento está en `fallos`."""
    for t in range(1, pasos + 1):
        k = t // cada if t % cada == 0 else None
        s.paso((0.0 if k is None else -0.1 if k in fallos else 0.15) - g, g)
    return s


def test_cierra_con_aciertos_y_abre_con_dos_fallos():
    s = _vida(Suficiencia(), {1}, 6000)
    assert not s.cerrada
    _vida(s, set(), 6500)
    assert s.cerrada and len(s.cambios) == 1          # 65 + 51 oportunidades de 100 pasos
    _vida(s, {1}, 5000)
    assert s.cerrada                                  # un fallo aislado no la abre
    _vida(s, {1, 3}, 300)
    assert not s.cerrada


def test_la_deuda_no_cuenta():
    """La señal lee el cambio de energía y nunca el nivel: la misma vida con la reserva llena o en deuda es la misma."""
    m = Suficiencia.paso.__code__.co_varnames[:Suficiencia.paso.__code__.co_argcount]
    assert m == ("self", "dE", "gasto", "sorpresa")


def test_no_depende_de_la_escala_de_la_energia():
    a, b = Suficiencia(), Suficiencia()
    rng = np.random.default_rng(0)
    for t in range(20000):
        d = 0.0 if t % 90 else (0.15 if rng.random() > 0.02 else -0.1)
        assert a.paso(d - 0.001, 0.001) == b.paso(50 * (d - 0.001), 0.05)
    assert a.cambios == b.cambios and a.cambios


def test_quien_nunca_cobro_no_sabe_y_la_sequia_es_un_fallo():
    s = Suficiencia()
    for _ in range(50000):
        assert not s.paso(-0.001, 0.001)
    s = _vida(Suficiencia(), {1}, 14000)
    assert s.cerrada
    for _ in range(700):
        s.paso(-0.001, 0.001)
    assert not s.cerrada and s.fallos == 3


def test_la_alerta_adelanta_y_no_abre_sola():
    s = _vida(Suficiencia(alerta=True), {1}, 14000)
    for _ in range(50):
        s.paso(-0.001, 0.001, sorpresa=True)
    assert s.cerrada
    s.paso(-0.101, 0.001)
    assert not s.cerrada


# ---------------------------------------------------------------- la red
def _pesos(ag):
    r = ag.red
    return [r.W_a.w, r.w_c.w, *r.red.W[1:], *r.red.b[1:]]


def _jugar(ag, m, pasos, hacer=None):
    o = m.observar()
    for _ in range(pasos):
        a = ag.paso(o)
        o = m.paso(a, ag.spikes, ag.sinapsis)
        if hacer:
            hacer()


def test_apagada_o_abierta_es_el_default(versiones):
    """Sin la pieza no hay nada nuevo, y con la pieza siempre abierta la vida es la del default, bit a bit."""
    versiones["abierta"] = dict(suficiencia=dict(tasa=1e-9))
    A = []
    for v in ("default", "abierta"):
        ag, m = J.AgenteCerebro(MC.Interfaz, 5, v), MC.MundoMontana(MC.ConfigMontana(), 5)
        J.vivir(ag, m, 5500)
        ag2, m2 = D.agente(5, v), D.MundoDesafios([{"juego": "pong", "pasos": 5500}], 5)
        _jugar(ag2, m2, 5500)
        A.append([*_pesos(ag), *_pesos(ag2), np.array([m.E, m2.observar().E])])
    assert all(np.array_equal(x, y) for x, y in zip(*A))
    assert D.agente(0, "default").red.suf is None


def test_en_reposo_nada_cambia_ni_explora_y_sigue_anticipando(versiones):
    versiones["x"] = dict(suficiencia=True, explorar=1000.0, silencio=True, periodo_critico=100)
    ag, m = D.agente(2, "x"), D.MundoDesafios([{"juego": "pong", "pasos": 3000}], 2)
    _jugar(ag, m, 500)
    r = ag.red
    r.suf.premio, r.suf.cerrada, r.suf.h = 0.15, True, 1e9        # sabe, y ningún fallo la abre
    m.j.m.E, r._E_prev = -20.0, None                              # con hambre y sin cobrar
    ag.paso(m.observar())
    w0, e0, pred = [w.copy() for w in _pesos(ag)], r.cuenta["spk_aprender"], []
    _jugar(ag, m, 400, lambda: pred.append(r.pred.copy()))
    assert r.sabe and all(np.array_equal(a, b) for a, b in zip(w0, _pesos(ag)))
    assert r.cuenta["spk_aprender"] == e0 and not r.sesgo_exp.any() and np.ptp(pred, axis=0).max() > 0
    r.suf.cerrada = False
    _jugar(ag, m, 50)
    assert not np.array_equal(w0[2], _pesos(ag)[2])


def test_siente_su_gasto_igual_que_el_mundo_lo_cobra(versiones):
    versiones["x"] = dict(suficiencia=True)
    ag, m = D.agente(1, "x"), D.MundoDesafios([{"juego": "montana", "pasos": 300}], 1)
    _jugar(ag, m, 299)
    ag.paso(m.observar())
    s = ag.red.suf
    assert s.fallos == 0 and s.premio == 0.0          # sin cima no hay premio ni golpe: el gasto calculado es el cobrado
    assert s.sin_cobrar == pytest.approx(m.gasto, rel=1e-9)


def test_el_examen_no_toca_a_la_red():
    import exp_desafios as X
    ag, m = D.agente(3), D.MundoDesafios([{"juego": "carro", "pasos": 600}], 3)
    _jugar(ag, m, 500)
    w = [x.copy() for x in _pesos(ag)]
    a, b = (X.examinar(ag, {"juego": "pong"}, 3, 400) for _ in range(2))
    assert a == b and all(np.array_equal(x, y) for x, y in zip(w, _pesos(ag)))
    C = X.criterios()
    assert set(C["semillas_medicion"]) <= set(C["guiones"])
    for n in C["guiones"]:
        assert X.guion(n, 0, C) == X.guion(n, 0, C)
