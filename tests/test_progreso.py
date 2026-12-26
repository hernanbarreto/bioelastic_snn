"""El valor de lo desconocido: un segundo crítico sin premio que nace en 1 (bioelastic/mundo/cerebro.py)."""
import numpy as np
import pytest

from bioelastic.mundo.cerebro import CerebroTasas
from bioelastic.mundo.genoma import Genoma

G = Genoma.defecto().valores()


def cerebro(n=6, **kw):
    return CerebroTasas(n, 3, G, np.random.default_rng(0), semilla=3, **kw)


def linea(i, n=6):
    return np.eye(n)[i]


def test_fuera_del_default():
    c = cerebro()
    assert c.w_des == 0.0 and not hasattr(c, "u_des")


def test_nace_en_uno_y_casi_no_paga_al_nacer():
    c = cerebro(desconocido=1.0)
    c.percibir(linea(0), None)
    c.percibir(linea(1), None)
    assert c.delta_u == pytest.approx(G.gamma - 1.0, abs=1e-9)


def test_baja_solo_con_las_visitas_y_queda_en_lo_no_visitado():
    c = cerebro(desconocido=1.0)
    for t in range(20000):
        c.percibir(linea(t % 2), None)
        c.actuar(np.zeros(3), 1.0)
    assert c.u_des[:2].max() < 0.01 and np.all(c.u_des[2:] == 1.0)
    c.percibir(linea(4), None)
    assert c.delta_u > 0.9                    # pasar de lo conocido a lo desconocido
    assert c.cuenta["syn_desconocido"] > 0


def test_se_propaga_hacia_atras():
    """0 lleva a 1 y 1 a una línea siempre nueva: 0 queda más alto que un lugar que no lleva a nada."""
    n = 400
    c = cerebro(n, desconocido=1.0)
    for k in range(190):
        for i in (0, 1, 10 + k, 2, 3, 2, 3):
            c.percibir(linea(i, n), None)
    assert c.u_des[1] > c.u_des[3]


def test_el_critico_de_la_vida_no_lo_ve():
    a, b = cerebro(), cerebro(desconocido=50.0)
    for c in (a, b):
        c.balance = -1.0                      # necesidad plena
        c.percibir(linea(0), None)
        c.actuar(np.zeros(3), 1.0)
        c.percibir(linea(1), None)
        c.aprender(0.3, 1.0)
    assert np.array_equal(a.w_c.w, b.w_c.w) and not np.array_equal(a.W_a.w, b.W_a.w)


def test_sin_necesidad_no_mueve_al_actor():
    a, b = cerebro(), cerebro(desconocido=50.0)
    for c in (a, b):
        c.balance = 1.0
        c.percibir(linea(0), None)
        c.actuar(np.zeros(3), 1.0)
        c.percibir(linea(1), None)
        c.aprender(0.3, 1.0)
    assert np.array_equal(a.W_a.w, b.W_a.w)


def test_no_se_combina_con_la_novedad():
    with pytest.raises(ValueError):
        cerebro(desconocido=1.0, curiosidad=1.0)
