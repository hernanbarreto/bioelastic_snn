"""El valor de lo desconocido: un segundo crítico sin premio que nace en 1 (bioelastic/mundo/cerebro.py)."""
import numpy as np
import pytest

from bioelastic.mundo.cerebro import DEFECTO_030, CerebroTasas
from bioelastic.mundo.genoma import Genoma

G = Genoma.defecto().valores()


def cerebro(n=6, **kw):
    """Sobre el default 0.3.0, sin exploración: cada test enciende la pieza que mira."""
    return CerebroTasas(n, 3, G, np.random.default_rng(0), semilla=3, **{**DEFECTO_030, **kw})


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


# ---------------------------------------------------------------- explorar en la elección
def paso(c, i, delta=0.3):
    c.percibir(linea(i), None)
    c.aprender(delta, 1.0)
    return c.actuar(np.zeros(3), 1.0)


def test_explorar_no_ensena_al_actor_ni_al_critico():
    """Con la misma conducta, el actor y el crítico de la vida quedan iguales con y sin las preferencias."""
    a, b = cerebro(), cerebro(explorar=50.0)
    for t in range(200):
        for c in (a, b):
            c.balance = 1.0                   # sin necesidad: el sesgo es 0 y la conducta es la misma
            paso(c, t % 6)
    assert np.array_equal(a.W_a.w, b.W_a.w) and np.array_equal(a.w_c.w, b.w_c.w)
    assert np.abs(b.W_x).max() > 0


def test_explorar_sesga_la_eleccion_por_necesidad():
    c = cerebro(explorar=1.0)
    c.percibir(linea(0), None)
    c.W_x[1] = 5.0
    c.balance = 1.0
    c.actuar(np.zeros(3), 1.0)
    assert np.allclose(c.pi, 1 / 3)
    c.balance = -1.0
    c.actuar(np.zeros(3), 1.0)
    assert c.pi[1] > 0.9 and c.W_a.w.max() == 0.0


def test_la_elegibilidad_usa_la_probabilidad_con_sesgo():
    c = cerebro(explorar=1.0)
    c.balance = -1.0
    c.percibir(linea(0), None)
    c.W_x[1] = 5.0
    a = c.actuar(np.zeros(3), 1.0)
    assert np.allclose(c.W_a.eleg, np.outer(np.eye(3)[a] - c.pi, c.phi))


def test_el_sesgo_se_olvida():
    c = cerebro(explorar=1.0, tau_explorar=50.0)
    c.W_x[:] = 1.0
    c.u_des[:] = 0.0                          # nada por conocer
    for t in range(500):
        paso(c, t % 6, 0.0)
    assert np.abs(c.W_x).max() < 0.01


def test_explorar_no_se_combina():
    with pytest.raises(ValueError):
        cerebro(explorar=1.0, desconocido=1.0)


def silencio(cambios, k=1.0):
    """El silencio S al final de una serie de cambios de energía, multiplicados por k."""
    c = cerebro(explorar=1.0, silencio=True)
    E = 0.0
    for d in cambios:
        c.resultado(0, False, 0.0, E=E)
        E += k * d
    c.resultado(0, False, 0.0, E=E)
    return c.balance ** 2 / c.potencia


def test_silencio_uno_si_cada_paso_hace_lo_mismo():
    assert silencio([-0.0014] * 2000) == pytest.approx(1.0, abs=1e-3)


def test_silencio_bajo_si_pasan_cosas_y_no_depende_de_la_escala():
    x = ([-0.0014] * 29 + [-0.1]) * 60
    assert silencio(x) < 0.3
    assert silencio(x, 1000.0) == pytest.approx(silencio(x), rel=1e-6)


def test_el_silencio_vuelve_tras_un_premio_aislado():
    base = [-0.0014] * 2000
    assert silencio([*base, 0.3]) < 0.02
    assert silencio([*base, 0.3, *base]) > 0.95


def test_sin_silencio_no_se_expresa_el_sesgo():
    c = cerebro(explorar=1.0, silencio=True)
    c.percibir(linea(0), None)
    c.W_x[1] = 5.0
    c.balance, c.potencia = -1.0, 1e6
    c.actuar(np.zeros(3), 1.0)
    assert np.allclose(c.pi, 1 / 3, atol=1e-3)
    c.potencia = 1.0
    c.actuar(np.zeros(3), 1.0)
    assert c.pi[1] > 0.9


def test_dormir_no_deja_un_cambio_falso_de_lo_desconocido():
    c = cerebro(explorar=1.0, silencio=True, sueno={"umbral": 1e9, "repasos_por_unidad": 1.0})
    paso(c, 0)
    paso(c, 1)
    c.pendientes = 5
    c.percibir(linea(2), None)
    assert c._v_des is None and c.delta_u == 0.0
    c.pendientes = 0
    c.percibir(linea(3), None)
    assert c.delta_u == 0.0
    c.percibir(linea(4), None)
    assert c.delta_u != 0.0


# ---------------------------------------------------------------- lo que sabe la sustenta
def vivir_energia(c, cambios, E=0.5):
    """Pasa una serie de cambios de energía y devuelve si el sesgo puede expresarse en cada paso."""
    out = []
    for d in cambios:
        c.resultado(0, False, 0.0, E=E)
        c.percibir(linea(0), None)
        c.W_x[1] = 5.0
        c.actuar(np.zeros(3), 1.0)
        out.append(bool(np.abs(c.sesgo_exp).max() > 0))
        E += d
    return np.array(out)


def test_sustento_pide_explorar_en_silencio():
    with pytest.raises(ValueError):
        cerebro(sustento=True)
    with pytest.raises(ValueError):
        cerebro(explorar=1.0, sustento=True)


def test_si_nunca_cobro_explora_igual_que_sin_la_pieza():
    d = [-0.0014] * 300
    a = vivir_energia(cerebro(explorar=1.0, silencio=True), d)
    b = vivir_energia(cerebro(explorar=1.0, silencio=True, sustento=True), d)
    assert np.array_equal(a, b) and b[5:].all()


def test_un_premio_raro_la_calla_lo_que_ese_premio_paga():
    c = cerebro(explorar=1.0, silencio=True, sustento=True)
    x = vivir_energia(c, [-0.001] * 200 + [0.301] + [-0.001] * 1500)
    callada = np.flatnonzero(~x[201:])
    assert x[190] and callada.max() == pytest.approx(300, abs=3) and x[-1]


def test_si_lo_que_sabe_paga_no_explora_aunque_tenga_hambre():
    """Cobra 0.08 cada 40 pasos y gasta 0.0015 por paso: la energía baja casi siempre, y no explora."""
    d = ([-0.0015] * 39 + [0.0785]) * 60
    assert not vivir_energia(cerebro(explorar=1.0, silencio=True, sustento=True), d)[80:].any()
    assert vivir_energia(cerebro(explorar=1.0, silencio=True), d)[80:].any()


def test_haber_cobrado_mucho_no_la_calla_para_siempre():
    c = cerebro(explorar=1.0, silencio=True, sustento=True)
    x = vivir_energia(c, [0.05] * 2000 + [-0.001] * 3000, E=-100.0)
    assert c.cobrado == 0.0 and not x[:2600].any() and x[-1]


def test_sin_sustento_la_red_no_cambia():
    a, b = cerebro(explorar=30.0, silencio=True), cerebro(explorar=30.0, silencio=True)
    assert a.sustento is False
    for t in range(300):
        for c in (a, b):
            c.resultado(t % 4, True, 0.5, E=0.5 - 0.001 * t)
            paso(c, t % 6)
    assert np.array_equal(a.W_a.w, b.W_a.w) and a.cobrado == 0.0
