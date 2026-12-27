"""Hipótesis C (la novedad como premio intrínseco por necesidad) y D (grupos prospectivos de la salida)
del cerebro en tasas (README 6.28; bioelastic/mundo/cerebro.py)."""
import sys
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "experiments"))

from bioelastic.mundo.cerebro import DEFECTO_030, CerebroTasas  # noqa: E402
from bioelastic.mundo.genoma import Genoma  # noqa: E402

G = Genoma.defecto().valores()


def cerebro(n=6, acciones=3, sueno=None, **kw):
    """Sin sueño ni lo que trajo la 0.4.0: así se midieron estas piezas, y la predicción larga no se combina con él."""
    return CerebroTasas(n, acciones, G, np.random.default_rng(0), semilla=3, sueno=sueno, **{**DEFECTO_030, **kw})


def test_por_defecto_sin_las_piezas_nuevas():
    c = cerebro()
    assert c.conteo is None and c.gammas_p == ()
    assert c.red.sizes[-1] == 4 and c.red.W[-1].shape[0] == 4


def test_prospectiva_no_cambia_la_red_comun():
    a, b = cerebro(), cerebro(prospectiva=(0.8, 0.95))
    L = a.red.L
    for l in range(1, L):
        assert np.array_equal(a.red.W[l], b.red.W[l]) and np.array_equal(a.red.b[l], b.red.b[l])
        assert np.array_equal(a.red.Y[l][:, :a.red.sizes[l + 1]], b.red.Y[l][:, :a.red.sizes[l + 1]])
    assert np.array_equal(a.red.W[L], b.red.W[L][:4])
    assert b.red.W[L].shape == (12, a.red.sizes[L - 1]) and b.red.Y[L - 1].shape[1] == 12
    assert b.red.sizes[L] == 12


def test_prediccion_usa_solo_la_anticipacion():
    c = cerebro(prospectiva=(0.8,))
    c.percibir(np.full(6, 0.5), None)
    assert c.prediccion().shape == (4,) and abs(c.prediccion().sum() - 1) < 1e-9


@pytest.mark.parametrize("gk", [0.0, 1.0, 1.5])
def test_prospectiva_gamma_invalido(gk):
    with pytest.raises(ValueError):
        cerebro(prospectiva=(gk,))


def test_prospectiva_no_se_combina_con_el_sueno():
    with pytest.raises(ValueError):
        cerebro(prospectiva=(0.8,), sueno={"umbral": 1.0, "repasos_por_unidad": 1.0})


def test_novedad_se_habitua_y_se_cobra():
    c = cerebro(curiosidad=0.5)
    x = np.array([1, 1, 0, 0, 0, 0], float)
    nov, syn = [], []
    for _ in range(4):
        c._syn = 0
        c.percibir(x, None)
        nov.append(c.novedad)
        syn.append(c._syn)
    assert np.allclose(nov, [1.0, 1 / np.sqrt(2), 1 / np.sqrt(3), 0.5])
    assert all(s >= 2 for s in syn)          # cada línea activa que se habitúa es una sinapsis cambiada
    assert c.cuenta["syn_novedad"] == 8
    c.percibir(np.array([0, 0, 1, 0, 0, 0], float), None)
    assert c.novedad == 1.0                  # una línea nueva es novedad entera


def test_premio_intrinseco_solo_por_necesidad():
    c = cerebro(curiosidad=0.5)
    c.percibir(np.full(6, 0.5), None)
    c.actuar(np.zeros(3), 0.5)
    c.balance = -0.01                        # se pierde energía: lo que sabe no sostiene la vida
    w0 = c.w_c.w.copy()
    c.aprender(0.0, 1.0)
    assert c.r_int == pytest.approx(0.5 * c.novedad) and c.r_int > 0
    assert not np.array_equal(w0, c.w_c.w)   # el premio intrínseco entra al TD del crítico
    c.balance = +0.01                        # la energía sube: no hay necesidad de explorar
    c.aprender(0.0, 1.0)
    assert c.r_int == 0.0


def test_sin_curiosidad_no_hay_premio_intrinseco():
    c = cerebro()
    c.percibir(np.full(6, 0.5), None)
    c.actuar(np.zeros(3), 0.5)
    c.balance = -0.01
    w0 = c.w_c.w.copy()
    c.aprender(0.0, 1.0)
    assert c.r_int == 0.0 and np.array_equal(w0, c.w_c.w)


def _vivir(c, simbolos, entradas):
    """Lazo de un mundo: llega el símbolo que la percepción anterior anticipaba y se percibe lo nuevo."""
    for s, x in zip(simbolos, entradas):
        c.resultado(int(s), True, 0.0, E=0.5)
        c.percibir(x, None)


@pytest.mark.parametrize("modos,eta", [(0.3, 0.3), (0.0, 0.1)])
def test_prospectiva_aprende_la_ocupacion_descontada(modos, eta):
    """Ciclo 0, 1, 2, 3 con el símbolo actual como entrada (el que llega en el paso siguiente): cada grupo
    prospectivo aprende la ocupación descontada exacta, (1 - g) g^j / (1 - g^4) para j = 0..3 desde el
    símbolo actual. Con el default (modos 0.3, tasa 0.3) y sin modos con la tasa 0.1."""
    c = cerebro(n=4, prospectiva=(0.8, 0.95), compuerta="siempre", modos=modos, eta=eta)
    T = 8000
    sim = np.arange(T) % 4
    _vivir(c, np.r_[0, sim[:-1]], np.eye(4)[sim])
    assert c.cuenta["eventos_prospectivos"] > T - 10
    for s in range(4):
        e = c.red.forward(np.eye(4, dtype=np.float32)[s])[-1]
        for k, g in enumerate((0.8, 0.95)):
            P = e[4 + 4 * k:8 + 4 * k]
            exacta = (1 - g) * g ** np.arange(4) / (1 - g ** 4)
            assert np.allclose(P[(s + np.arange(4)) % 4], exacta, atol=0.03), (s, g, P)


def test_prospectiva_con_modos_aprende_y_cobra():
    c = cerebro(n=4, prospectiva=(0.8, 0.95), compuerta="siempre")
    sim = np.arange(400) % 4
    _vivir(c, np.r_[0, sim[:-1]], np.eye(4)[sim])
    assert c.cuenta["eventos_prospectivos"] > 300
    assert c.cuenta["syn_red"] > 0 and c.cuenta["spk_aprender"] > 0


def test_prospectiva_sin_transicion_valida_no_aprende_el_grupo():
    c = cerebro(n=4, prospectiva=(0.8,), compuerta="siempre", modos=0.0)
    for k in range(50):
        c.resultado(k % 4, False, 0.0, E=0.5)
        c.percibir(np.eye(4)[k % 4], None)
    assert c.cuenta["eventos_prospectivos"] == 0


def test_sonda_recupera_un_objetivo_lineal():
    from exp_curiosidad import sonda
    rng = np.random.default_rng(0)
    H = rng.standard_normal((2000, 8))
    X = rng.standard_normal((2000, 3))
    y = H @ rng.standard_normal(8) + 0.01 * rng.standard_normal(2000)
    r = sonda(H, X, y)
    assert r["ocultas"] > 0.99 and r["entrada"] < 0.05 and r["ambas"] > 0.99


def _w4(ok=True, ant=(-0.01, 0.01), causa=None):
    return {"no_empeora_w4": ok, "vida": {"ic95": [-10.0, 10.0]}, "anticipacion": {"ic95": list(ant)},
            "causa_perdida_de_vida": causa, "anticipacion_no_inferior": ant[0] > -0.03}


@pytest.mark.parametrize("comp,w4,juicio,deuda", [
    ({"montana": ("gana", "final")}, _w4(), "inducida", False),
    ({"montana": ("gana", "final"), "pong8_vida": ("gana", "tasa_final")}, _w4(), "general", False),
    ({"montana": ("gana", "final")}, _w4(ant=(0.01, 0.02)), "general", False),
    ({"montana": ("gana", "final"), "breakout": ("pierde", "spikes")}, _w4(), "empeora", True),
    ({"montana": ("gana", "final"), "breakout": ("pierde", "final")}, _w4(), "empeora", False),
    ({"montana": ("gana", "final")}, _w4(False, causa="costo_de_energia"), "empeora", True),
    ({"montana": ("gana", "final")}, _w4(False, causa="aprende_peor"), "empeora", False),
    ({"montana": ("empata", None)}, _w4(), "sin efecto", False)])
def test_juicio_de_la_enmienda_4(comp, w4, juicio, deuda):
    from exp_curiosidad import juzgar
    r = juzgar({k: {"veredicto": v, "decide": d} for k, (v, d) in comp.items()}, w4)
    assert r["juicio"] == juicio and r["deuda_de_energia"] is deuda
