"""El mundo de la batería (bioelastic/mundo/bateria.py): que nada venga del futuro, que la plata cierre y que el óptimo sea el óptimo. Sin bajar datos."""
import itertools

import numpy as np
import pytest

from bioelastic.mundo import bateria as B
from bioelastic.mundo import juegos


def serie(n=B.MES + 600, s=0):
    r = np.random.default_rng(s)
    h = np.arange(n) % 48
    return 40 + 15 * np.sin(2 * np.pi * (h - 20) / 48) + r.normal(0, 5, n), 7000 + 900 * np.sin(2 * np.pi * (h - 18) / 48) + r.normal(0, 50, n)


def mundo(p=None, d=None, **k):
    q, e = serie()
    return B.MundoBateria(B.cinta(q if p is None else p, e if d is None else d, 30), B.MES, B.ConfigBateria(**k))


def test_lo_que_se_ve_no_depende_de_lo_que_todavia_no_paso():
    """Se cambia todo desde la media hora que se está por jugar: lo visto hasta ahí, y al decidir en ella, es idéntico."""
    p, d = serie()
    k = B.MES + 333
    p2, d2 = p.copy(), d.copy()
    p2[k:], d2[k:] = -500.0, 1.0
    a, b = mundo(p, d), mundo(p2, d2)
    rng = np.random.default_rng(1)
    for _ in range(333):
        assert a.observar()[1:] == b.observar()[1:] and np.array_equal(a.observar().lineas, b.observar().lineas)
        x = int(rng.integers(3))
        a.paso(x), b.paso(x)
    assert np.array_equal(a.observar().lineas, b.observar().lineas) and a.observar().precio == b.observar().precio == p[k - 1]
    a.paso(1), b.paso(1)
    assert not np.array_equal(a.observar().lineas, b.observar().lineas)


def test_las_reglas_tampoco():
    p, d = serie()
    k = B.MES + 200
    p2 = p.copy()
    p2[k:] = 9999.0
    for hace in (B.MediaMovil, B.Perfil, lambda m: B.HoraFija(), lambda m: B.TablaQ(3)):
        m, n = mundo(p, d), mundo(p2, d)
        B.vivir(hace(m), m, 200), B.vivir(hace(n), n, 200)
        assert m.actos == n.actos


def test_puesto_y_habitual():
    p, d = serie()
    c = B.cinta(p, d, 30)
    for t in (B.MES, B.MES + 77):
        assert c.puesto[t] == pytest.approx(np.mean(p[t - 1 - B.SEMANA:t - 1] < p[t - 1]))
        assert c.habitual[t] == pytest.approx(np.median(p[t - B.MES:t]))


def test_la_plata_cierra_y_las_dos_cuentas_suman_lo_mismo():
    rng = np.random.default_rng(0)
    actos = [int(a) for a in rng.integers(3, size=500)] + [0] * 8           # termina vacía
    R = {}
    for cuenta in ("caja", "margen"):
        m = mundo(np.full(B.MES + 600, 50.0) + np.arange(B.MES + 600) % 7, cuenta=cuenta, cambio=1e-4)
        r = [m.paso(a).r_juego * m.c.habitual[m.i - 1] / 1e-4 for a in actos]
        assert m.carga == 0 and sum(r) == pytest.approx(sum(m.dinero))
        R[cuenta] = m.dinero
    assert R["caja"] == R["margen"]


def test_energia():
    m = mundo()
    E = m.E
    m.paso(B.ESPERA, 100, 1000)
    assert m.E == pytest.approx(E - 0.0004 - 100e-6 - 1000 * 4e-8)
    m.paso(B.DESCARGA)                      # vacía: no vende nada
    assert m.dinero == [0.0, 0.0] and m.carga == 0
    for _ in range(20):
        m.paso(B.CARGA)
    assert m.carga == B.NIVELES and m.dinero[-1] == 0.0
    p, d = serie()
    p[B.MES] = 15_000.0
    m = mundo(p, d)
    m.paso(B.CARGA)
    assert m.E == pytest.approx(0.5 - 0.3 - 0.0004) and m.dinero[0] == pytest.approx(-15_000 * 0.5 / 0.85)


def test_el_optimo_contra_todas_las_maneras():
    p = np.random.default_rng(5).uniform(-20, 100, 8)
    mejor = -np.inf
    for actos in itertools.product(range(3), repeat=8):
        c = v = 0
        for a, x in zip(actos, p):
            if a == B.CARGA and c < B.NIVELES:
                c, v = c + 1, v - x * 0.5 / 0.85
            elif a == B.DESCARGA and c > 0:
                c, v = c - 1, v + x * 0.5
        mejor = max(mejor, v)
    assert B.plan(p, 0.85)[0] == pytest.approx(mejor)
    m = mundo()
    o = B.Optimo(m)
    B.vivir(o, m)
    assert sum(m.dinero) == pytest.approx(o.valor)
    for otro in (B.HoraFija(), B.MediaMovil(mundo()), B.Perfil(mundo())):
        n = B.vivir(otro, mundo())
        assert 0 < sum(n.dinero) < o.valor


def test_la_red_vive_ahi_sin_nada_especial():
    m = mundo()
    ag = juegos.AgenteCerebro(B.Interfaz, 530000)
    B.vivir(ag, m, 120)
    assert m.t == 120 and len(m.episodios) == 2 and ag.red.ejes is not None and set(m.actos) <= {0, 1, 2}
    x = B.Interfaz.codificar(m.observar(), 2)
    assert len(x) == B.N_SENTIDOS and x[:B.N_OJO].sum() == 6 and x[-1] == 1.0


@pytest.mark.parametrize("cuenta", ["caja", "margen"])
def test_la_misma_vida_en_el_nucleo(cuenta):
    from bioelastic.mundo import nucleo
    try:
        nucleo.verificar()
    except nucleo.OrdenDistinto:
        pytest.skip("este proceso suma en otro orden")
    r = nucleo.vidas([nucleo.pedido_bateria(mundo(cuenta=cuenta), 530001, registrar=True)])[0]
    m, ag, reg = mundo(cuenta=cuenta), juegos.AgenteCerebro(B.Interfaz, 530001), []
    o = m.observar()
    while m.quedan:
        a = ag.paso(o)
        s, y = float(ag.spikes), float(ag.sinapsis)
        o = m.paso(a, s, y)
        reg.append([a, s, y, o.E, ag.V_prev])
    assert r["registro"] == reg
    assert np.allclose([e[2] for e in r["episodios"]], [e[2] for e in m.episodios])         # el sum de Python compensa el redondeo
    q = B.repetir(mundo(cuenta=cuenta), r["actos"])
    assert q.dinero == m.dinero and q.cargas == m.cargas
