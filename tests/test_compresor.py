"""El mundo del compresor (bioelastic/mundo/compresor.py): nada del futuro, qué paga y qué cuesta, y la cuenta de avisos. Sin bajar datos."""
import numpy as np
import pytest

from bioelastic.mundo import compresor as P
from bioelastic.mundo import juegos

N = 12 * P.DIA
FALLA = (("2020-02-08 00:00", "2020-02-08 12:00", "2020-02-09 00:00"),)


def datos(s=0):
    r = np.random.default_rng(s)
    M = np.abs(r.normal(1, 0.1, (N, 15)))
    M[:, 7] = r.uniform(0.7, 1.0, N)
    M[:, 11] = 0.0
    filas = np.full(N, 60)
    filas[700:760] = 0
    i, f = (P.ventana(x) for x in FALLA[0][:2])
    M[i:f, 7] = 0.0
    return filas, M, r.uniform(7, 9, N), r.integers(0, 4, N)


def mundo(d=None, **k):
    return P.MundoCompresor(P.serie(*(d or datos()), FALLA), P.ConfigCompresor(**k))


def test_lo_que_se_ve_no_depende_de_lo_que_todavia_no_paso():
    a = datos()
    b = tuple(x.copy() for x in datos())
    k = 900
    b[0][k + 20:k + 40], b[1][k:], b[2][k:], b[3][k:] = 0, 5.0, 0.0, 99
    A, B = P.serie(*a, FALLA), P.serie(*b, FALLA)
    n = int(np.searchsorted(A.cuando, k))
    assert np.array_equal(A.lineas[:n], B.lineas[:n]) and np.array_equal(A.puesto[:n], B.puesto[:n]) and np.array_equal(A.trabajo[:n], B.trabajo[:n])
    assert not np.array_equal(A.lineas[n:n + 10], B.lineas[n:n + 10])


def hasta(m, fecha):
    while m.s.cuando[m.i] < P.ventana(fecha):
        m.paso(P.SEGUIR)


def test_la_falla_que_nadie_aviso_se_conoce_cuando_termino():
    m = mundo()
    r = {}
    while m.quedan:
        o = m.paso(P.SEGUIR)
        r[int(m.s.cuando[m.i])] = o.r_juego
    assert {k for k, v in r.items() if v < 0} == {P.ventana(FALLA[0][1])}
    assert sum(v for v in r.values()) == pytest.approx(0.002 * len(r) - 0.3)


@pytest.mark.parametrize("fecha, sirve", [("2020-02-05 12:00", False), ("2020-02-06 12:00", True), ("2020-02-08 09:00", True), ("2020-02-08 10:30", False)])
def test_avisar(fecha, sirve):
    m = mundo()
    hasta(m, fecha)
    r = [m.paso(P.AVISAR if k == 0 else P.SEGUIR).r_juego for k in range(36)]
    assert m.observar().en_taller is False and len(m.avisos) == 1
    assert r[:35].count(0.0) >= 34 and r[35] == (0.1 if sirve else 0.0)
    resto = [*r, *(m.paso(P.SEGUIR).r_juego for _ in range(m.quedan))]
    assert (min(resto) < 0) is not sirve
    q = P.medir(m.avisos, m.s)
    assert q["avisadas"] == int(sirve) and q["falsos"] == int(fecha == "2020-02-05 12:00")


def test_en_el_taller_avisar_no_hace_nada():
    m = mundo()
    for _ in range(72):
        m.paso(P.AVISAR)
    assert len(m.avisos) == 2


def test_las_reglas_y_el_azar():
    m = P.vivir(P.NoPara(), mundo())
    q = P.medir(m.avisos, m.s)
    assert q["fallas"] == ["a tiempo"] and q["falsos"] == 0 and 0 < q["azar"]["p"] < 0.5
    assert P.medir([], m.s)["avisadas"] == 0
    todo = P.vivir(type("S", (P._Regla,), {"paso": lambda self, o: P.AVISAR})(), mundo())
    q = P.medir(todo.avisos, todo.s)
    assert q["fallas"] == ["antes"] and q["azar"]["avisadas"] > 0.9          # avisar siempre acierta siempre, y el azar lo dice


def test_la_red_vive_ahi_sin_nada_especial():
    m = mundo()
    ag = juegos.AgenteCerebro(P.Interfaz, 531000)
    P.vivir(ag, m, 150)
    assert m.t == 150 and ag.red.ejes is None
    x = P.Interfaz.codificar(m.observar(), 1)
    assert len(x) == P.N_SENTIDOS and x[:P.N_OJO].sum() == 16
