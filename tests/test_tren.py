"""El tren simulado (bioelastic/mundo/tren.py): que la física sea la que dice, qué se ve y qué no, y la cuenta de cada viaje."""
import math

import numpy as np
import pytest

from bioelastic.mundo import juegos
from bioelastic.mundo import tren as T

M = T.TARA + 0.5 * T.GENTE
LLANO = T.Estado(0.0, 0.0, 0.0, 0, 0.0, False, 0.0)


def sigue(s, punto, n, tramo=0, masa=M, mu=T.SECO):
    for _ in range(n):
        s, _ = T.avanzar(s, punto, tramo, masa, mu)
    return s


def test_resistencia_de_davis():
    """A mano, en las unidades de 1926: 270 t en 24 ejes son 12.4 toneladas cortas por eje."""
    w, V = 270_000 / 907.185 / 24, 20 * 2.23694
    lb = 1.3 + 29 / w + 0.045 * V + 0.0005 * 110 * V ** 2 / (w * 4)
    assert T.resistencia(20.0, 270_000) == pytest.approx(lb / 2000 * 270_000 * 9.81)
    assert T.resistencia(0.0, M) < T.resistencia(10.0, M) < T.resistencia(20.0, M)


def test_la_energia_cierra():
    """Lo que puso el motor es lo que quedó en velocidad más lo que se llevaron la resistencia y la altura."""
    s, gastado = LLANO._replace(v=1.0), 0.0
    for _ in range(60):
        x, v = s.x, s.v
        s, _ = T.avanzar(s, 3, 0, M, T.SECO)
        gastado += (s.x - x) * (T.resistencia((v + s.v) / 2, M) + M * T.G * T.pendiente(0, (x + s.x) / 2))
    assert s.julios == pytest.approx(0.5 * (M + T.GIRA * T.TARA) * (s.v ** 2 - 1.0) + gastado, rel=0.01)


def test_mando_freno_y_tiron():
    a = [0.0]
    s = LLANO._replace(v=20.0)
    for _ in range(8):
        s, _ = T.avanzar(s, -4, 0, T.NOMINAL - T.GIRA * T.TARA, T.SECO)
        a.append(s.a)
    assert max(abs(np.diff(a[1:]))) <= T.TIRON * T.DT + 0.02 and s.a == pytest.approx(-1.0, abs=0.05)
    assert sigue(LLANO, -4, 20).x == 0.0                                    # frenado y quieto no se va para atrás
    assert sigue(LLANO, 4, 200).v <= T.V_MAX + 0.1


def test_mas_gente_frena_menos_y_mojado_patina():
    va = LLANO._replace(v=15.0)
    x = {k: sigue(va, -4, 80, masa=m, mu=mu).x for k, m, mu in (("vacío", T.TARA, 0.2), ("lleno", T.TARA + T.GENTE, 0.2), ("mojado", T.TARA, 0.05))}
    assert x["vacío"] < x["lleno"] < x["mojado"]
    assert x["mojado"] == pytest.approx(15 ** 2 / (2 * 0.05 * 9.81 / 1.08), rel=0.08)
    assert sigue(va, -4, 6, mu=0.05).patina and not sigue(va, -4, 6).patina


def test_la_red_no_recibe_ni_la_carga_ni_la_lluvia_ni_la_pendiente():
    """Dos mundos con distinta carga y adherencia, en el mismo lugar y a la misma velocidad: se ve lo mismo hasta que el tren responde distinto."""
    a, b = (T.MundoTren(T.ConfigTren(tarea="freno"), 3) for _ in range(2))
    b.masa, b.mu, b.llueve = T.TARA, 0.05, True
    assert np.array_equal(a._mirar(0.0, False, False).lineas, b._mirar(0.0, False, False).lineas)
    for _ in range(8):
        a.paso(T.BAJA), b.paso(T.BAJA)
    assert not np.array_equal(a.observar().lineas, b.observar().lineas)


def test_el_viaje_se_mide_y_se_paga():
    c = T.ConfigTren()
    assert T.nota(0.2, 3.0, 0.2, c) == pytest.approx(0.4) and T.nota(1.3, 0.0, 0.0, c) == pytest.approx(0.4 * math.exp(-1))
    assert T.nota(0.0, 25.0, 0.0, c) == pytest.approx(0.2) and T.nota(0.0, 0.0, 0.7, c) == pytest.approx(0.38)
    m = T.vivir(T.Clasico(), T.MundoTren(c, 1), 2000)
    V = m.viajes
    assert len(V) == len(m.episodios) > 8 and sum(v["pasos"] for v in V) == m.episodios[-1][1]
    q = T.medir(V)
    assert q["viajes"] == len(V) and 0 < q["en_la_marca"] <= q["llega"] <= 1
    quieto = T.vivir(type("Q", (), {"spikes": 0, "sinapsis": 0, "paso": lambda self, o: T.DEJA})(), T.MundoTren(c, 1), 700)
    assert quieto.viajes and not any(v["paro"] for v in quieto.viajes)      # no salir cuesta: se corta a la vez y media del horario


def test_sacudir_cuesta():
    m, n = (T.MundoTren(T.ConfigTren(sacude=c, kwh=0.0), 1) for c in (0.01, 0.0))
    for a in (2, 2, 0, 1, 2):
        antes = m.s.a
        x, y = m.paso(a), n.paso(a)
        assert x.r_juego == pytest.approx(y.r_juego - 0.01 * (m.s.a - antes) ** 2)
    assert sum(1 for _ in m.viajes) == 0


def test_el_que_conoce_la_fisica_le_gana_al_clasico():
    for tarea, n in (("freno", 800), ("viaje", 900)):
        R = []
        for f in (lambda m: T.Fisico(m, 30), lambda m: T.Clasico()):
            m = T.MundoTren(T.ConfigTren(tarea=tarea), 7)
            R.append(np.mean([e[2] for e in T.vivir(f(m), m, n).episodios]))
        assert R[0] > R[1]


def test_la_red_vive_ahi_sin_nada_especial():
    m = T.MundoTren(T.ConfigTren(tarea="freno"), 531000)
    ag = juegos.AgenteCerebro(T.Interfaz, 531000)
    T.vivir(ag, m, 150)
    assert m.t == 150 and m.episodios and ag.red.ejes is not None
    x = T.Interfaz.codificar(m.observar(), 2)
    assert len(x) == T.N_SENTIDOS and x[:T.N_OJO].sum() == pytest.approx(8.0) and x.min() >= 0.0 and x.max() <= 1.0


@pytest.mark.parametrize("tarea, pasos", [("freno", 1500), ("viaje", 1500), ("tramo", 1500)])
def test_la_misma_vida_en_el_nucleo(tarea, pasos):
    from bioelastic.mundo import nucleo
    try:
        nucleo.verificar()
    except nucleo.OrdenDistinto:
        pytest.skip("este proceso suma en otro orden")
    c = T.ConfigTren(tarea=tarea, lluvia=(0.5, 0.3))
    r = nucleo.vidas([nucleo.pedido_tren(531001, pasos, c, registrar=True)])[0]
    m, ag, reg = T.MundoTren(c, 531001), juegos.AgenteCerebro(T.Interfaz, 531001), []
    o = m.observar()
    for _ in range(pasos):
        a = ag.paso(o)
        s, y = float(ag.spikes), float(ag.sinapsis)
        o = m.paso(a, s, y)
        reg.append([a, s, y, o.E, ag.V_prev])
    assert r["registro"] == reg
    assert T.del_nucleo(r) == m.viajes and len(m.viajes) > 5
