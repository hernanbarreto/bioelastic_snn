"""Acrobot y atrapar: contrato de mundo y de interfaz (bioelastic/mundo/acrobot.py, atrapar.py)."""
import numpy as np
import pytest

from bioelastic.mundo import acrobot as AC
from bioelastic.mundo import atrapar as AT

CASOS = [(AC, AC.MundoAcrobot, AC.ConfigAcrobot), (AT, AT.MundoAtrapar, AT.ConfigAtrapar)]


@pytest.mark.parametrize("mod,Mundo,Cfg", CASOS)
def test_contrato_y_determinismo(mod, Mundo, Cfg):
    a, b = Mundo(Cfg(), 3), Mundo(Cfg(), 3)
    rng = np.random.default_rng(0)
    for _ in range(1500):
        u = int(rng.integers(mod.N_ACTOS))
        o, p = a.paso(u, 900.0, 3000.0), b.paso(u, 900.0, 3000.0)
        assert o == p
        x = mod.codificar(o, u)
        assert x.shape == (mod.N_SENTIDOS,) and x.min() >= 0.0 and x.max() <= 1.0
        assert mod.simbolo(o) in (-1, 0, 1, 2, 3) and (mod.simbolo(o) == -1) == o.nuevo
    assert a.episodios and sum(e[3] for e in a.episodios) <= a.t


def test_atrapar_paga_y_cobra():
    c = AT.ConfigAtrapar(basal=0.0, por_spike=0.0)
    m = AT.MundoAtrapar(c, 0)
    ag, E = AT.AgenteSeguidor(), m.E
    for _ in range(9):
        o = m.paso(ag.paso(m.observar()))
    assert o.fin and o.antes.r_juego == 1.0 and m.E == pytest.approx(E + 0.05)


def test_acrobot_corta_a_los_500():
    m = AC.MundoAcrobot(AC.ConfigAcrobot(), 0)
    for _ in range(500):
        o = m.paso(AC.NADA)
    assert o.corte and not o.fin and m.episodios[0][2] == -500
