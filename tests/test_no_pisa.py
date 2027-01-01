"""Una rama a medias solo se sigue cambiando si lo que ve es lo normal de ella (ramas.no_pisa; registro 6.48)."""
import numpy as np
import pytest

from bioelastic.mundo.cerebro import DE_LO_NUEVO
from bioelastic.mundo.ramas import Rama, Ramas


class Lado:
    def __init__(self, otra):
        self.otra, self.s = otra, 1.0


@pytest.mark.parametrize("no_pisa, ve, sigue", [(False, [0, 0, 1], True), (True, [0, 0, 1], False), (True, [1, 0, 0], True)])
def test_lo_que_no_es_de_ella_va_en_una_copia(no_pisa, ve, sigue):
    """Dejó una a medias y probó otra, que no sirvió. Lo que ve se parece más a la que dejó, pero no es lo normal de ninguna de las dos."""
    vivos = [np.zeros(3)]
    R = Ramas(vivos, 3, reconoce="ver", contrasta=True, vuelve=True, no_pisa=no_pisa)
    a, b = (Rama([np.full(3, v)], np.array(x, float), y, 0) for v, x, y in ((1.0, [1, 0, 0], False), (2.0, [0, 1, 0], True)))
    a.rango = b.rango = 0.9
    R.R, R.dejada, R.aguante, R.lados, R.cerca = [a, b], a, [(3.0, b)], [Lado(a)], np.array(ve, float)
    R._a_aprender()
    assert (R.actual is a) is sigue and vivos[0].tolist() == [1.0] * 3          # en los dos casos parte de lo que llevaba aprendido
    assert a.pesos[0].tolist() == [1.0] * 3


def test_apagada_por_defecto():
    assert "no_pisa" not in DE_LO_NUEVO and not Ramas([np.zeros(3)], 3).no_pisa
