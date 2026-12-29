"""Una rama guardada a medias que después alcanza pasa a ser sabida (ramas.py, cumple; registro 6.45)."""
import numpy as np
import pytest

from bioelastic.mundo.ramas import Rama, Ramas
from bioelastic.mundo.suficiencia import Suficiencia


@pytest.mark.parametrize("cumple", [False, True])
def test_la_que_alcanza_deja_de_estar_a_medias(cumple):
    R, suf = Ramas([np.zeros(3)], 4, cumple=cumple), Suficiencia()
    r = Rama([np.zeros(3)], np.ones(4), False, 0)
    R.R, R.actual, R.prueba, R.van = [r], r, True, 1e9          # a prueba, y ya se sostuvo lo que pide darse por satisfecha
    assert R.suelta
    R.paso(suf, True, True)
    assert R.historia[-1][1] == "alcanza" and not R.prueba
    assert r.alcanza is cumple and R.suelta is not cumple


def test_apagada_por_defecto():
    from bioelastic.mundo.cerebro import RECUERDOS
    assert not RECUERDOS.get("cumple", False) and not Ramas([np.zeros(3)], 4).cumple
