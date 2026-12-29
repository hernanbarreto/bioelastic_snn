"""Lo que una rama recuerda de otra no se guarda por dirección de memoria (ramas.py, turnos.py; registro 6.44)."""
import gc

import numpy as np

from bioelastic.mundo.ramas import Lado, Rama, Ramas


def _rama() -> Rama:
    return Rama([np.zeros(3)], np.ones(4), True, 0)


def test_una_rama_nueva_no_hereda_las_marcas_de_una_borrada():
    """Python vuelve a usar la dirección de lo que se borró: guardadas por id, la rama nueva nacía con las marcas de otra."""
    R = Ramas([np.zeros(3)], 4)
    a, vieja = _rama(), _rama()
    R.R, R.duena, R.lados = [a, vieja], a, [Lado(vieja, 7.0, 30)]
    R._guardar_marcas()
    assert a.marcas[vieja] == (7.0, 30)
    R.lados, R.R = [], [a]
    del vieja
    gc.collect()
    nuevas = [_rama() for _ in range(200)]                      # alguna cae donde estaba la borrada
    assert not any(n in a.marcas for n in nuevas) and all(isinstance(k, Rama) for k in a.marcas)
