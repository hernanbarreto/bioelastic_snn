"""Tests del banco de conjunciones de orden 2 (experiments/exp_conjunciones.py)."""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
import exp_conjunciones as B  # noqa: E402


def test_flujo_trae_anterior_y_actual_y_el_par_decide():
    X, Y = B.flujo(3, 3000)
    assert X.shape == (3000, 17) and set(np.unique(Y)) <= {0, 1, 2, 3}
    tabla = {}
    for x, y in zip(X, Y):
        c = (int(np.argmax(x[:3])), int(np.argmax(x[3:7])), int(np.argmax(x[7:11])))
        assert x[:3].sum() == 1 and x[3:7].sum() == 1 and x[7:11].sum() == 1
        assert tabla.setdefault(c, int(y)) == int(y)        # el par (anterior, actual) determina
    assert len(tabla) == 24
    uno = {}
    for (k, cur, _), y in tabla.items():
        uno.setdefault((k, cur), set()).add(y)
    assert any(len(v) > 1 for v in uno.values())           # el actual solo no alcanza


def test_correr_corto_devuelve_ventanas():
    r = B.correr("bp", 3, 0.3, n=4800)
    assert len(r["ventanas"]) == 2 and 0 <= r["acierto_final"] <= 1
    r = B.correr("S", 3, 2e-3, n=2400)
    assert r["spikes_por_presentacion"] > 0
