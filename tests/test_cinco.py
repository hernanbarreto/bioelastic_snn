"""Las cinco piezas en W4: las cuentas recuperan lo que se puso, y la regla elige lo que dice el criterio."""
import itertools
import json
import pathlib
import sys

import numpy as np
import pytest
from test_choques import entorno  # noqa: F401

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "experiments"))
PIEZAS = ["pobre", "curiosa", "cuna", "menos", "arreglos"]


@pytest.fixture
def X(entorno, monkeypatch):  # noqa: F811
    import exp_cinco as X
    monkeypatch.setattr(X, "PIEZAS", PIEZAS)
    return X


def _E(X, mueren, anticipa=(0,) * 5, pares=None):
    """Efectos puestos a mano, con un poco de ruido entre semillas."""
    rng = np.random.default_rng(0)
    f = lambda una, q: np.array([[sum(u * b for u, b in zip(una, x)) + sum(v * x[a] * x[b] for (a, b), v in q.items()) for x in X.TODAS]] * 200)  # noqa: E731
    R = {}
    for k, una, q, s, signo in (("muere", mueren, pares or {}, 0.002, -1), ("anticipacion", anticipa, {}, 0.0002, 1)):
        R[k] = {e: signo * d for e, d in X.efectos(f(una, q) + rng.normal(0, s, (200, 32))).items()}
    return R


GANA = [True, False, True, False, False]


def test_recupera_piezas_y_pares(X):
    E = _E(X, (0.01, 0, 0.02, 0, 0), pares={(0, 2): 0.03})["muere"]
    assert np.isclose(-E[0, 2].mean(), 0.03, atol=1e-3) and np.isclose(-E[0,].mean(), 0.01 + 0.015, atol=1e-3) and abs(E[1,].mean()) < 1e-3
    assert len(E) == 15 and X.TODAS == list(itertools.product((0, 1), repeat=5))


def test_la_regla(X):
    ic = X.M.X.ic
    quedan = lambda *a, **k: [PIEZAS[i] for i in X.elegir(_E(X, *a, **k), GANA, ic)[0]]  # noqa: E731
    a_favor = (-0.002,) * 5
    assert quedan(a_favor) == PIEZAS
    assert quedan((-0.002, -0.002, 0.009, -0.002, -0.002)) == ["pobre", "curiosa", "menos", "arreglos"]
    assert "anticipación" in X.elegir(_E(X, a_favor, (-0.002, 0, 0, 0, 0)), GANA, ic)[1][0] and "pobre" not in quedan(a_favor, (-0.002, 0, 0, 0, 0))
    assert not {"pobre", "cuna"} <= set(quedan((-0.01,) * 5, pares={(0, 2): 0.012}))


def test_los_criterios():
    C = json.loads((RAIZ / "experiments" / "cinco_w4_criterios.json").read_text())
    a, b = C["mundos"]["w4"]["semillas"]
    J = json.loads((RAIZ / "experiments" / "conjunta08_criterios.json").read_text())
    assert (b - a) * 32 == 12_000 and list(C["piezas"]) == PIEZAS and J["reserva"]["semillas"][0] <= a and b <= J["reserva"]["semillas"][1]
    assert [bool(p["ganancia_demostrada_con_semillas_nuevas"]) for p in C["piezas"].values()] == GANA
