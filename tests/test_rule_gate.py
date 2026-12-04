"""Compuerta de la regla aprendida (`ChainRule(gate=...)`): opción apagada por defecto."""
import numpy as np

from bioelastic.posterior import ChainRule


def _episode(rng, sure_a: float, sure_b: float, n: int = 2):
    pa = [np.full(10, (1 - sure_a) / 9) for _ in range(n)]
    pb = [np.full(10, (1 - sure_b) / 9) for _ in range(n)]
    for x, sure in [(x, sure_a) for x in pa] + [(x, sure_b) for x in pb]:
        x[int(rng.integers(10))] = sure
    return pa, pb, [int(d) for d in rng.integers(10, size=n)], int(rng.integers(2))


def test_gate_off_is_unchanged():
    rng = np.random.default_rng(0)
    a, b = ChainRule(seed=3), ChainRule(seed=3, gate=0.0)
    for _ in range(20):
        pa, pb, d, y = _episode(rng, 0.9, 0.5)
        a.learn(pa, pb, d, y); b.learn(pa, pb, d, y)
    assert np.array_equal(a.T, b.T) and np.array_equal(a.E, b.E)
    assert np.allclose(a.column_weights(pa, pb), 1.0)


def test_gate_downweights_unsure_columns():
    rng = np.random.default_rng(1)
    pa, pb, d, y = _episode(rng, 0.1, 0.1)                   # percepción casi uniforme
    g = ChainRule(seed=0, gate=2.0); g0 = ChainRule(seed=0)
    T0 = g.T.copy()
    g.learn(pa, pb, d, y); g0.learn(pa, pb, d, y)
    added, added0 = (g.T - T0).sum(), (g0.T - T0).sum()
    assert abs(added0 - len(d)) < 1e-9                       # sin compuerta: una cuenta por columna
    assert added < 0.01 * added0
    pa2, pb2, d2, y2 = _episode(rng, 0.99, 0.99)             # percepción segura: casi todo pasa
    T1 = g.T.copy(); g.learn(pa2, pb2, d2, y2)
    assert (g.T - T1).sum() > 0.9 * len(d2)


def test_gate_uses_the_perception_alone_when_given():
    rng = np.random.default_rng(2)
    pa, pb, d, y = _episode(rng, 0.99, 0.99)
    unsure = ([np.full(10, 0.1)] * len(d), [np.full(10, 0.1)] * len(d))
    g = ChainRule(seed=0, gate=2.0); T0 = g.T.copy()
    g.learn(pa, pb, d, y, conf=unsure)
    assert (g.T - T0).sum() < 0.01 * len(d)
