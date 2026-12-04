"""Repaso también al observar (`Cortex.observe` con `replay` > 0): lo nombrado se
recodifica con las áreas de ahora y vuelve a entrenar las lecturas."""
import numpy as np

from bioelastic import Cortex


def _img(rng, c):
    x = rng.random((8, 8, 1)) * 0.2
    x[:, 2 * c:2 * c + 2, 0] += 1.0
    return x


def _net(replay):
    return Cortex((8, 8, 1), 3, areas=[dict(rf=3, pool=2, max_features=16, theta=0.8)],
                  heads=[dict(source="input")], projection=dict(source="all"), replay=replay, seed=0)


def test_observar_repasa_a_la_tasa_de_replay():
    rng = np.random.default_rng(0)
    net = _net(0.5)
    for c in range(3):
        net.forward(_img(rng, c)); net.teach(c)
    r0 = net.replays
    for i in range(40):
        net.observe(_img(rng, i % 3))
    assert net.replays - r0 == 20


def test_sin_replay_observar_no_toca_la_proyeccion_por_repaso():
    rng = np.random.default_rng(1)
    net = _net(0.0)
    for c in range(3):
        net.forward(_img(rng, c)); net.teach(c)
    r0 = net.replays
    for i in range(20):
        net.observe(_img(rng, i % 3))
    assert net.replays == r0


def test_sin_nada_nombrado_observar_no_falla():
    rng = np.random.default_rng(2)
    net = _net(0.5)
    for i in range(10):
        net.observe(_img(rng, i % 3))
    assert net.replays == 0
