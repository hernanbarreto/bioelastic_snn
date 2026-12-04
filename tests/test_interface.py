"""Interfaz entre áreas: entrada estandarizada por canal (`bn`)."""
import numpy as np
import pytest

from bioelastic import Cortex, FeatureArea


def _imgs(n, seed=0, size=12):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        img = np.zeros((size, size, 1), dtype=np.float32)
        y, x = rng.integers(0, size - 5, size=2)
        if rng.integers(2):
            img[y:y + 5, x, 0] = 1.0
        else:
            img[y, x:x + 5, 0] = 1.0
        out.append(img + 0.05 * rng.random((size, size, 1)).astype(np.float32))
    return out


def test_bn_standardizes_input_and_updates_only_when_learning():
    rng = np.random.default_rng(3)
    a = FeatureArea((6, 6, 2), rf=2, pool=1, max_features=8, theta=0.5, k=2, bn=dict(tau=50.0))
    X = (rng.random((6, 6, 2)) * np.array([1.0, 5.0]) + np.array([2.0, 10.0])).astype(np.float32)
    a.encode(X)
    assert a.bn_n == 0                                   # evaluar no cambia las estadísticas
    a.encode(X); a.learn()
    assert a.bn_n == 1
    Xs = X.reshape(-1, 2)
    assert np.allclose(a.bn_mu, Xs.mean(axis=0), atol=1e-5)
    for _ in range(100):
        a.encode(X); a.learn()
    a.encode(X)
    Pm = a._cache[0]                                     # parches estandarizados
    first = Pm.reshape(-1, 2 * 2, 2)[:, 0, :]            # el píxel de arriba a la izquierda
    assert np.allclose(first.mean(axis=0), 0.0, atol=0.2)


def test_bn_state_roundtrip(tmp_path):
    areas = [dict(rf=3, pool=2, max_features=16, theta=0.9, k=2),
             dict(rf=2, pool=1, max_features=8, theta=0.5, k=2, bn={})]
    net = Cortex((12, 12, 1), 2, areas=areas, heads=[{}], projection=dict(source="all"))
    for i, img in enumerate(_imgs(30)):
        net.step(img, i % 2)
    net.save(tmp_path / "n.npz")
    net2 = Cortex.load(tmp_path / "n.npz")
    assert net2.areas[1].bn_n == net.areas[1].bn_n == 30
    assert np.allclose(net2.areas[1].bn_mu, net.areas[1].bn_mu)
    x = _imgs(1, seed=9)[0]
    assert net.forward(x) == net2.forward(x)
    assert np.allclose(net._codes[1], net2._codes[1])


def test_bn_rejects_nonneg():
    with pytest.raises(ValueError):
        FeatureArea((6, 6, 2), rf=2, pool=1, bn={}, nonneg=True)
