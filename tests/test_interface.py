"""Interfaz entre áreas: código graduado hacia arriba (`up`) y entrada estandarizada (`bn`)."""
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


def test_up_does_not_change_own_code_or_learning():
    a = FeatureArea((12, 12, 1), rf=3, pool=2, max_features=16, theta=0.9, k=2)
    b = FeatureArea((12, 12, 1), rf=3, pool=2, max_features=16, theta=0.9, k=2, up=dict(power=1.0))
    for x in _imgs(150):
        ca, cb = a.encode(x), b.encode(x)
        assert np.array_equal(ca, cb)
        assert a.upward(ca) is ca                       # sin `up` sube el código propio
        a.learn(); b.learn()
    assert np.array_equal(a.W, b.W)


def test_up_is_graded_triangle_denser_than_kwta():
    a = FeatureArea((12, 12, 1), rf=3, pool=2, max_features=16, theta=0.9, k=2, up={})
    xs = _imgs(200)
    for x in xs:
        a.encode(x); a.learn()
    c = a.encode(xs[0]); u = a.upward(c)
    assert u.shape == c.shape and np.all(u >= 0.0)
    assert np.count_nonzero(u) > np.count_nonzero(c)    # denso: todo lo que supera la media
    # triángulo a mano en la célula simple que da el máximo de una compleja
    Pm, norms, vr, act, arg, code = a._cache
    live = a.alive[:a.n]
    t = np.maximum(act - act[:, live].mean(axis=1, keepdims=True), 0.0); t[:, ~live] = 0.0
    sheet = np.zeros((a.oh * a.ow, a.n), dtype=np.float32); sheet[vr] = t
    o = sheet.reshape(a.oh, a.ow, a.n)[:a.ph * 2, :a.pw * 2]
    ref = o.reshape(a.ph, 2, a.pw, 2, a.n).max(axis=(1, 3))
    assert np.allclose(u[:, :, :a.n], ref, atol=1e-6)


def test_cortex_sends_graded_code_up():
    areas = [dict(rf=3, pool=2, max_features=16, theta=0.9, k=2, up={}),
             dict(rf=2, pool=1, max_features=8, theta=0.5, k=2)]
    net = Cortex((12, 12, 1), 2, areas=areas, heads=[{}], projection=dict(source="all"))
    x = _imgs(1)[0]
    for i, img in enumerate(_imgs(50)):
        net.step(img, i % 2)
    net.forward(x)
    a1, a2 = net.areas
    ref = FeatureArea(a2.in_shape, rf=2, pool=1, max_features=8, theta=0.5, k=2)
    ref.W[:] = a2.W; ref.alive[:] = a2.alive; ref.n = a2.n
    assert np.allclose(ref.encode(a1.upward(net._codes[0])), net._codes[1])
    assert not np.allclose(a1.upward(net._codes[0]), net._codes[0])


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
    areas = [dict(rf=3, pool=2, max_features=16, theta=0.9, k=2, up={}),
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


def _flat_patches(n, seed=0):
    """Parches casi uniformes con poca variación: muchos rasgos casi iguales."""
    rng = np.random.default_rng(seed)
    return [(0.8 + 0.05 * rng.random((8, 8, 1))).astype(np.float32) for _ in range(n)]


def test_rival_separates_near_duplicate_features():
    def maxcos(a):
        W = a.W[:a.n][a.alive[:a.n]]; G = W @ W.T; np.fill_diagonal(G, -1.0)
        return float(np.median(G.max(axis=1)))
    xs = _flat_patches(300) + _imgs(300, size=8)
    kw = dict(rf=3, pool=2, max_features=16, theta=0.999, k=2)
    a = FeatureArea((8, 8, 1), **kw)
    b = FeatureArea((8, 8, 1), **kw, rival=dict(lr=0.4))
    for x in xs:
        a.encode(x); a.learn(); b.encode(x); b.learn()
    assert b.rivaled > 0
    assert maxcos(b) < maxcos(a) - 0.01
    assert np.allclose(np.linalg.norm(b.W[:b.n][b.alive[:b.n]], axis=1), 1.0, atol=1e-5)


def test_rival_moves_second_best_away_from_patch():
    a = FeatureArea((3, 3, 1), rf=3, pool=1, max_features=3, theta=0.5, k=1, neurogenesis=False,
                    rival=dict(lr=0.5))
    x = np.ones((3, 3, 1), dtype=np.float32); xh = x.ravel() / 3.0
    rng = np.random.default_rng(0)
    for f, c in enumerate((0.99, 0.9, 0.2)):             # coseno con el parche: 0.99, 0.9, 0.2
        v = rng.standard_normal(9); v -= (v @ xh) * xh; v /= np.linalg.norm(v)
        a.W[f] = (c * xh + np.sqrt(1 - c * c) * v).astype(np.float32)
    a.alive[:3] = True; a.n = 3
    before = a.W[:3] @ xh
    a.encode(x); a.learn()
    after = a.W[:3] @ xh
    assert after[0] > before[0]                          # el ganador se acerca
    assert after[1] < before[1]                          # el rival se aleja
    assert np.isclose(after[2], before[2])               # el resto no cambia
