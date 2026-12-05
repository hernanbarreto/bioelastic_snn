"""Área visual por defecto: pooling con solapamiento, triángulo denso, BN y WTA blando (SoftHebb)."""
import numpy as np
import pytest
from numpy.lib.stride_tricks import sliding_window_view

from bioelastic import Cortex, FeatureArea

SOFT = dict(rf=3, pool=4, pool_stride=2, pool_pad=1, max_features=16, theta=0.95,
            soft={}, bn={})


def _imgs(n, seed=0, size=14, C=1):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        img = np.zeros((size, size, C), dtype=np.float32)
        y, x = rng.integers(0, size - 5, size=2)
        if rng.integers(2):
            img[y:y + 5, x, :] = 1.0
        else:
            img[y, x:x + 5, :] = 1.0
        out.append(img + 0.05 * rng.random((size, size, C)).astype(np.float32))
    return out


def _train(a, xs, target=None):
    for i, x in enumerate(xs):
        a.encode(x); a.learn(None if target is None else i % 2)


def test_overlapping_pool_shape_and_max_with_padding():
    a = FeatureArea((14, 14, 1), **SOFT)
    assert (a.oh, a.ow) == (12, 12) and (a.ph, a.pw) == (6, 6)   # (12 + 2 - 4) // 2 + 1
    xs = _imgs(120)
    _train(a, xs)
    c = a.encode(xs[0])
    Pm, norms, vr, act, arg, code = a._cache
    n = a.n; live = a.alive[:n]
    u = act * norms[vr, None] * a.gn[:n]
    t = np.maximum(u - u[:, live].mean(axis=1, keepdims=True), 0.0); t[:, ~live] = 0.0
    sheet = np.zeros((a.oh * a.ow, n), dtype=np.float32); sheet[vr] = t
    S = np.pad(sheet.reshape(a.oh, a.ow, n), ((1, 1), (1, 1), (0, 0)), constant_values=-np.inf)
    ref = sliding_window_view(S, (4, 4), axis=(0, 1))[::2, ::2].max(axis=(3, 4))
    assert np.allclose(c[:, :, :n], ref, atol=1e-5)
    assert (c > 0).sum(axis=2).max() > n // 3                     # código denso donde hay señal


def test_soft_features_are_born_random_young_and_settle():
    a = FeatureArea((14, 14, 1), **SOFT)
    xs = _imgs(300)
    a.encode(xs[0]); a.learn()
    born = np.flatnonzero(a.alive)
    assert len(born) and np.allclose(a.gn[born], 25.0, rtol=0.2)    # nacen jóvenes (norma R)
    _train(a, xs[1:])
    assert a.alive.sum() == a.F and a.created == a.F                # crece hasta llenarse
    assert np.allclose(np.linalg.norm(a.W[a.alive], axis=1), 1.0, atol=1e-4)
    assert float(np.median(a.gn[a.alive])) < 25.0                   # convergen hacia norma 1


def test_soft_patch_birth_copies_the_patch():
    a = FeatureArea((14, 14, 1), **dict(SOFT, soft=dict(birth="patch")))
    x = _imgs(1)[0]
    a.encode(x)
    Pm, norms = a._cache[0], a._cache[1]
    a.learn()
    f = int(np.flatnonzero(a.alive)[0])
    cos = (Pm @ a.W[f]) / np.maximum(norms, 1e-6)
    assert cos.max() > 0.999


def test_local_error_does_not_touch_soft_dictionary():
    xs = _imgs(80)
    a = FeatureArea((14, 14, 1), **SOFT)
    b = FeatureArea((14, 14, 1), **SOFT, local=dict(lr=0.5), n_classes=2)
    _train(a, xs); _train(b, xs, target=True)
    assert np.array_equal(a.W, b.W) and np.array_equal(a.gn, b.gn)
    assert np.abs(b.clf.W).sum() > 0                                # el lector local sí aprende


def test_soft_state_roundtrip_keeps_norms():
    a = FeatureArea((14, 14, 1), **SOFT)
    xs = _imgs(60)
    _train(a, xs)
    b = FeatureArea((14, 14, 1), **SOFT)
    b.restore(a.state())
    assert np.array_equal(a.gn, b.gn)
    assert np.allclose(a.encode(xs[0]), b.encode(xs[0]))


def test_soft_rejects_incompatible_options():
    with pytest.raises(ValueError):
        FeatureArea((14, 14, 1), rf=3, pool=2, soft={}, support=4)
    with pytest.raises(ValueError):
        FeatureArea((14, 14, 1), rf=3, pool=2, soft=dict(birth="clone"))
    with pytest.raises(ValueError):
        FeatureArea((14, 14, 1), rf=3, pool=4, pool_stride=2, pool_pad=4)


def test_cortex_with_visual_areas_learns():
    areas = [dict(SOFT, local=dict(lr=0.5)),
             dict(rf=3, pool=4, pool_stride=2, pool_pad=1, max_features=32, theta=0.5, soft=dict(eta=0.005),
                  bn={}, local=dict(lr=0.5))]
    net = Cortex((14, 14, 1), 2, areas=areas, heads=[dict(source="input")],
                 projection=dict(source="all", balance=True), arbiter=0.01, replay=0.5, joint=False)
    xs = _imgs(200, seed=1)
    lab = [int(np.argmax(x.sum(axis=0)[:, 0]) > 0) for x in xs]      # dummy: se ejecuta, no mide
    for x, y in zip(xs, lab):
        net.step(x, y)
    assert net.areas[1].alive.sum() > 0
    assert all(c.shape == a.out_shape for c, a in zip(net._codes, net.areas))


def test_decor_whitens_channels_and_feeds_the_readers():
    a = FeatureArea((14, 14, 1), **dict(SOFT, decor=dict(eta=0.02, warm=5)), local=dict(lr=0.5), n_classes=2)
    xs = _imgs(400, seed=4)
    for i, x in enumerate(xs):
        a.encode(x); a.learn(i % 2)
    Y = np.stack([a.readable(a.encode(x)).reshape(-1, a.Fo) for x in xs[:200]]).reshape(-1, a.Fo)
    P = np.stack([a.encode(x).reshape(-1, a.Fo) for x in xs[:200]]).reshape(-1, a.Fo)
    live = a.alive
    def offdiag(M):
        C = np.corrcoef(M[:, live].T); np.fill_diagonal(C, 0.0)
        return float(np.nanmean(np.abs(C)))
    assert offdiag(Y) < offdiag(P)                                   # canales menos correlacionados
    idx, h = a._read_vec(a.encode(xs[0]))
    assert len(idx) == a.ph * a.pw * a.Fo and np.isclose(h @ h, 1.0, atol=1e-4)
    b = FeatureArea((14, 14, 1), **dict(SOFT, decor=dict(eta=0.02, warm=5)), local=dict(lr=0.5), n_classes=2)
    b.restore(a.state())
    assert np.allclose(a.potentials(a.encode(xs[1])), b.potentials(b.encode(xs[1])), atol=1e-5)


def test_cortex_projection_reads_decorrelated_code():
    areas = [dict(SOFT, decor=dict(warm=2), local=dict(lr=0.5))]
    net = Cortex((14, 14, 1), 2, areas=areas, heads=[dict(source="input")],
                 projection=dict(source="all", balance=True), arbiter=0.01)
    xs = _imgs(60, seed=5)
    for i, x in enumerate(xs):
        net.step(x, i % 2)
    net.forward(xs[0])
    a = net.areas[0]
    idx, h = net._pv
    y = a.readable(net._codes[0])
    assert len(idx) == np.count_nonzero(y)
    assert np.allclose(h, y[idx] / np.linalg.norm(y[idx]), atol=1e-5)
