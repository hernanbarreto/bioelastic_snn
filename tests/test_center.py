"""Lecturas centradas (regla de covarianza): `Readout` las tiene apagadas por defecto; `Cortex`
las enciende por defecto en la proyección y los lectores locales (center=0 las apaga)."""
import numpy as np
import pytest

from bioelastic import Cortex, Readout


def _blob(rng, c, n=4):
    x = np.zeros((8, 8, 1), dtype=np.float32)
    r, k = divmod(c, 2)
    x[r * 4:(r * 4) + n, k * 4:(k * 4) + n, 0] = 1.0
    x += 0.1 * rng.random(x.shape).astype(np.float32)
    return np.clip(x, 0, 1)


def _deep(**kw):
    return Cortex((8, 8, 1), 4, areas=[dict(rf=3, pool=2, max_features=16, theta=0.8, local=dict(lr=0.5))],
                  heads=[dict(source="input")], projection=dict(source="all", balance=True),
                  replay=0.5, joint=False, arbiter=0.01, **kw)


def test_defaults():
    r = Readout(3)
    assert r.mu is None and r.center == 0.0
    net = _deep()
    assert net._config["center"] == 0.001 and net.proj.mu is not None and net.areas[0].clf.mu is not None
    off = _deep(center=0.0)
    assert off._config["center"] == 0.0 and off.proj.mu is None and off.areas[0].clf.mu is None


def test_reinforce_tracks_the_mean():
    rng = np.random.default_rng(3)
    net = _deep()
    for _ in range(10):
        net.forward(_blob(rng, int(rng.integers(4)))); net.reinforce(1.0)
    assert net.proj.mu_updates == 10 and net.areas[0].clf.mu_updates == 10


def test_centered_potentials_are_w_times_h_minus_mu():
    rng = np.random.default_rng(0)
    r = Readout(3, consolidation=0.0, capacity=20); r.n = 20
    r.W[:, :20] = rng.normal(size=(3, 20)).astype(np.float32)
    r.set_center(0.1)
    for _ in range(30):
        idx = rng.choice(20, 5, replace=False); r.track(idx, rng.random(5))
    idx = np.array([1, 4, 7]); h = np.array([0.2, 0.5, 0.3], dtype=np.float32)
    dense = np.zeros(20, dtype=np.float32); dense[idx] = h
    assert np.allclose(r.potentials(idx, h), r.W[:, :20] @ (dense - r.mu[:20]), atol=1e-5)
    # la primera muestra fija la media (promedio exacto al principio)
    q = Readout(2, capacity=4); q.n = 4; q.set_center(0.01)
    q.track(np.array([0, 2]), np.array([1.0, 0.5]))
    assert np.allclose(q.mu[:4], [1.0, 0.0, 0.5, 0.0])


def test_centering_makes_generalization_specific():
    """Entradas positivas = componente común + componente propia de cada una de 8 clases: sin
    centrar, enseñar un ejemplo de la clase 0 mueve casi igual a las otras; centrada, poco
    (con K clases, la parte cruzada esperada es -1/(K-1) de la propia)."""
    rng = np.random.default_rng(1)
    K, D = 8, 64
    common = np.flatnonzero(rng.random(D) < 0.5)

    def sample(c):
        v = np.zeros(D, dtype=np.float32)
        v[common] = 1.0
        own = np.arange(c * 8, c * 8 + 8)
        v[own] += (rng.random(8) < 0.7).astype(np.float32)
        idx = np.flatnonzero(v); h = v[idx] / np.linalg.norm(v[idx])
        return idx, h.astype(np.float32)

    def transfer(center):
        r = Readout(K, consolidation=0.0, capacity=D, lr=0.5); r.n = D
        if center:
            r.set_center(0.01)
            for _ in range(2000):
                r.track(*sample(int(rng.integers(K))))
        probes = {c: [sample(c) for _ in range(50)] for c in range(K)}
        before = {c: np.array([r.potentials(*s)[1] for s in probes[c]]) for c in range(K)}
        r.learn(*sample(0), target=1)
        after = {c: np.array([r.potentials(*s)[1] for s in probes[c]]) for c in range(K)}
        d = [float((after[c] - before[c]).mean()) for c in range(K)]
        return d[0], float(np.mean(d[2:]))                   # misma clase; otras (sin la del objetivo)

    g0, h0 = transfer(False)
    g1, h1 = transfer(True)
    assert g0 > 0 and h0 / g0 > 0.4                          # sin centrar, casi igual
    assert g1 > 0 and abs(h1) / g1 < 0.25                    # centrada, específica


def test_cortex_center_tracks_only_when_learning_or_observing(tmp_path):
    rng = np.random.default_rng(2)
    net = _deep(center=0.01)
    assert net._config["center"] == 0.01
    for _ in range(5):
        net.observe(_blob(rng, int(rng.integers(4))))
    n_obs = net.proj.mu_updates
    assert n_obs == 5 and net.areas[0].clf.mu_updates == 5
    for _ in range(200):
        c = int(rng.integers(4)); net.step(_blob(rng, c), c)
    assert net.proj.mu_updates == 205 and net.areas[0].clf.mu_updates >= 200
    mu = net.proj.mu.copy(); mu2 = net.areas[0].clf.mu.copy()
    hits = sum(net.predict(_blob(rng, c)) == c for c in rng.integers(4, size=100))
    assert np.array_equal(mu, net.proj.mu) and np.array_equal(mu2, net.areas[0].clf.mu)   # evaluar no la mueve
    assert hits >= 80
    path = tmp_path / "c.npz"
    net.save(path)
    twin = Cortex.load(path)
    assert np.array_equal(twin.proj.mu, net.proj.mu) and twin.proj.mu_updates == net.proj.mu_updates
    for c in rng.integers(4, size=50):
        x = _blob(rng, int(c))
        assert twin.predict(x) == net.predict(x)
        assert np.allclose(twin._V, net._V)


def test_center_rejects_unsupported_rules():
    with pytest.raises(ValueError):
        Readout(3, rule="mean").set_center(0.01)
    with pytest.raises(ValueError):
        Readout(3, recon_lock=3.0).set_center(0.01)
