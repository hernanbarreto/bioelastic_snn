"""Arbitraje por fiabilidad entre los votantes de `Cortex` (ver `Cortex._calibrate`)."""
import numpy as np
import pytest

from bioelastic import Cortex


def _net(**kw):
    return Cortex((8, 8, 1), 10, areas=[dict(rf=3, pool=2, max_features=16, theta=0.8)],
                  heads=[dict(source="input")], projection=dict(source="all"), joint=False, **kw)


def _blob(rng, c):
    img = np.zeros((8, 8, 1), dtype=np.float32)
    img[(c // 4) * 2:(c // 4) * 2 + 3, (c % 4) * 2:(c % 4) * 2 + 3, 0] = 1.0
    return np.clip(img + rng.normal(0, 0.05, img.shape).astype(np.float32), 0, 1)


def test_one_class_witness_gets_the_bayesian_weight():
    """Un votante que vota a una sola clase con precisión r entre C termina con la ganancia
    del testigo bayesiano: g / T = log((C - 1) r / (1 - r)); uno que acierta casi siempre,
    con más peso que uno que acierta 1 de 5."""
    rng = np.random.default_rng(0)
    net = _net(); C = net.C; T = net.temperature
    net.gain = {"h0": 1.0, "proj": 1.0}; net._vnames = ["h0", "proj"]; net._w = np.ones(2, dtype=np.float32)
    r = (0.2, 0.9)
    avg = {"h0": 0.0, "proj": 0.0}
    for t in range(20000):
        y = int(rng.integers(C))
        votes = []
        for ri in r:
            z = np.zeros(C, dtype=np.float32)
            z[y if rng.random() < ri else int((y + rng.integers(1, C)) % C)] = 1.0
            votes.append((z, T))
        net._votes_last = votes
        net._calibrate(y)
        if t >= 10000:                                 # media temporal (la estimación en línea fluctúa)
            for k in avg:
                avg[k] += net.gain[k] / 10000
    for name, ri in zip(("h0", "proj"), r):
        assert avg[name] / T == pytest.approx(np.log((C - 1) * ri / (1 - ri)), rel=0.1)
    assert net.gain["h0"] < 0.4 * net.gain["proj"]


def test_weights_follow_the_gains_and_zero_rate_is_the_plain_sum():
    rng = np.random.default_rng(1)
    plain = Cortex.GAIN_LR
    try:
        Cortex.GAIN_LR = 0.0
        net = _net()
        for _ in range(300):
            c = int(rng.integers(10)); net.step(_blob(rng, c), c)
        assert set(net.gain.values()) == {1.0}
        net.forward(_blob(rng, 3))
        V = sum(z for z, _ in net._votes_last)
        assert np.array_equal(net._V, V)
    finally:
        Cortex.GAIN_LR = plain
    net = _net()
    for _ in range(300):
        c = int(rng.integers(10)); net.step(_blob(rng, c), c)
    g = np.array([net.gain[n] for n in net._vnames])
    assert len(g) == 2 and not np.all(g == 1.0) and g.max() > 0
    net.forward(_blob(rng, 3))
    w = g / g.max()
    V = sum(np.float32(wi) * z for wi, (z, _) in zip(w, net._votes_last))
    assert np.allclose(net._V, V, atol=1e-6)
    assert max(w) == 1.0


def test_wrong_reward_lowers_the_gain_of_a_confident_wrong_voter():
    net = _net(); C = net.C; T = net.temperature
    net.gain = {"h0": 1.0, "proj": 1.0}; net._vnames = ["h0", "proj"]; net._w = np.ones(2, dtype=np.float32)
    sure = np.zeros(C, dtype=np.float32); sure[4] = 1.0
    flat = np.zeros(C, dtype=np.float32)
    net._votes_last = [(sure, T), (flat, T)]
    net._calibrate(wrong=4)
    assert net.gain["h0"] < 1.0 and net.gain["proj"] == 1.0   # el que no apostó no cambia


def test_gain_is_saved_and_a_new_voter_starts_at_one(tmp_path):
    rng = np.random.default_rng(2)
    net = _net()
    for _ in range(200):
        c = int(rng.integers(10)); net.step(_blob(rng, c), c)
    path = tmp_path / "c.npz"
    net.save(path)
    twin = Cortex.load(path)
    assert twin.gain == net.gain
    g = dict(net.gain)
    net.add_head(source="input", seed=5)               # entra entre el almacén y la proyección
    net.forward(_blob(rng, 1))
    assert net._vnames == ["h0", "h1", "proj"]
    assert net.gain["h1"] == 1.0 and net.gain["h0"] == g["h0"] and net.gain["proj"] == g["proj"]


def test_replay_also_measures_reliability_leaving_the_memory_out():
    """En el repaso, el almacén vota por el recuerdo sin el propio recuerdo (el más parecido de
    los demás) y la proyección por lo reactivado: los dos calibran su fiabilidad ahí también."""
    rng = np.random.default_rng(3)
    net = Cortex((8, 8, 1), 10, areas=[dict(rf=3, pool=2, max_features=16, theta=0.8)],
                 heads=[dict(source="input", episodic=True, layer=dict(max_neurons=60))],
                 projection=dict(source="all"), joint=False, replay=1.0)
    for _ in range(200):
        c = int(rng.integers(10)); net.step(_blob(rng, c), c)
    mem = net.heads[0]
    x = mem.episode(0)
    z = net._recall_others(mem, 0, x)
    n = mem.layer.n
    sim = (mem.episodes[:n].astype(np.float32) @ x) / np.maximum(mem.ep["norm"][:n], 1e-6)
    sim[0] = -np.inf
    assert np.array_equal(z, mem.readout.W[:, int(np.argmax(sim))])
    g = dict(net.gain)
    net._replay_pattern(x, int(mem.ep["y"][0]), "input", mem, 0)
    assert net.gain["h0"] != g["h0"] and net.gain["proj"] != g["proj"]
