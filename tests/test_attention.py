import numpy as np

from bioelastic import Cortex
from bioelastic.attention import AttentionArea


def _sheet(rng, H=6, W=6, F=4, base=0.3):
    """Lámina de distractores: el rasgo 0 en todas las posiciones con fuerza variable."""
    C = np.zeros((H, W, F), dtype=np.float32)
    C[:, :, 0] = base * (0.5 + rng.random((H, W)))
    return C


def test_attention_is_off_by_default():
    net = Cortex((8, 8, 1), 3, areas=[dict(rf=3, pool=2, max_features=6)])
    assert net.att is None and "attention" not in net._config


def test_inhibition_of_return_never_looks_twice_at_the_same_window():
    rng = np.random.default_rng(0)
    a = AttentionArea((9, 9, 4), 3, T=3, win=3, mode="fixed", seed=1)
    for _ in range(20):
        a.forward(_sheet(rng, 9, 9))
        ps = [sp["p"] for sp in a._last["steps"]]
        for t in range(1, len(ps)):
            for u in range(t):
                w = a._win[ps[u]]
                assert ps[t] not in set(w[w >= 0].tolist())
        a.learn(0)


def test_a_query_for_a_feature_concentrates_attention_where_it_is():
    rng = np.random.default_rng(1)
    a = AttentionArea((6, 6, 4), 3, T=1, beta=1.0, tau=0.1, mode="fixed", seed=2)
    a.explore = False
    C = _sheet(rng)
    C[4, 1, 0] = 0.0
    C[4, 1, 2] = 0.2                                      # rasgo 2, débil, en un solo lugar
    a.forward(C)
    assert a._last["steps"][0]["p"] != 4 * 6 + 1          # por energía mira otro lado
    a.qf0[2] = 2.0                                        # consulta: «buscá el rasgo 2»
    a.forward(C)
    sp = a._last["steps"][0]
    assert sp["p"] == 4 * 6 + 1 and sp["alpha"][4 * 6 + 1] > 0.5


def _corner_task(mode, steps=1500, seed=3):
    """La clase sólo se ve en la esquina (0, 0), con poca energía; el resto es ruido."""
    rng = np.random.default_rng(seed)
    a = AttentionArea((6, 6, 4), 2, T=1, win=1, tau=0.3, beta=1.0, mode=mode, where=False,
                      lr_query=0.05, theta=0.9, seed=seed)
    corner = []
    for _ in range(steps):
        y = int(rng.integers(2))
        C = _sheet(rng, base=0.5)
        C[0, 0, :] = 0.0
        C[0, 0, 1 + y] = 0.5
        a.forward(C)
        corner.append(a._last["steps"][0]["alpha"][0])
        a.learn(y)
    return float(np.mean(corner[:100])), float(np.mean(corner[-200:]))


def test_dopamine_per_glimpse_teaches_the_query_where_the_class_is():
    before, after = _corner_task("learn")
    fixed_before, fixed_after = _corner_task("fixed")
    assert after > 0.5 and after > 5 * before
    assert fixed_after < 0.1                              # control: sin aprender no va


def test_units_are_born_pruned_and_evicted_with_stable_ids():
    rng = np.random.default_rng(4)
    a = AttentionArea((6, 6, 8), 3, T=3, max_units=12, theta=0.95, probation=30,
                      survival_hits=5, maintain_every=10, seed=5)
    for _ in range(200):
        C = (rng.random((6, 6, 8)) * (rng.random((6, 6, 8)) < 0.3)).astype(np.float32)
        a.forward(C)
        a.learn(int(rng.integers(3)))
    L = a.layer
    assert L.n <= 12 and L.created > 12 and (L.evicted + L.pruned) > 0
    ids = a.ids[:L.n]
    assert len(set(ids.tolist())) == L.n and ids.max() < 12
    free = sorted(set(range(12)) - set(ids.tolist()))
    assert sorted(a._free) == free
    if free:                                              # un lugar libre no lee nada
        assert np.all(a.R.W[:, free] == 0.0) and np.all(a.Qf[:, free] == 0.0)


def test_cortex_with_attention_learns_and_roundtrips(tmp_path):
    rng = np.random.default_rng(6)
    net = Cortex((10, 10, 1), 2, areas=[dict(rf=3, pool=2, max_features=8, local=dict(lr=0.5))],
                 heads=[dict(source="input")], projection=dict(source="all", balance=True),
                 arbiter=0.01, attention=dict(T=2, max_units=64), seed=7)

    def img(c):
        x = np.zeros((10, 10, 1), dtype=np.float32)
        r = int(rng.integers(0, 4))
        if c == 0:
            x[r + 2, 2:8, 0] = 1.0
        else:
            x[2:8, r + 2, 0] = 1.0
        return x
    hits = 0
    for i in range(300):
        c = int(rng.integers(2))
        hits += net.step(img(c), c) == c if i >= 200 else 0
    assert hits / 100 > 0.8
    assert net.att.units() > 0 and len(net.beta) == 4
    path = tmp_path / "att.npz"
    net.save(path)
    net2 = Cortex.load(path)
    net.att.explore = False; net2.att.explore = False
    for _ in range(5):
        x = img(int(rng.integers(2)))
        assert net.predict(x) == net2.predict(x)
        assert np.allclose(net._V, net2._V)
        assert np.allclose(net.att.code, net2.att.code)
