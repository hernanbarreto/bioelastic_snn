"""Split-CIFAR (experiments/exp_split_cifar.py): referencias locales y puntos de control."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))

import exp_split_cifar as E  # noqa: E402


def _img(rng):
    return rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)


def test_cnn_erace_incoming_batch_does_not_touch_absent_classes():
    m = E.Replay(0, 10, net="cnn2", ace=True, mem=20, lr=1e-3)
    rng = np.random.default_rng(0)
    X = rng.random((4, E.DIM)).astype(np.float32); Y = np.array([3, 3, 4, 4], dtype=np.int64)
    M = np.zeros((4, 10), dtype=np.float32); M[:, [3, 4]] = 1.0
    Wo = m.cnn.Wo.copy()
    m._step(X, Y, M)
    assert np.array_equal(m.cnn.Wo[:, 5], Wo[:, 5])
    assert not np.array_equal(m.cnn.Wo[:, 3], Wo[:, 3])


def test_replay_reservoir_holds_m_images_and_predicts_only_seen_classes():
    m = E.Replay(1, 10, net="mlp", ace=False, mem=30, lr=0.1)
    rng = np.random.default_rng(1)
    for t in range(200):
        m.sup(E.enc(_img(rng)), 0 if t < 100 else 1)
    assert m.n == 30 and m.seen_n == 200 and m.stats()["stored"] == 30
    S = np.stack([E.enc(_img(rng)).ravel() for _ in range(20)])
    assert set(m.predict_batch(S).tolist()) <= {0, 1}


def test_cortex_checkpoint_round_trip_is_bit_exact(tmp_path):
    rng = np.random.default_rng(2)
    xs = [(E.enc(_img(rng)), int(rng.integers(10))) for _ in range(40)]
    a = E.make("c2+proj.ace=true+budget=20", 0, "cifar10")
    for s, y in xs[:20]:
        a.sup(s, y)
    E.save_ckpt(tmp_path / "a.pkl", dict(agent=a))
    b = E.load_ckpt(tmp_path / "a.pkl")["agent"]
    for s, y in xs[20:]:
        a.sup(s, y); b.sup(s, y)
    assert a.stats()["stored"] == 20
    for s, _ in xs[:5]:
        assert a.predict(s) == b.predict(s)
        assert np.array_equal(a.net._V, b.net._V)
