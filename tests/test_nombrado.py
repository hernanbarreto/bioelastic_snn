"""Lo nombrado frente a lo inferido (`Cortex.teach(inferred=True)`): una pseudoetiqueta
dura no escribe el almacén (`store_inferred=False`, por defecto), las lecturas aprenden
igual, y el repaso puede reservarse para lo nombrado (`replay_named`)."""
import numpy as np

from bioelastic import Cortex


def _img(rng, c):
    x = rng.random((8, 8, 1)) * 0.2
    x[:, 2 * c:2 * c + 2, 0] += 1.0
    return x


def _net(**kw):
    return Cortex((8, 8, 1), 3, areas=[dict(rf=3, pool=2, max_features=16, theta=0.8)],
                  heads=[dict(source="input")], projection=dict(source="all"), replay=0.5, seed=0, **kw)


def _nombrar(net, rng):
    for c in range(3):
        net.forward(_img(rng, c)); net.teach(c)


def test_pseudoetiqueta_dura_no_crea_neuronas_en_el_almacen():
    rng = np.random.default_rng(0)
    net = _net()
    _nombrar(net, rng)
    mem = net.heads[0]
    n0 = mem.layer.n
    assert mem.named[:n0].all()
    W0 = net.proj.W.copy() if hasattr(net.proj, "W") else None
    for i in range(30):                                   # etiquetas equivocadas a propósito
        net.forward(_img(rng, i % 3)); net.teach((i + 1) % 3, inferred=True)
    assert mem.layer.n == n0
    if W0 is not None:                                    # la proyección sí aprende
        assert not np.allclose(W0, net.proj.W)


def test_con_store_inferred_la_pseudoetiqueta_crece_sin_marca_de_nombre():
    rng = np.random.default_rng(1)
    net = _net(store_inferred=True)
    _nombrar(net, rng)
    mem = net.heads[0]
    n0 = mem.layer.n
    for i in range(30):
        net.forward(_img(rng, i % 3)); net.teach((i + 1) % 3, inferred=True)
    assert mem.layer.n > n0
    assert mem.named[:n0].all() and not mem.named[n0:mem.layer.n].any()


def test_objetivo_blando_inferido_sigue_escribiendo_si_es_claro():
    rng = np.random.default_rng(2)
    net = _net()
    _nombrar(net, rng)
    mem = net.heads[0]
    n0 = mem.layer.n
    for i in range(30):
        q = np.full(3, 0.05); q[(i + 1) % 3] = 0.9
        net.forward(_img(rng, i % 3)); net.teach(soft=q, inferred=True)
    assert mem.layer.n > n0
    assert not mem.named[n0:mem.layer.n].any()


def test_replay_named_repasa_solo_lo_nombrado():
    rng = np.random.default_rng(3)
    net = _net(store_inferred=True, replay_named=1.0)
    _nombrar(net, rng)
    mem = net.heads[0]
    for i in range(30):
        net.forward(_img(rng, i % 3)); net.teach((i + 1) % 3, inferred=True)
    assert (~mem.named[:mem.layer.n]).any()
    vistos = []
    orig = net._replay_pattern
    net._replay_pattern = lambda x, c, space, m=None, j=-1: vistos.append(j) or orig(x, c, space, m, j)
    for _ in range(50):
        net._replay_one()
    assert vistos and all(mem.named[j] for j in vistos)


def test_las_marcas_de_nombre_se_guardan(tmp_path):
    rng = np.random.default_rng(4)
    net = _net(replay_named=0.5)
    _nombrar(net, rng)
    for i in range(10):
        net.observe(_img(rng, i % 3))
    p = tmp_path / "c.npz"
    net.save(p)
    net2 = Cortex.load(p)
    n = net.heads[0].layer.n
    assert np.array_equal(net.heads[0].named[:n], net2.heads[0].named[:n])
    assert net2.replay_named == 0.5 and not net2.store_inferred
