"""Tests del prototipo de piramidales de dos compartimentos (bioelastic.dendritas)."""
import numpy as np
import pytest

from bioelastic.dendritas import DendriticNet, Params
from bioelastic.dendritas.rate import RateNet


def _single(c, x_on=True, bias=0.06, alpha=1.0, seed=0, **kw):
    p = Params(c=c, alpha=alpha, eta_ip=0.0, eta_pv=0.0, bias0=bias, **kw)
    net = DendriticNet([20, 10], 1, p, seed=seed)
    x = np.full(20, 1.0 if x_on else 0.0, np.float32)
    return net, x


def test_burst_requires_basal_and_apical():
    # apical sin despolarizar (c = 0, sin enseñanza): hay eventos pero ninguna ráfaga
    net, x = _single(c=0.0)
    net.step(x, -1, learn=False)
    assert net.cnt_e[1].sum() > 0 and net.cnt_b[1].sum() == 0
    # apical despolarizado sin entrada basal (ni corriente tónica): ni eventos ni ráfagas
    net, x = _single(c=4.0, x_on=False, bias=0.0)
    net.step(x, -1, learn=False)
    assert net.cnt_e[1].sum() == 0 and net.cnt_b[1].sum() == 0
    # coincidencia: hay ráfagas, y nunca más que eventos
    net, x = _single(c=4.0, alpha=3.0)
    net.step(x, -1, learn=False)
    assert net.cnt_b[1].sum() > 0
    assert np.all(net.cnt_b[1] <= net.cnt_e[1])


def test_burst_in_hidden_layer_needs_feedback():
    # sin despolarización tónica ni enseñanza, la capa oculta no recibe ráfagas de arriba
    p = Params(c=0.0, eta_ip=0.0, eta_pv=0.0)
    net = DendriticNet([20, 30, 10], 1, p, seed=1)
    net.step(np.ones(20, np.float32), -1, learn=False)
    assert net.cnt_e[1].sum() > 0 and net.cnt_b[1].sum() == 0


@pytest.mark.parametrize("c,label,sign", [(2.0, 0, 1), (0.0, -1, -1)])
def test_plasticity_sign(c, label, sign):
    # ráfaga con traza presináptica: LTP; spike aislado: LTD; sin traza: nada.
    # Con enseñanza fuerte el apical queda muy por encima de c (casi todo evento es ráfaga);
    # con c = 0 y sin enseñanza el apical no se despolariza (todo evento es aislado).
    # Estadístico sobre 40 semillas (criterio fijado antes de correr en
    # results/corte_rust/criterios.json): lo estructural se exige en cada semilla; la fracción de
    # sinapsis activas que cambian (las que no, son de neuronas que dispararon antes del primer
    # spike de esa entrada) tiene media >= 0.90 y percentil 10 >= 0.80.
    frac = []
    for seed in range(40):
        net, x = _single(c=c, alpha=4.0, r_hi=10.0, e_max=0.0, g_soma=0.0, seed=seed)
        x[10:] = 0.0
        W0 = net.W[1].copy()
        net.record(True)
        net.step(x, label, learn=True)
        e, b = net.rec["e"][1], net.rec["b"][1]
        dW = net.W[1] - W0
        active = net.cnt_e[1] > 0
        assert active.any()
        dWa = dW[:10][:, active]                   # sin traza aún en el evento: dW = 0
        # En t = 0 el apical de salida todavía no recibió la enseñanza (p = pb): un evento sin
        # ráfaga ahí deja LTD antes de la LTP. Desde t = 1, con enseñanza, todo evento es ráfaga,
        # y el signo se exige en las neuronas sin ese evento (ver results/corte_rust/criterios.json).
        limpio = np.ones(active.sum(), bool)
        if sign > 0:
            assert np.all(b[1:][e[1:] > 0] == 1.0)
            limpio = ~((e[0] > 0) & (b[0] == 0))[active]
        assert np.all(np.sign(dWa[:, limpio]) != -sign)
        assert np.all(dW[10:] == 0)                # presinápticas mudas no cambian
        assert np.all(dW[:, ~active] == 0)         # postsinápticas sin evento no cambian
        frac.append(np.mean(dWa != 0))
    assert np.mean(frac) >= 0.90 and np.percentile(frac, 10) >= 0.80, (np.mean(frac), np.percentile(frac, 10))


@pytest.mark.parametrize("fb_learn,extra", [(False, {}), (True, {}),
                                             (False, dict(graded=4, gnorm=1))])
def test_updates_are_local_by_construction(fb_learn, extra):
    """Cada cambio de peso se reconstruye exactamente con señales de sus dos extremos.

    W_l: traza presináptica (capa l-1) y evento/ráfaga postsináptico (capa l).
    S_l: evento/ráfaga postsináptico (capa l) y traza presináptica de la SST (capa l+1).
    Y_l: evento/ráfaga presináptico (capa l+1) y traza postsináptica (capa l).
    La etiqueta, los pesos de otras capas y los errores de arriba no aparecen en la cuenta.
    """
    p = Params(fb_learn=fb_learn, T=30, lam=0.05, eta_s=1e-2, **extra)
    net = DendriticNet([12, 16, 14, 6], 3, p, seed=3)
    rng = np.random.default_rng(0)
    for _ in range(5):                               # estado no trivial
        net.step(rng.random(12).astype(np.float32), int(rng.integers(3)))
    W0 = [None] + [w.copy() for w in net.W[1:]]
    S0 = [None] + [s.copy() for s in net.S[1:-1]]
    Y0 = [None] + [y.copy() for y in net.Y[1:-1]]
    net.record(True)
    net.step(rng.random(12).astype(np.float32), 1, learn=True)
    r = net.rec
    for l in range(1, net.L + 1):
        d = (r["b"][l] - p.pb - p.lam) * r["e"][l]           # (T, n_l), sólo en eventos
        exp = net.eta[l] * r["x"][l - 1].T @ d               # (n_{l-1}, n_l)
        np.testing.assert_allclose(net.W[l] - W0[l], exp, rtol=1e-3, atol=1e-6)
    for l in range(1, net.L):
        expS = p.eta_s * r["x"][l + 1].T @ ((r["b"][l] - p.pb) * r["e"][l])  # (n_{l+1}, n_l)
        np.testing.assert_allclose(net.S[l] - S0[l], expS, rtol=1e-3, atol=1e-6)
        dY = net.Y[l] - Y0[l]
        if fb_learn:
            expY = p.eta_y * ((r["b"][l + 1] - p.pb - p.lam) * r["e"][l + 1]).T @ r["x"][l]
            np.testing.assert_allclose(dY, expY, rtol=1e-3, atol=1e-6)
        else:
            assert np.all(dY == 0)


def test_no_learning_in_inference():
    p = Params()
    net = DendriticNet([12, 16, 4], 2, p, seed=0)
    W = [w.copy() for w in net.W[1:]]
    net.step(np.ones(12, np.float32), -1, learn=False)
    assert all(np.array_equal(a, b) for a, b in zip(W, net.W[1:]))


def test_reservoir_only_trains_output():
    net = DendriticNet([12, 16, 4], 2, Params(), seed=0, reservoir=True)
    W1 = net.W[1].copy(); W2 = net.W[2].copy()
    for _ in range(5):
        net.step(np.ones(12, np.float32), 0)
    assert np.array_equal(W1, net.W[1]) and not np.array_equal(W2, net.W[2])


def test_rate_bp_gradient_matches_numeric():
    net = RateNet([5, 4, 3], mode="bp", eta=1e-3, seed=0)
    net.W = [None] + [w.astype(np.float64) for w in net.W[1:]]   # precisión para la derivada
    net.b = [None] + [b.astype(np.float64) for b in net.b[1:]]
    x = np.random.default_rng(0).random(5); t = np.array([1.0, 0.0, 0.0])
    loss = lambda: 0.5 * np.sum((t - net.forward(x)[-1]) ** 2)
    W = net.W[1]; i, j, h = 2, 3, 1e-5
    W[i, j] += h; lp = loss(); W[i, j] -= 2 * h; lm = loss(); W[i, j] += h
    num = -(lp - lm) / (2 * h)
    W0 = W.copy(); net.step(x, t)
    assert np.isclose((net.W[1][i, j] - W0[i, j]) / 1e-3, num, rtol=1e-3)


def test_population_updates_are_ensemble_averages():
    """Con ensambles de m neuronas, el cambio de W de cada unidad es el promedio, sobre el
    ensamble, de los mismos productos locales (traza presináptica media por evento/ráfaga)."""
    m = 3
    p = Params(T=30, pop=m, noise=0.05)
    net = DendriticNet([12, 8, 6, 4], 2, p, seed=5)
    rng = np.random.default_rng(1)
    for _ in range(3):
        net.step(rng.random(12).astype(np.float32), int(rng.integers(2)))
    W0 = [None] + [w.copy() for w in net.W[1:]]
    net.record(True)
    net.step(rng.random(12).astype(np.float32), 1, learn=True)
    r = net.rec
    for l in range(1, net.L + 1):
        mp = int(net.m[l - 1]); ml = int(net.m[l])
        xb = r["x"][l - 1].reshape(p.T, -1, mp).mean(2)                 # (T, U_{l-1})
        d = ((r["b"][l] - p.pb - p.lam) * r["e"][l]).reshape(p.T, -1, ml).sum(2) / ml
        np.testing.assert_allclose(net.W[l] - W0[l], net.eta[l] * xb.T @ d, rtol=1e-3, atol=1e-6)


def test_population_neurons_are_not_clones():
    # con ruido de membrana independiente, las neuronas de un ensamble no disparan igual
    p = Params(pop=4, noise=0.1)
    net = DendriticNet([20, 5, 4], 2, p, seed=0)
    net.step(np.ones(20, np.float32), -1, learn=False)
    e = net.cnt_e[1].reshape(5, 4)
    assert np.any(e.std(1) > 0)


def test_graded_burst_size_and_coincidence():
    K = 4
    net, x = _single(c=4.0, alpha=3.0, graded=K)
    net.record(True)
    net.step(x, -1, learn=False)
    b = net.rec["b"][1][net.rec["e"][1] > 0]
    assert b.size > 0 and np.allclose(b * K, np.round(b * K)) and b.min() >= 0 and b.max() <= 1
    assert set(np.unique(b).tolist()) - {0.0, 1.0}     # graduada, no sí/no
    net, x = _single(c=0.0, graded=K)                  # sin apical: tamaño 0 siempre
    net.step(x, -1, learn=False)
    assert net.cnt_e[1].sum() > 0 and net.cnt_b[1].sum() == 0


def test_sin_cargo_ni_biblioteca_falla_con_mensaje_claro(monkeypatch, tmp_path):
    """Si el núcleo Rust no está compilado y no hay cargo, el error dice qué hacer."""
    from bioelastic.dendritas import net as N
    monkeypatch.setattr(N, "_lib", None)
    monkeypatch.setattr(N, "_cargo", lambda: None)
    monkeypatch.setattr(N, "_SO", tmp_path / "no_existe.so")
    monkeypatch.delenv("DENDRITAS_LIB", raising=False)
    with pytest.raises(RuntimeError, match="Falta cargo"):
        N._load()


def _local_mask(up, uu, fan, rng):
    mk = np.zeros((up, uu), bool)
    for v in range(uu):
        mk[rng.choice(up, fan, replace=False), v] = True
    return mk


@pytest.mark.parametrize("extra", [{}, dict(graded=3, gnorm=1), dict(pop=2, noise=0.05, decay=1e-3)])
def test_local_list_equals_dense_with_frozen_zeros(extra):
    """La red local (listas) da bit a bit lo mismo que la densa con máscara, donde las sinapsis
    fuera del parche están en 0 y congeladas; y esas sinapsis siguen en 0 después de aprender."""
    rng = np.random.default_rng(0)
    conn = [_local_mask(20, 12, 6, rng), None]
    out = {}
    for mode in ("lista", "mascara"):
        net = DendriticNet([20, 12, 6], 3, Params(T=40, **extra), seed=4, conn=conn, conn_mode=mode)
        r = np.random.default_rng(1)
        res = []
        for _ in range(15):
            res.append(net.step(r.random(20).astype(np.float32), int(r.integers(3))).copy())
        out[mode] = (np.array(res), [w.copy() for w in net.W[1:]], [c.copy() for c in net.cnt_e[1:]])
    a, b = out["lista"], out["mascara"]
    assert np.array_equal(a[0], b[0])
    assert all(np.array_equal(x, y) for x, y in zip(a[1], b[1]))
    assert all(np.array_equal(x, y) for x, y in zip(a[2], b[2]))
    assert np.all(a[1][0][~conn[0]] == 0)                 # sinapsis ausentes congeladas en 0
    assert np.any(a[1][0][conn[0]] != 0)


def test_full_mask_equals_dense():
    """Con todas las sinapsis presentes, la red local es bit a bit la densa de siempre."""
    out = []
    for conn in (None, [np.ones((20, 12), bool), None]):
        net = DendriticNet([20, 12, 6], 3, Params(T=40), seed=4, conn=conn)
        r = np.random.default_rng(1)
        res = [net.step(r.random(20).astype(np.float32), int(r.integers(3))).copy() for _ in range(10)]
        out.append((np.array(res), net.W[1].copy()))
    assert np.array_equal(out[0][0], out[1][0]) and np.array_equal(out[0][1], out[1][1])


@pytest.mark.parametrize("local", [False, True])
def test_hetero_keeps_input_weight_sum(local):
    """Con plasticidad heterosináptica de suma cero, la suma de los pesos de entrada de cada
    neurona de la capa plástica no cambia al aprender (dentro del redondeo)."""
    rng = np.random.default_rng(0)
    conn = [_local_mask(20, 12, 6, rng), None] if local else None
    net = DendriticNet([20, 12, 6], 3, Params(T=40, hetero=1), seed=2, conn=conn)
    s0 = net.W[1].sum(0).copy()
    r = np.random.default_rng(1)
    W0 = net.W[1].copy()
    for _ in range(20):
        net.step(r.random(20).astype(np.float32), int(r.integers(3)))
    assert not np.array_equal(W0, net.W[1])
    np.testing.assert_allclose(net.W[1].sum(0), s0, atol=1e-4)
    if local:
        assert np.all(net.W[1][~conn[0]] == 0)
