"""Tests de la comparación externa (experiments/exp_externo.py)."""
import json
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
import exp_externo as X  # noqa: E402


def _datos(n=40, d=20, k=4, seed=0):
    rng = np.random.default_rng(seed)
    return rng.random((n, d)).astype(np.float32), rng.integers(0, k, n)


def test_h3c_lote1_es_la_regla_de_la_red_del_proyecto():
    from exp_conjunciones import RateSym
    Xs, ys = _datos()
    ref = RateSym([20, 8, 6, 4], eta=0.1, seed=3)
    red = X.RedTasas([20, 8, 6, 4], "h3c", 0.1, 3)
    T = np.eye(4, dtype=np.float32)
    for x, y in zip(Xs, ys):
        ref.step(x, T[y])
        red.train_batch(x[None], np.array([y]))
    for l in (1, 2, 3):
        assert np.allclose(ref.W[l], red.W[l], atol=1e-6)
        assert np.allclose(ref.b[l], red.b[l], atol=1e-6)


@pytest.mark.parametrize("regla", ["fa", "bp"])
def test_fa_y_bp_lote1_son_los_de_ratenet(regla):
    from bioelastic.dendritas.rate import RateNet
    Xs, ys = _datos(seed=1)
    ref = RateNet([20, 8, 6, 4], mode=regla, eta=0.05, seed=5)
    red = X.RedTasas([20, 8, 6, 4], regla, 0.05, 5)
    T = np.eye(4, dtype=np.float32)
    for x, y in zip(Xs, ys):
        ref.step(x, T[y])
        red.train_batch(x[None], np.array([y]))
    for l in (1, 2, 3):
        assert np.allclose(ref.W[l], red.W[l], atol=1e-6)


def test_lote_es_la_media_de_la_regla_local_de_cada_muestra():
    Xs, ys = _datos(n=5, seed=2)
    a = X.RedTasas([20, 8, 6, 4], "h3c", 0.2, 7)
    W0 = [None] + [w.copy() for w in a.W[1:]]
    cambios = []
    for x, y in zip(Xs, ys):
        b = X.RedTasas([20, 8, 6, 4], "h3c", 0.2, 7)
        b.train_batch(x[None], np.array([y]))
        cambios.append([b.W[l] - W0[l] for l in (1, 2, 3)])
    a.train_batch(Xs, ys)
    for i, l in enumerate((1, 2, 3)):
        assert np.allclose(a.W[l] - W0[l], np.mean([c[i] for c in cambios], 0), atol=1e-6)


def test_reservorio_solo_aprende_la_salida_y_dfa_usa_el_error_de_salida():
    Xs, ys = _datos(n=6)
    r = X.RedTasas([20, 8, 6, 4], "res", 0.3, 1)
    W1, W3 = r.W[1].copy(), r.W[3].copy()
    r.train_batch(Xs, ys)
    assert np.array_equal(W1, r.W[1]) and not np.array_equal(W3, r.W[3])
    d = X.RedTasas([20, 8, 6, 4], "dfa", 0.3, 1)
    E = d.forward(Xs)
    T = np.eye(4, dtype=np.float32)[ys]
    D = d.deltas(E, T)
    d.Y[1][...] = 0.0                              # dfa no usa la realimentación capa a capa
    D2 = d.deltas(E, T)
    assert np.allclose(D[1], D2[1]) and np.abs(D[1]).sum() > 0
    assert d.B[1].shape == (8, 4)


def test_gradiente_del_mlp_y_fisher_por_muestra():
    Xs, ys = _datos(n=7, d=6, k=3, seed=4)
    m = X.MLPRelu([6, 5, 4, 3], seed=2, dtype=np.float64)
    gW, gb, fW, fb, _ = m.grads(Xs, ys, fisher=True)

    def perdida():
        z = m.salida(Xs)
        z = z - z.max(1, keepdims=True)
        return float(np.mean(np.log(np.exp(z).sum(1)) - z[np.arange(len(ys)), ys]))
    for l in (1, 2, 3):
        for (i, j) in [(0, 0), (1, 2)]:
            w0 = m.W[l][i, j]
            m.W[l][i, j] = w0 + 1e-6
            p1 = perdida()
            m.W[l][i, j] = w0 - 1e-6
            p0 = perdida()
            m.W[l][i, j] = w0
            assert abs((p1 - p0) / 2e-6 - gW[l][i, j]) < 1e-6
    suma = [None, 0, 0, 0]
    for x, y in zip(Xs, ys):
        g1 = m.grads(x[None], np.array([y]))[0]
        for l in (1, 2, 3):
            suma[l] = suma[l] + g1[l] ** 2
    for l in (1, 2, 3):
        assert np.allclose(suma[l], fW[l])


def test_ewc_acumula_fisher_y_ancla_y_si_acumula_importancia():
    Xs, ys = _datos(n=20, d=6, k=3, seed=5)
    e = X.MLPRelu([6, 5, 3], lr=0.1, seed=1, reg="ewc", lam=10.0, dtype=np.float64)
    e.train_batch(Xs[:10], ys[:10])
    e.train_batch(Xs[10:], ys[10:])
    F = [None] + [f / 20 for f in e.Fa[1:]]
    e.fin_tarea()
    for l in (1, 2):
        assert np.allclose(e.Fs[l], F[l]) and np.allclose(e.FT[l], F[l] * e.W[l])
    s = X.MLPRelu([6, 5, 3], lr=0.1, seed=1, reg="si", c=0.0, xi=0.1, dtype=np.float64)
    W0 = [None] + [w.copy() for w in s.W[1:]]
    g = s.grads(Xs, ys)[0]
    s.train_batch(Xs, ys)
    om = [None] + [-g[l] * (s.W[l] - W0[l]) for l in (1, 2)]
    s.fin_tarea()
    for l in (1, 2):
        assert np.allclose(s.Om[l], om[l] / ((s.W[l] - W0[l]) ** 2 + 0.1))
        assert np.array_equal(s.ref[l], s.W[l])


def test_medidas_olvido_bwt_y_muestras_hasta_el_criterio():
    acc = np.array([[0.9, np.nan, np.nan], [0.8, 0.95, np.nan], [0.6, 0.9, 0.97]])
    assert X.olvido(acc) == pytest.approx(((0.9 - 0.6) + (0.95 - 0.9)) / 2)
    assert X.bwt(acc) == pytest.approx(((0.6 - 0.9) + (0.9 - 0.95)) / 2)
    ok = np.array([0] * 100 + [1] * 100, np.int8)
    assert X.muestras_hasta(ok, 50, 0.9) == (150, True)
    assert X.muestras_hasta(np.zeros(200, np.int8), 50, 0.9) == (250, False)


def test_tareas_de_los_bancos():
    ytr = np.repeat(np.arange(10), 1200)
    yte = np.repeat(np.arange(10), 100)
    T = X.tareas("pmnist_agem", 0, ytr, yte)
    assert len(T) == 20 and all(sorted(t["perm"]) == list(range(784)) for t in T)
    assert len({tuple(t["perm"][:20]) for t in T}) == 20
    assert all(len(t["orden"]) == len(ytr) and len(set(t["orden"])) == len(ytr) for t in T)
    assert X.BANCOS["pmnist_agem"]["cal"] == (0, 3) and X.BANCOS["pmnist_agem"]["med"] == (3, 20)
    S = X.tareas("smnist_mir", 4, ytr, yte)
    assert len(S) == 5
    for k, t in enumerate(S):
        assert t["perm"] is None and len(t["orden"]) == 1000 == len(set(t["orden"]))
        assert set(ytr[t["orden"]]) == {2 * k, 2 * k + 1} and set(yte[t["test"]]) == {2 * k, 2 * k + 1}
    S2 = X.tareas("smnist_mir", 4, ytr, yte)
    assert all(np.array_equal(a["orden"], b["orden"]) for a, b in zip(S, S2))
    assert len(X.tareas("pmnist_hlop", 1, ytr, yte)) == 10


def test_corrida_corta_devuelve_las_medidas(monkeypatch):
    rng = np.random.default_rng(0)
    ytr = np.repeat(np.arange(10), 60)
    Xtr = (rng.random((600, 784)) * 0.2).astype(np.float32)
    Xtr[np.arange(600), ytr * 70] = 1.0
    yte = np.repeat(np.arange(10), 10)
    Xte = (rng.random((100, 784)) * 0.2).astype(np.float32)
    Xte[np.arange(100), yte * 70] = 1.0
    spec = dict(X.BANCOS["smnist_mir"], por_tarea=50, ventana=10, ocultas=(16, 16))
    monkeypatch.setitem(X.BANCOS, "smnist_mir", spec)
    datos = (Xtr, ytr, Xte, yte)
    for a, hp in (("h3c", {"eta": 0.3}), ("ewc", {"lr": 0.1, "lam": 10}), ("h3c_b1", {"eta": 0.1})):
        r = X.correr("smnist_mir", a, hp, 0, "med", datos=datos)
        assert r["n_tareas"] == 5 and len(r["acc"]) == 5 and 0 <= r["A"] <= 1
        assert len(r["muestras_por_tarea"]) == 5 and len(r["lca_Z"]) == 11
        assert (r["spikes_por_inferencia"] is not None) == a.startswith("h3c")
    r = X.correr("smnist_mir", "van_iid", {"lr": 0.1}, 0, "med", datos=datos)
    assert len(r["acc_final"]) == 5


def test_grillas_y_semillas_son_las_preinscritas():
    crit = json.loads(X.CRITERIOS.read_text())
    assert crit["semillas_medicion"] == list(X.SEMILLAS_MEDICION)
    assert crit["semillas_piloto"] == list(X.SEMILLAS_PILOTO)
    for banco, g in X.GRILLAS.items():
        assert crit["bancos"][banco]["grillas"] == g
        p = crit["bancos"][banco]["protocolo"]
        s = X.BANCOS[banco]
        assert p["lote"] == s["lote"] and p["ocultas"] == list(s["ocultas"])
        assert p["ventana"] == s["ventana"] and p["criterio"] == s["criterio"]


@pytest.mark.parametrize("reg", [None, "ewc", "si"])
def test_paso_del_mlp_es_sgd_con_su_penalidad(reg):
    Xs, ys = _datos(n=12, d=6, k=3, seed=6)
    m = X.MLPRelu([6, 5, 4, 3], lr=0.05, seed=3, reg=reg, lam=7.0, c=0.5, xi=0.1, dtype=np.float64)
    m.train_batch(Xs[:6], ys[:6])
    m.fin_tarea()
    W0 = [None] + [w.copy() for w in m.W[1:]]
    gW = m.grads(Xs[6:], ys[6:])[0]
    m.train_batch(Xs[6:], ys[6:])
    for l in (1, 2, 3):
        pen = 0.0
        if reg == "ewc":
            pen = 7.0 * (m.Fs[l] * W0[l] - m.FT[l])
        elif reg == "si":
            pen = 2 * 0.5 * m.Om[l] * (W0[l] - m.ref[l])
        assert np.allclose(m.W[l], W0[l] - 0.05 * (gW[l] + pen))


def test_regla_del_borde_extiende_la_grilla_hasta_dejar_el_borde(monkeypatch, tmp_path):
    monkeypatch.setattr(X, "SALIDA", tmp_path)
    monkeypatch.setitem(X.GRILLAS, "smnist_mir", {"h3c": {"eta": [0.01, 0.03, 0.1]}})

    def falso(banco, a, hp, s, fase="med", datos=None):
        return {"A": -abs(np.log(hp["eta"] / 0.004)), "muestras_media": 0.0, "cpu_s": 0.0}
    monkeypatch.setattr(X, "correr", falso)
    X.calibrar("smnist_mir", ["h3c"])
    assert X._extensiones("smnist_mir")["h3c"] == [{"eta": 0.003}, {"eta": 0.001}]
    assert X.elegir("smnist_mir", "h3c")["hp"] == {"eta": 0.003}
    assert X._paso("lam", 10000, False) == 1e5 and X._paso("eta", 1.0, False) == 3.0


def test_h3c_es_la_red_del_cerebro_por_defecto():
    from bioelastic.mundo.cerebro import _RedH3c
    Xs, ys = _datos(seed=8)
    ref = _RedH3c([20, 8, 6, 4], eta=0.1, seed=11)
    red = X.RedTasas([20, 8, 6, 4], "h3c", 0.1, 11)
    T = np.eye(4, dtype=np.float32)
    for x, y in zip(Xs, ys):
        ref.step(x, T[y])
        red.train_batch(x[None], np.array([y]))
    for l in (1, 2, 3):
        assert np.allclose(ref.W[l], red.W[l], atol=1e-6)
