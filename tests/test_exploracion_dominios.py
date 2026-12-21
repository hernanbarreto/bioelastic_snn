"""Tests de las líneas exploratorias de cambio de dominio (experiments/exploracion_dominios.py)."""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
import exploracion_dominios as D  # noqa: E402


def test_h3c_es_la_regla_del_banco_de_conjunciones():
    from exp_conjunciones import RateSym
    rng = np.random.default_rng(0)
    ref, red = RateSym([17, 8, 6, 4], eta=0.1, seed=3), D.H3c([17, 8, 6, 4], 0.1, 3)
    T = np.eye(4, dtype=np.float32)
    for _ in range(30):
        x, y = rng.random(17).astype(np.float32), int(rng.integers(4))
        ref.step(x, T[y])
        red.step(x, T[y])
    for l in (1, 2, 3):
        assert np.allclose(ref.W[l], red.W[l], atol=1e-6)


def test_capa_fija_no_aprende():
    red = D.H3c([17, 16, 4], 0.1, 0, fijas=1)
    W1 = red.W[1].copy()
    red.step(np.ones(17, np.float32), np.eye(4, dtype=np.float32)[1])
    assert np.array_equal(W1, red.W[1])


def test_ciclo_tiene_el_largo_pedido():
    rng = np.random.default_rng(1)
    for L in D.LARGOS:
        T = D.ciclo(L, rng)
        a, b = 0, 1
        for _ in range(50):
            a, b = b, int(T[a, b])
        visto = [(a, b)]
        for _ in range(40):
            a, b = b, int(T[a, b])
            if (a, b) == visto[0]:
                break
            visto.append((a, b))
        assert len(visto) == L


def test_secuencia_cambia_cada_C_y_vuelven_repite():
    s, cam = D.secuencia(100, "vuelven", n=12_000, C=1_000)
    assert cam == list(range(1_000, 12_000, 1_000))
    # tras volver la misma tabla, la regla de orden 2 es la misma (segmentos 0 y 3)
    def pares(seg):
        t0 = seg * 1_000 + 50
        return {(int(s[t - 1]), int(s[t])): int(s[t + 1]) for t in range(t0, t0 + 900)}
    p0, p3 = pares(0), pares(3)
    comunes = set(p0) & set(p3)
    assert comunes and all(p0[k] == p3[k] for k in comunes)


def test_entradas_base_y_retardo_coinciden_y_laplace_es_la_traza():
    s = np.array([0, 1, 2, 3, 0, 2, 1, 3, 3, 0, 1], np.int64)
    base = D.entradas("base", s)
    ret = D.entradas("retardo3", s)
    assert base.shape == (10, 8) and ret.shape == (10, 12)
    assert np.array_equal(base, ret[:, :8])
    lap = D.entradas("laplace2", s)
    assert lap.shape == (10, 4 + 8)
    assert np.array_equal(lap[:, :4], base[:, :4])
    # la traza de tau 1 a mano para el símbolo 0
    r = np.exp(-1.0)
    f = 0.0
    sd = np.sqrt(0.1875 * (1 - r) / (1 + r))
    for t in range(10):
        f = r * f + (1 - r) * float(s[t] == 0)
        z = np.clip(0.5 * (f - 0.25) / sd, -2, 2)
        assert abs(lap[t, 4] - z) < 1e-5


def test_recuperacion():
    ok = np.ones(3_000, np.int8)
    ok[1_000:1_300] = 0
    rec, llega = D.recuperacion(ok, [1_000, 2_000], 1_000, ventana=100, previo=500)
    assert llega == [True, True]
    assert rec[0] == 300 + 90 and rec[1] == 100
    ok[2_000:] = 0
    rec, llega = D.recuperacion(ok, [2_000], 1_000, ventana=100, previo=500)
    assert rec == [1_000] and llega == [False]


def test_fase_es_la_union_de_fhrr():
    f, n = D.rasgos_fijos("fase128", 17, 0)
    x1 = np.zeros(17, np.float32); x1[[0, 3, 7]] = 1
    x2 = np.zeros(17, np.float32); x2[[0, 3, 8]] = 1
    z1, z2 = f(x1), f(x2)
    assert z1.shape == (n,)
    # cada fasor tiene módulo 1 y conjunciones que difieren en un ítem son casi ortogonales
    assert np.allclose(z1[:64] ** 2 + z1[64:] ** 2, 1, atol=1e-5)
    assert abs(float(z1 @ z2)) / 64 < 0.35
    # unión = suma de fases: el fasor de x1 es el producto de los fasores de sus ítems
    c = [f(np.eye(17, dtype=np.float32)[i]) for i in (0, 3, 7)]
    prod = np.prod([v[:64] + 1j * v[64:] for v in c], axis=0)
    assert np.allclose(prod, z1[:64] + 1j * z1[64:], atol=1e-4)


def test_tabla32_y_kwta():
    f, n = D.rasgos_fijos("tabla32", 17, 0)
    x = np.zeros(17, np.float32); x[[1, 5, 9]] = 1
    z = f(x)
    assert n == 32 and z.sum() == 1 and z[16 + 4 * 2 + 2] == 1
    g, m = D.rasgos_fijos("kwta128", 17, 0)
    assert g(x).sum() == 16 and m == 128


def test_ramas_aprende_un_xor():
    rng = np.random.default_rng(0)
    net = D.Ramas(3, 2, 16, 0.3, 0)
    X = np.array([[0, 0, 1], [0, 1, 1], [1, 0, 1], [1, 1, 1]], np.float32)
    y = np.array([0, 1, 1, 0])
    T = np.eye(2, dtype=np.float32)
    for _ in range(3_000):
        i = int(rng.integers(4))
        net.step(X[i], T[y[i]])
    pred = [int(np.argmax(net.step(X[i], T[y[i]])[-1])) for i in range(4)]
    assert pred == y.tolist()


def _lote(n=10, d=20, seed=0):
    rng = np.random.default_rng(seed)
    return rng.random((n, d)).astype(np.float32), rng.integers(0, 4, n)


def test_modos_h3c_es_redtasas():
    from exp_externo import RedTasas
    ref = RedTasas([20, 8, 4], "h3c", 0.1, 3)
    red = D.RedModos([20, 8, 4], "h3c", {"eta": 0.1}, 3)
    for s in range(5):
        X, y = _lote(seed=s)
        ref.train_batch(X, y)
        red.train_batch(X, y)
    for l in (1, 2):
        assert np.allclose(ref.W[l], red.red.W[l], atol=1e-5)


def test_modos_duro_y_suave_protegen_lo_consolidado():
    rng = np.random.default_rng(0)
    for tipo, hp in (("duro", {"eta": 0.1, "tau": 0.9}), ("suave", {"eta": 0.1, "alfa": 0.01})):
        red = D.RedModos([20, 8, 4], tipo, hp, 0)
        base = rng.random(20).astype(np.float32)
        for _ in range(30):     # tarea 1: entradas casi constantes (un modo dominante)
            X = (base + 0.01 * rng.standard_normal((10, 20))).astype(np.float32)
            red.train_batch(X, rng.integers(0, 4, 10))
        red.fin_tarea()
        xa = np.append(base, 1.0).astype(np.float32)
        proy = np.linalg.norm(xa @ red.P[1]) / np.linalg.norm(xa)
        assert proy < 0.1, (tipo, proy)
    assert red.modos_consolidados()[0] == 0     # suave no guarda modos explícitos


def test_salida_logit_desaprende_una_salida_saturada():
    red_h, red_l = D.H3c([4, 2], 0.1, 0), D.H3c([4, 2], 0.1, 0, salida="logit")
    e = [np.ones(4, np.float32), np.array([0.999, 0.001], np.float32)]
    t = np.array([0.0, 1.0], np.float32)
    dh, dl = red_h.deltas(e, t)[1], red_l.deltas(e, t)[1]
    assert np.all(np.abs(dh) < 0.01)            # H3c: la saturación anula el cambio
    assert dl[0] < -0.9 and dl[1] > 0.9          # log-odds: el error entero
    assert D.construir_exp("tabla32_logit", 0.1, 0).net.salida == "logit"


def test_modos_logit_cambia_solo_la_salida_y_su_retroalimentacion():
    red = D.RedModos([20, 8, 4], "logit", {"eta": 0.1}, 3)
    assert red.logit and red.tipo == "h3c"
    X, y = _lote(seed=1)
    W3 = red.red.W[2].copy()
    E = red.red.forward(X)
    red.train_batch(X, y)
    T = np.eye(4, dtype=np.float32)[y]
    esperado = W3 + (0.1 / len(y)) * ((T - E[2]).T @ E[1])
    assert np.allclose(red.red.W[2], esperado, atol=1e-5)
    assert D.RedModos([20, 8, 4], "vel_logit", {"eta": 0.1, "eps": 0.3}, 3).tipo == "vel"
