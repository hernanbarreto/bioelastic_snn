"""Etapa 5, primera prueba: consolidación local por marcado y captura (bioelastic/dendritas/consolidacion.py),
en la red del banco (experiments/exp_externo.py, h3c_mc) y en el cerebro (CerebroTasas)."""
import json
import pathlib
import sys

import numpy as np
import pytest

from bioelastic.dendritas.consolidacion import MarcadoCaptura, Sorpresa, error_de_anticipacion
from bioelastic.mundo.cerebro import CerebroTasas
from bioelastic.mundo.genoma import Genoma

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "experiments"))
import exp_conjunciones as B  # noqa: E402
import exp_externo as X  # noqa: E402

G = Genoma.defecto().valores()


def _datos(n=40, d=20, k=4, seed=0):
    rng = np.random.default_rng(seed)
    return rng.random((n, d)).astype(np.float32), rng.integers(0, k, n)


def test_sorpresa_es_el_detector_de_g3_del_cerebro():
    """La misma secuencia de errores da los mismos modos en Sorpresa y en CerebroTasas, y la captura
    ocurre justo en las transiciones de «consolidado» a «aprender»."""
    rng = np.random.default_rng(4)
    err = np.concatenate([rng.uniform(0.6, 0.9, 300), rng.uniform(0.1, 0.3, 3000),
                          rng.uniform(0.7, 0.95, 400), rng.uniform(0.1, 0.4, 3000)])
    c = CerebroTasas(20, 6, G, np.random.default_rng(0), ocultas=(8, 8), semilla=3, periodo_critico=0,
                     compuerta="siempre", consolidacion=1.0)
    s = Sorpresa(4)
    x = np.zeros(20)
    x[0] = 1.0
    c.percibir(x, None)
    trans = []
    for t, e in enumerate(err):
        c.pred = np.array([1.0 - e, e / 3, e / 3, e / 3])
        antes = c.aprendiendo
        c.resultado(0, True, 1.0)
        if s.paso(float(e)):
            trans.append(t)
        assert c.aprendiendo == s.aprendiendo and abs(c.error - s.error) < 1e-12
        assert abs(c.error_lento - s.error_lento) < 1e-12
        if (not antes) and c.aprendiendo:
            assert trans and trans[-1] == t
    assert len(trans) >= 1 and c.cuenta["capturas"] == len(trans) == c.mc.capturas


def test_error_de_anticipacion_es_el_del_cerebro():
    o = np.array([[0.2, 0.9, 0.1, 0.0], [0.5, 0.5, 0.5, 0.5]], np.float32)
    e = error_de_anticipacion(o, [1, 3])
    p0 = (0.9 + 0.05) / (1.2 + 0.2)
    assert e[0] == pytest.approx(1 - p0) and e[1] == pytest.approx(0.75)


def test_marca_captura_y_retorno():
    rng = np.random.default_rng(0)
    W = [None, rng.standard_normal((3, 4))]
    b = [None, rng.standard_normal(3)]
    mc = MarcadoCaptura(W, b, [1], c=2.0, xi=0.1)
    W0 = W[1].copy()
    eta = 0.5
    om = np.zeros_like(W0)
    for _ in range(3):                                   # sin importancia: el cambio es el de la regla
        u = rng.standard_normal((3, 4)) * 0.1
        dw = mc.cambio(1, W[1], u, eta)
        assert np.array_equal(dw, u)
        mc.marcar(1, u, dw, eta)
        om += u * u / eta
        W[1] += dw
    assert np.allclose(mc.om[1], om)
    n = mc.capturar(W, b)
    Om = np.maximum(om, 0) / ((W[1] - W0) ** 2 + 0.1)
    assert np.allclose(mc.Om[1], Om) and np.array_equal(mc.ref[1], W[1]) and not mc.om[1].any()
    assert n == int(np.count_nonzero(om)) and mc.capturas == 1
    W[1] += 0.3                                         # se aleja del valor consolidado
    u = rng.standard_normal((3, 4)) * 0.1
    dw = mc.cambio(1, W[1], u, eta)
    k = np.minimum(eta * 2.0 * Om, 1.0)
    assert np.allclose(dw, u - k * 0.3)
    mc.marcar(1, u, dw, eta)
    assert np.allclose(mc.om[1], u * dw / eta)
    # el retorno nunca pasa el valor consolidado (min(1, ...)), y la marca negativa no se captura
    mc.Om[1][...] = 1e9
    assert np.allclose(mc.cambio(1, W[1], np.zeros_like(u), eta), -(W[1] - mc.ref[1]))
    mc.om[1][...] = -1.0
    Om_antes = mc.Om[1].copy()
    mc.capturar(W, b)
    assert np.array_equal(mc.Om[1], Om_antes)


def test_sin_captura_la_red_es_h3c():
    """Antes de la primera captura la importancia es cero y la red es la del proyecto, idéntica."""
    Xs, ys = _datos(n=60)
    a = X.RedTasas([20, 8, 6, 4], "h3c", 0.1, 3)
    m = X.RedTasas([20, 8, 6, 4], "h3c", 0.1, 3, c_mc=10.0, xi_mc=0.1)
    for i in range(0, 60, 5):
        a.train_batch(Xs[i:i + 5], ys[i:i + 5])
        m.train_batch(Xs[i:i + 5], ys[i:i + 5])
    assert m.mc.capturas == 0
    for l in (1, 2, 3):
        assert np.array_equal(a.W[l], m.W[l]) and np.array_equal(a.b[l], m.b[l])


def _flujo_con_cambio(n, cambio):
    X_, Y_ = B.flujo(0, n)
    Y_ = np.array(Y_).copy()
    Y_[cambio:] = (Y_[cambio:] + 1) % 4                   # cambian las reglas: sorpresa
    return X_, Y_


def test_banco_lote1_es_el_cerebro_con_consolidacion():
    """Con lote 1, h3c_mc del banco es paso a paso el cerebro con consolidación (resolución 0,
    aprendiendo siempre), con capturas incluidas."""
    n, cambio = 5000, 3500
    X_, Y_ = _flujo_con_cambio(n, cambio)
    c = CerebroTasas(17, 7, G, np.random.default_rng(1), eta=0.1, semilla=20_000, resolucion=0.0,
                     compuerta="siempre", periodo_critico=0, consolidacion=0.5, xi_consolidacion=0.1)
    r = X.RedTasas([17, 32, 32, 4], "h3c", 0.1, 20_000, c_mc=0.5, xi_mc=0.1)
    for t in range(n):
        if t:
            c.resultado(int(Y_[t - 1]), True, 1.0)
            r.train_batch(np.clip(X_[t - 1], 0, 1).astype(np.float32)[None], np.array([int(Y_[t - 1])]))
        c.percibir(X_[t], None)
    assert c.mc.capturas >= 1 and c.mc.capturas == r.mc.capturas
    for l in (1, 2, 3):
        assert np.allclose(c.red.W[l], r.W[l], atol=1e-4)
        assert np.allclose(c.mc.Om[l], r.mc.Om[l], rtol=1e-3, atol=1e-6)


def test_el_cerebro_cobra_la_captura_y_sin_consolidacion_no_cambia():
    n, cambio = 5000, 3500
    X_, Y_ = _flujo_con_cambio(n, cambio)
    kw = dict(eta=0.1, semilla=20_000, compuerta="siempre", periodo_critico=0)
    c = CerebroTasas(17, 7, G, np.random.default_rng(1), consolidacion=0.5, **kw)
    d = CerebroTasas(17, 7, G, np.random.default_rng(1), **kw)
    assert d.mc is None
    syn_cap = 0
    for t in range(n):
        if t:
            antes = c.cuenta["syn_consolidar"]
            c.resultado(int(Y_[t - 1]), True, 1.0)
            d.resultado(int(Y_[t - 1]), True, 1.0)
            if c.cuenta["syn_consolidar"] > antes:
                syn_cap += 1
                assert c.actividad()[1] >= c.cuenta["syn_consolidar"] - antes > 0
        c.percibir(X_[t], None)
        d.percibir(X_[t], None)
    assert c.cuenta["capturas"] >= 1 and syn_cap == c.cuenta["capturas"]
    assert d.cuenta["capturas"] == 0 and d.cuenta["syn_consolidar"] == 0


def test_corrida_corta_de_h3c_mc_registra_capturas(monkeypatch):
    rng = np.random.default_rng(0)
    ytr = np.repeat(np.arange(10), 60)
    Xtr = (rng.random((600, 784)) * 0.2).astype(np.float32)
    Xtr[np.arange(600), ytr * 70] = 1.0
    yte = np.repeat(np.arange(10), 10)
    Xte = (rng.random((100, 784)) * 0.2).astype(np.float32)
    Xte[np.arange(100), yte * 70] = 1.0
    spec = dict(X.BANCOS["smnist_mir"], por_tarea=50, ventana=10, ocultas=(16, 16))
    monkeypatch.setitem(X.BANCOS, "smnist_mir", spec)
    r = X.correr("smnist_mir", "h3c_mc", {"eta": 0.3, "c": 1.0}, 0, "med", datos=(Xtr, ytr, Xte, yte))
    caps = r["capturas_acumuladas_por_tarea"]
    assert len(caps) == 5 and caps == sorted(caps) and 0 <= r["A"] <= 1


def test_grilla_y_criterios_de_la_etapa5_son_los_preinscritos():
    crit = json.loads(X.CRITERIOS_E5.read_text())
    assert crit["semillas_medicion"] == list(X.SEMILLAS_MEDICION)
    assert crit["semillas_piloto"] == list(X.SEMILLAS_PILOTO)
    for banco, g in X.GRILLAS_E5.items():
        assert crit["bancos"][banco]["grilla"] == g["h3c_mc"]
        assert crit["bancos"][banco]["xi"] == X.BANCOS[banco]["xi_si"]
    hip1 = json.loads(X.HIPER.read_text())
    for banco, g in X.GRILLAS_E5.items():               # eta: la de h3c en la comparación 1
        assert g["h3c_mc"]["eta"] == [hip1[banco]["h3c"]["hp"]["eta"]]
    assert set(crit["criterio_principal"]["bancos"]) == {"pmnist_agem", "pmnist_hlop"}
