"""Etapa 5, segunda prueba: proyección ortogonal hebbiana con captura por sorpresa
(bioelastic/dendritas/proyeccion.py), en la red del banco (experiments/exp_externo.py, h3c_hlop) y en
el cerebro (CerebroTasas)."""
import json
import pathlib
import sys

import numpy as np
import pytest

from bioelastic.dendritas.proyeccion import (CircuitoLateral, ProyeccionHebbiana, Sorpresa,
                                             error_de_anticipacion)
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
    rng = np.random.default_rng(4)
    err = np.concatenate([rng.uniform(0.6, 0.9, 300), rng.uniform(0.1, 0.3, 3000),
                          rng.uniform(0.7, 0.95, 400), rng.uniform(0.1, 0.4, 3000)])
    c = CerebroTasas(20, 6, G, np.random.default_rng(0), ocultas=(8, 8), semilla=3, periodo_critico=0,
                     compuerta="siempre")
    s = Sorpresa(4)
    x = np.zeros(20)
    x[0] = 1.0
    c.percibir(x, None)
    n = 0
    for e in err:
        c.pred = np.array([1.0 - e, e / 3, e / 3, e / 3])
        antes = c.aprendiendo
        c.resultado(0, True, 1.0)
        t = s.paso(float(e))
        assert t == ((not antes) and c.aprendiendo)
        assert c.aprendiendo == s.aprendiendo and abs(c.error - s.error) < 1e-12
        n += t
    assert n >= 1
    o = np.array([[0.2, 0.9, 0.1, 0.0]], np.float32)
    assert error_de_anticipacion(o, [1])[0] == pytest.approx(1 - 0.95 / 1.4)


def _datos_bajo_rango(n, d=30, r=3, seed=0):
    rng = np.random.default_rng(seed)
    A = np.linalg.qr(rng.standard_normal((d, r)))[0]          # base del subespacio
    Z = rng.standard_normal((n, r)) * np.array([3.0, 2.0, 1.0])[:r]
    return (Z @ A.T + 0.01 * rng.standard_normal((n, d))).astype(np.float32), A


def test_la_regla_hebbiana_generalizada_encuentra_el_subespacio_principal_y_la_captura_lo_protege():
    Xs, A = _datos_bajo_rango(20000)
    c = CircuitoLateral(30, 6, tau=0.95, rng=np.random.default_rng(1))
    for i in range(0, len(Xs), 16):
        Xb = Xs[i:i + 16]
        c.observar(Xb, Xb, None)
    H3 = c.H[:3].astype(np.float64)
    Q = np.linalg.qr(H3.T)[0]
    cos = np.linalg.svd(Q.T @ A, compute_uv=False)         # cosenos de los ángulos principales
    assert cos.min() > 0.99
    assert c.lam[0] > c.lam[1] > c.lam[2] > c.lam[3]       # ordenadas por varianza
    m = c.capturar()
    assert m == 3 and c.M.shape == (3, 30) and c.capturas == 1
    assert np.allclose(c.M @ c.M.T, np.eye(3), atol=1e-5)
    # la traza proyectada no tiene componente en lo consolidado: el cambio no altera la respuesta
    # de la capa a entradas viejas
    Xh, MX = c.proyectar(Xs[:50])
    D = np.random.default_rng(2).standard_normal((50, 4)).astype(np.float32)
    dW = D.T @ Xh
    viejas = (Xs[:5] @ c.M.T) @ c.M                       # entradas dentro del subespacio
    assert np.abs(dW @ viejas.T).max() < 1e-3 * np.abs(dW).max() * np.abs(viejas).max() * 30
    # con lo consolidado explicando más que tau, una captura nueva no agrega neuronas
    for i in range(0, 4000, 16):
        Xb = Xs[i:i + 16]
        Xh, MX = c.proyectar(Xb)
        c.observar(Xb, Xh, MX)
    assert c.capturar() == 0 and len(c.M) == 3


def test_la_captura_exige_error_inesperado_y_novedad():
    ph = ProyeccionHebbiana([5, 4, 3], [1, 2], tau=0.9, semilla=0)
    for _ in range(2000):                                  # novedad sin error inesperado: no captura
        assert not ph.paso(False, 0.1)
    assert not ph.paso(True, 0.1)                          # error inesperado sin novedad
    capt = [ph.paso(False, 0.9) for _ in range(200)]       # llega la novedad dentro de la ventana
    assert sum(capt) == 1
    for _ in range(3000):
        ph.paso(False, 0.9)
    assert not any(ph.paso(False, 2.0) for _ in range(200))    # nueva novedad sin error nuevo
    ph.paso(True, 2.0)
    for _ in range(1200):                                  # error inesperado sin novedad en 1 000
        ph.paso(False, 2.0)
    assert not any(ph.paso(False, 3.5) for _ in range(300))


def test_sin_captura_la_red_es_h3c():
    Xs, ys = _datos(n=60)
    a = X.RedTasas([20, 8, 6, 4], "h3c", 0.1, 3)
    m = X.RedTasas([20, 8, 6, 4], "h3c", 0.1, 3, hlop_tau=0.95)
    for i in range(0, 60, 5):
        a.train_batch(Xs[i:i + 5], ys[i:i + 5])
        m.train_batch(Xs[i:i + 5], ys[i:i + 5])
    assert m.ph.capturas == 0
    for l in (1, 2, 3):
        assert np.array_equal(a.W[l], m.W[l]) and np.array_equal(a.b[l], m.b[l])


def _flujo_con_cambio(n, cambio):
    X_, Y_ = B.flujo(0, n)
    X_ = np.array(X_, np.float64).copy()
    Y_ = np.array(Y_).copy()
    perm = np.random.default_rng(5).permutation(X_.shape[1])
    X_[cambio:] = X_[cambio:][:, perm]                    # cambian las entradas y las reglas
    Y_[cambio:] = (Y_[cambio:] + 1) % 4
    return X_, Y_


def test_banco_lote1_es_el_cerebro_con_proyeccion():
    n, cambio = 6000, 4000
    X_, Y_ = _flujo_con_cambio(n, cambio)
    c = CerebroTasas(17, 7, G, np.random.default_rng(1), eta=0.1, semilla=20_000, resolucion=0.0,
                     compuerta="siempre", periodo_critico=0, proyeccion=0.95)
    r = X.RedTasas([17, 32, 32, 4], "h3c", 0.1, 20_000, hlop_tau=0.95)
    for t in range(n):
        if t:
            c.resultado(int(Y_[t - 1]), True, 1.0)
            r.train_batch(np.clip(X_[t - 1], 0, 1).astype(np.float32)[None], np.array([int(Y_[t - 1])]))
        c.percibir(X_[t], None)
    assert c.ph.capturas >= 1 and c.ph.capturas == r.ph.capturas == c.cuenta["capturas"]
    for l in (1, 2, 3):
        assert np.allclose(c.red.W[l], r.W[l], atol=1e-4)
        assert c.ph.circ[l].M.shape == r.ph.circ[l].M.shape and len(c.ph.circ[l].M) > 0
    assert c.cuenta["spk_lateral"] > 0 and c.cuenta["syn_lateral"] > 0


def test_corrida_corta_de_h3c_hlop_registra_capturas_y_laterales(monkeypatch):
    rng = np.random.default_rng(0)
    ytr = np.repeat(np.arange(10), 60)
    Xtr = (rng.random((600, 784)) * 0.2).astype(np.float32)
    Xtr[np.arange(600), ytr * 70] = 1.0
    yte = np.repeat(np.arange(10), 10)
    Xte = (rng.random((100, 784)) * 0.2).astype(np.float32)
    Xte[np.arange(100), yte * 70] = 1.0
    spec = dict(X.BANCOS["smnist_mir"], por_tarea=50, ventana=10, ocultas=(16, 16))
    monkeypatch.setitem(X.BANCOS, "smnist_mir", spec)
    r = X.correr("smnist_mir", "h3c_hlop", {"eta": 0.3, "tau": 0.9}, 0, "med", datos=(Xtr, ytr, Xte, yte))
    assert len(r["capturas_acumuladas_por_tarea"]) == 5 and 0 <= r["A"] <= 1
    assert set(r["laterales"]) == {1, 2, 3} and r["laterales"][1]["entrada"] == 785
    assert r["spikes_laterales_por_muestra"] > 0


def test_grilla_y_criterios_de_la_segunda_prueba_son_los_preinscritos():
    crit = json.loads(X.CRITERIOS_E5B.read_text())
    assert crit["semillas_medicion"] == list(X.SEMILLAS_MEDICION)
    assert crit["semillas_piloto"] == list(X.SEMILLAS_PILOTO)
    hip1 = json.loads(X.HIPER.read_text())
    for banco, g in X.GRILLAS_E5B.items():
        assert crit["bancos"][banco]["grilla_tau"] == g["tau"]
        assert g["eta"] == hip1[banco]["h3c"]["hp"]["eta"]
    assert crit["calibracion"]["borde"] == X.BORDE_E5B
    assert set(crit["criterio_principal"]["bancos"]) == {"pmnist_agem", "pmnist_hlop"}
