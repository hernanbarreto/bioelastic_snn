"""Tests de la prueba formal de la velocidad propia por modo, local (README 6.14):
bioelastic/dendritas/modos.py, el cerebro (bioelastic/mundo/cerebro.py), los bancos externos
(experiments/exp_externo.py) y el mundo (experiments/exp_necesidad.py)."""
import json
import os
import pathlib
import re
import sys

import numpy as np
import pytest

from bioelastic.dendritas.modos import VelocidadPorModo
from bioelastic.mundo import Genoma
from bioelastic.mundo.cerebro import CerebroTasas

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "experiments"))
os.environ.setdefault("NECESIDAD", "3")
import exp_externo as XE  # noqa: E402
import exp_necesidad as X  # noqa: E402

CRIT = RAIZ / "results" / "mundo" / "criterios_necesidad_vm.json"
G = Genoma.defecto().valores()


def _vm(n=7, eps=0.3):
    vm = VelocidadPorModo([n - 1, 3], [1], eps, 0, dtype=np.float64)
    return vm, vm.circ[1]


def test_salidas_desinfladas_son_gram_schmidt_en_orden():
    vm, c = _vm()
    rng = np.random.default_rng(0)
    c.H = rng.standard_normal(c.H.shape)               # filas no ortogonales ni unitarias
    X_ = rng.standard_normal((5, c.n))
    U, Y = vm._salidas(1, X_)
    for b in range(5):
        r = X_[b].copy()
        for i in range(c.k):
            y = U[i] @ r
            assert abs(y - Y[b, i]) < 1e-9
            r = r - y * U[i]


def test_traza_frena_solo_los_modos_fuertes():
    vm, c = _vm(n=8)
    c.H = np.eye(c.n)[: c.k].copy()                      # base ortonormal: los primeros ejes
    x = np.arange(1.0, c.n + 1)[None]
    assert np.allclose(vm.traza(1, x), x)                 # sin estadística: la identidad
    m = 2.0
    vm.pot[1] = m * c.n
    vm.lam[1] = np.array([100 * m, m / 2][: c.k])        # un modo fuerte y uno débil
    g = vm.ganancias(1)
    assert g[0] == pytest.approx(1.3 * m / (100 * m + 0.3 * m)) and g[1] == 1.0
    U, Y = vm._salidas(1, x)
    xh = x - (Y * (1 - g)) @ U
    esperado = x.copy()
    esperado[0, 0] *= g[0]
    assert np.allclose(xh, esperado)
    assert np.linalg.norm(xh) <= np.linalg.norm(x)        # nunca amplifica con base ortonormal


def test_estadisticas_y_circuito_aprenden_el_modo_fuerte():
    rng = np.random.default_rng(1)
    vm = VelocidadPorModo([19, 3], [1], 0.3, 0, dtype=np.float64)
    c = vm.circ[1]
    d = rng.standard_normal(20)
    d /= np.linalg.norm(d)
    for _ in range(300):                                  # un modo dominante en la dirección d
        X_ = 5.0 * rng.standard_normal((10, 1)) * d + 0.3 * rng.standard_normal((10, 20))
        vm.traza(1, X_)
    U, _ = vm._salidas(1, d[None])
    assert abs(U[0] @ d) > 0.95
    g = vm.ganancias(1)
    assert g[0] < 0.1 and g[-1] > 0.5


def test_redtasas_h3c_lo_vm():
    red = XE.construir("h3c_lo_vm", [12, 6, 4], {"eta": 0.1, "eps": 0.3}, 0)
    assert red.regla_salida == "logodds" and red.vm is not None and red.ph is None
    rng = np.random.default_rng(0)
    W0 = [w.copy() for w in red.W[1:]]
    for _ in range(20):
        red.train_batch(rng.random((10, 12)).astype(np.float32), rng.integers(0, 4, 10))
    assert all(not np.allclose(a, b) for a, b in zip(W0, red.W[1:]))
    # la combinación con la proyección salió de esta prueba (enmienda 1) y es la séptima prueba de la
    # etapa 5 (criterios_etapa5_lo_hlopn.json): salida en log-odds y proyección, sin velocidad por modo
    otra = XE.construir("h3c_lo_hlopn", [12, 6, 4], {"eta": 0.1, "tau": 0.7}, 0)
    assert otra.regla_salida == "logodds" and otra.ph is not None and otra.vm is None


def test_regla_de_eleccion_de_la_tasa():
    filas = [{"eta": 0.01, "A": 0.80, "en_linea": 0.70}, {"eta": 0.03, "A": 0.79, "en_linea": 0.80},
             {"eta": 0.1, "A": 0.75, "en_linea": 0.90}]
    assert XE.elegir_vm(filas) == 0.03      # 0.1 está a más de 2 puntos del mejor A
    crit = json.loads(XE.CRITERIOS_VM.read_text())
    assert crit["calibracion"]["grillas"] == XE.GRILLAS_VM


def test_cerebro_con_velocidad_por_modo_cobra_el_circuito():
    c = CerebroTasas(20, 6, G, np.random.default_rng(0), ocultas=(8, 8), semilla=3, compuerta="siempre",
                     periodo_critico=0, modos=0.3)
    assert c.vm is not None and c.red.salida == "logodds"
    rng = np.random.default_rng(1)
    for t in range(200):
        if t:
            c.resultado(int(rng.integers(4)), True, 1.0)
        c.percibir(rng.random(20), None)
    assert c.cuenta["spk_lateral"] > 0 and c.cuenta["syn_lateral"] > 0
    with pytest.raises(ValueError):
        CerebroTasas(20, 6, G, np.random.default_rng(0), ocultas=(8, 8), semilla=3, modos=0.3, proyeccion=0.7)


def test_fabrica_y_semillas_de_w4():
    crit = json.loads(CRIT.read_text())
    d = dict(crit["diseno"], eta_modos=0.3)
    for cond, eta, vm in (("vm", 0.3, True), ("vm_0.03", 0.03, True), ("lo", 0.1, False)):
        c = X.fabrica(cond, 1970, d, 3)(20, 6, G, np.random.default_rng(0))
        assert c.red.eta == pytest.approx(eta) and c.red.salida == "logodds"
        assert (c.vm is not None) == vm and (c.vm is None or c.vm.eps == 0.3)
    s = crit["semillas_medicion"]
    assert s == list(range(1970, 2242))      # enmienda 1: 1698 a 1969 quedan para otra prueba
    usadas = set()
    for f in (RAIZ / "results" / "mundo").glob("*/*.json"):
        if f.parent.name == "necesidad_vm":
            continue
        m = re.search(r"_s(\d+)\.json$", f.name)
        if m:
            usadas.add(int(m.group(1)))
    assert not usadas & set(s)


def test_calibracion_generica_con_borde(monkeypatch):
    monkeypatch.setattr(X, "correr", lambda conds, semillas, prefijo=X.PREFIJO: None)
    monkeypatch.setattr(X, "_hecho", lambda nombre: {"pred_real_acierto": 0.9 - abs(float(nombre.split("_")[2]) - 0.01),
                                                     "vida": 1.0})
    r = X.calibrar_cond("vm", [0.03, 0.1, 0.3], semillas=(100,))
    assert r["elegido"] == 0.01 and r["probados"] == [0.003, 0.01, 0.03, 0.1, 0.3]
