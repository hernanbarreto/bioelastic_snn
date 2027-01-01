"""Consolidación en la sinapsis (candidata, línea de energía): bioelastic/dendritas/consolidacion.py y
CerebroTasas(consolidacion=...)."""
import copy

import numpy as np
import pytest
from bases import SIN_RAMAS
from scipy.linalg import solve_continuous_lyapunov

from bioelastic.dendritas.consolidacion import Cadena
from bioelastic.mundo import Genoma
from bioelastic.mundo.cerebro import CerebroTasas
from bioelastic.mundo.pong import VERSIONES, AgentePong, ConfigPong, jugar

G = Genoma.defecto().valores()


def _adulta(**kw):
    """Cadena con todos los flujos habilitados."""
    w = np.zeros(3)
    c = Cadena(w, **kw)
    c.t = int(c.habilita.max(initial=0)) // c.cada * c.cada + c.cada
    return w, c


def test_un_cambio_aislado_decae_a_la_fraccion_y_se_conserva_la_suma():
    w, c = _adulta(variables=2, tau=100.0, cada=4)
    w[:] = [1.0, -2.0, 0.0]
    w0 = w.copy()
    for _ in range(4000):
        c.paso(w)
    assert np.allclose(w, w0 / 3, atol=1e-3)
    assert np.allclose(w + 2 * c.u[0], w0, atol=1e-3)


def test_lo_consistente_queda_y_el_ruido_se_atenua():
    """Con un tirón constante hacia un objetivo, la cadena llega; con el mismo ruido por paso, oscila menos."""
    rng = np.random.default_rng(0)
    w, c = _adulta(variables=2, tau=200.0, cada=4)
    s = np.zeros(3)
    X, S = [], []
    for t in range(40_000):
        r = 0.05 * rng.standard_normal(3)
        w += 0.002 * (1.0 - w) + r * 0.2
        s += 0.002 * (1.0 - s) + r * 0.2
        c.paso(w)
        if t > 10_000:
            X.append(w.copy())
            S.append(s.copy())
    assert np.allclose(np.mean(X), 1.0, atol=0.1)
    # desvío relativo que predice la ecuación de Lyapunov del sistema lineal de dos variables
    g = 1 / 200
    V = solve_continuous_lyapunov(np.array([[-(0.002 + g), g], [g / 2, -g / 2]]), -np.diag([1.0, 0.0]))
    teorico = np.sqrt(V[0, 0] * 2 * 0.002)
    assert teorico < 0.75
    assert np.std(X) == pytest.approx(teorico * np.std(S), rel=0.15)


def test_al_nacer_la_lenta_no_frena():
    w = np.zeros(2)
    c = Cadena(w, variables=2, tau=1000.0, cada=10)
    for _ in range(1000):
        w += 0.01
        c.paso(w)
    assert np.allclose(w, 10.0) and (c.u[0] > 1.0).all()


def test_cobra_cada_variable_que_cambia_y_valida_los_argumentos():
    w, c = _adulta(variables=3, tau=100.0, cada=4)
    w[0] = 1.0
    assert sum(c.paso(w) for _ in range(4)) == 2          # la rápida y su vecina
    with pytest.raises(ValueError):
        Cadena(w, variables=2, tau=30.0, cada=32)
    with pytest.raises(ValueError):
        CerebroTasas(6, 3, G, np.random.default_rng(0), consolidacion={"donde": "nada"})


def test_una_variable_es_la_red_sin_ella():
    """Sin ramas: la consolidación no se combina con ellas."""
    cfg = ConfigPong()
    VERSIONES["_co0"] = SIN_RAMAS
    VERSIONES["_co1"] = {"consolidacion": {"variables": 1}}
    try:
        a, b = AgentePong(cfg, 3, "_co0"), AgentePong(cfg, 3, "_co1")
        ra, rb = jugar(a, cfg, 3, 1500), jugar(b, cfg, 3, 1500)
        assert ra["eventos"] == rb["eventos"] and ra["E_final"] == rb["E_final"]
        assert np.array_equal(a.red.W_a.w, b.red.W_a.w)
    finally:
        del VERSIONES["_co0"], VERSIONES["_co1"]


@pytest.mark.parametrize("donde,n", [("accion", 2), ("toda", 8)])
def test_en_el_cerebro_cambia_los_pesos_y_se_cobra(donde, n):
    cfg = ConfigPong()
    VERSIONES["_co"] = {"consolidacion": {"variables": 2, "tau": 100.0, "donde": donde}}
    try:
        a = AgentePong(cfg, 3, "_co")
        assert len(a.red.cadenas) == n
        jugar(a, cfg, 3, 1500)
        assert a.red.cuenta["syn_consolidar"] > 0
        for w, c in a.red.cadenas:
            assert np.isfinite(w).all() and not np.array_equal(w, c.u[0])
        b = copy.deepcopy(a)                              # la copia conserva el vínculo cadena-peso
        assert b.red.cadenas[0][0] is b.red.W_a.w
        if donde == "toda":
            assert b.red.cadenas[2][0] is b.red.red.W[1]
    finally:
        del VERSIONES["_co"]


def test_en_los_bancos_y_por_lotes():
    import pathlib
    import sys
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
    import exp_externo as XE
    rng = np.random.default_rng(0)
    X, y = rng.random((400, 12)).astype(np.float32), rng.integers(0, 4, 400)
    hp = {"eta": 0.1, "eps": 0.3}
    redes = [XE.construir("h3c_lo_vm", [12, 8, 4], hp, 0),
             XE.construir("h3c_lo_vm_co", [12, 8, 4], {**hp, "variables": 1, "tau": 100.0}, 0),
             XE.construir("h3c_lo_vm_co", [12, 8, 4], {**hp, "variables": 2, "tau": 100.0}, 0)]
    for i in range(0, 400, 10):
        for r in redes:
            r.train_batch(X[i:i + 10], y[i:i + 10])
    assert np.array_equal(redes[0].W[1], redes[1].W[1])
    assert not np.array_equal(redes[0].W[1], redes[2].W[1]) and np.isfinite(redes[2].W[1]).all()
    # el tiempo se cuenta en muestras: un lote de 8 y ocho pasos de a uno llegan a lo mismo
    a, b = np.ones(2), np.ones(2)
    ca, cb = (Cadena(np.zeros(2), variables=2, tau=100.0, cada=8) for _ in range(2))
    for _ in range(8):
        ca.paso(a)
    cb.paso(b, 8)
    assert np.array_equal(a, b) and np.array_equal(ca.u[0], cb.u[0]) and ca.t == cb.t
