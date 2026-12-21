"""Etapa 5, sexta prueba (cuarta en sus criterios): sueño con repaso generativo gobernado por la presión de sueño
(bioelastic/dendritas/repaso.py) en la red del banco (experiments/exp_externo.py)."""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from bioelastic.dendritas.repaso import Asamblea, Hipocampo, MemoriaEjemplos, PresionSueno, Sueno  # noqa: E402
import experiments.exp_externo as X  # noqa: E402


def _bajo_rango(n, d=40, r=3, seed=0, escala=(3.0, 2.0, 1.0)):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((d, r)))
    Z = rng.standard_normal((n, r)) * np.asarray(escala)
    return 0.5 + 0.05 * Z @ Q.T, Q, (0.05 * np.asarray(escala)) ** 2


def test_ccipca_encuentra_las_componentes_y_su_varianza():
    X_, Q, var = _bajo_rango(3000)
    a = Asamblea(0, 0, X_.shape[1], 3)
    for i in range(0, len(X_), 10):
        a.observar(X_[i:i + 10], n_max=10 ** 9, l=2.0)
    assert np.allclose(a.mu, X_.mean(0), atol=1e-3)
    nv = np.sqrt((a.V ** 2).sum(1))
    E = a.V / nv[:, None]
    # cada dirección aprendida está en el subespacio verdadero y en orden de varianza
    for i in range(3):
        assert np.linalg.norm(Q.T @ E[i]) > 0.97
        assert abs(nv[i] - var[i]) / var[i] < 0.25


def test_generar_reproduce_media_y_varianza_y_recorta():
    X_, Q, var = _bajo_rango(3000, seed=1)
    a = Asamblea(3, 0, X_.shape[1], 3)
    for i in range(0, len(X_), 10):
        a.observar(X_[i:i + 10], n_max=10 ** 9, l=2.0)
    G = a.generar(np.random.default_rng(0).standard_normal((4000, 3)))
    assert np.allclose(G.mean(0), X_.mean(0), atol=0.01)
    assert abs(np.var((G - G.mean(0)) @ Q[:, 0]) - var[0]) / var[0] < 0.2
    h = Hipocampo(X_.shape[1], 3, semilla=0, n_min=5)
    h.observar(np.full((10, X_.shape[1]), 0.99), np.zeros(10, int))
    Xg, yg = h.generar(50)
    assert Xg.min() >= 0.0 and Xg.max() <= 1.0 and set(yg) == {0}


def test_el_hipocampo_no_guarda_entradas():
    rng = np.random.default_rng(2)
    X_ = rng.random((200, 30))
    y = rng.integers(0, 3, 200)
    h = Hipocampo(30, 4, semilla=0, n_min=5)
    for i in range(0, 200, 10):
        h.observar(X_[i:i + 10], y[i:i + 10])
    guardado = np.concatenate([np.vstack([a.mu[None], a.V]) for a in h.asambleas])
    dist = ((guardado[:, None, :] - X_[None]) ** 2).sum(2)
    assert dist.min() > 1e-6
    assert h.floats() == len(h.asambleas) * (30 * 5 + 1)
    assert len(h.asambleas) == 3 and h.contextos_abiertos == 0


def test_el_contexto_se_abre_con_la_novedad_y_no_sin_ella():
    rng = np.random.default_rng(3)
    base = (rng.random((2, 50)) < 0.3).astype(float)
    ruido = lambda n: 0.1 * rng.standard_normal((n, 50))
    h = Hipocampo(50, 2, semilla=0)
    y = np.repeat([0, 1], 5)
    for _ in range(100):
        h.observar(base[y] + ruido(10), y)
    assert h.contextos_abiertos == 0 and len(h.asambleas) == 2
    perm = rng.permutation(50)
    for _ in range(100):
        h.observar((base[y] + ruido(10))[:, perm], y)
    assert h.contextos_abiertos == 1 and len(h.asambleas) == 4
    assert {a.contexto for a in h.asambleas} == {0, 1}


def test_presion_crece_con_el_error_y_se_disipa_con_el_repaso():
    p = PresionSueno(umbral=2.0, repasos_por_unidad=4.0)
    assert not p.vigilia([0.5, 0.5, 0.5])
    assert p.vigilia([0.6])
    assert p.dormir() == round(4.0 * 2.1)
    assert p.P == 0.0 and p.suenos == 1 and p.repasos == 8


def test_prioridad_por_debilidad():
    h = Hipocampo(20, 2, semilla=0, n_min=1)
    rng = np.random.default_rng(4)
    for c in range(2):
        h.observar(rng.random((30, 20)), np.full(30, c))
    h.asambleas[0].debil, h.asambleas[1].debil = 1.0, 0.0
    _, y = h.generar(2000)
    assert (y == 0).mean() > 0.9
    h.repaso_error(np.zeros(2000))
    assert h.asambleas[0].debil < 0.01


def test_sin_suenos_la_red_es_h3c_bit_a_bit():
    rng = np.random.default_rng(5)
    Xd = rng.random((200, 20)).astype(np.float32)
    y = rng.integers(0, 4, 200)
    a = X.RedTasas([20, 8, 6, 4], "h3c", 0.1, 3)
    b = X.RedTasas([20, 8, 6, 4], "h3c", 0.1, 3, sueno={"k": 2, "umbral": 1e12, "repasos_por_unidad": 4})
    for i in range(0, 200, 10):
        assert np.array_equal(a.train_batch(Xd[i:i + 10], y[i:i + 10]), b.train_batch(Xd[i:i + 10], y[i:i + 10]))
    for l in range(1, 4):
        assert np.array_equal(a.W[l], b.W[l]) and np.array_equal(a.b[l], b.b[l])
    assert b.sueno.presion.suenos == 0 and b.sueno.vigilia_muestras == 200


def test_el_sueno_repasa_y_no_toca_el_circuito_lateral():
    rng = np.random.default_rng(6)
    Xd = rng.random((300, 20)).astype(np.float32)
    y = rng.integers(0, 4, 300)
    r = X.RedTasas([20, 8, 6, 4], "h3c", 0.1, 3, hlop_tau=0.9,
                   sueno={"k": 2, "umbral": 5, "repasos_por_unidad": 4})
    for i in range(0, 300, 10):
        r.train_batch(Xd[i:i + 10], y[i:i + 10])
    muestras = {l: c.muestras for l, c in r.ph.circ.items()}
    W = [w.copy() for w in r.W[1:]]
    r.sueno.presion.P = 10.0
    r.dormir(10)
    assert {l: c.muestras for l, c in r.ph.circ.items()} == muestras
    assert any(not np.array_equal(w, v) for w, v in zip(W, r.W[1:]))
    s = r.sueno.resumen()
    assert s["suenos"] >= 1 and s["repasos"] > 0 and s["floats_memoria"] > 0


def test_memoria_de_ejemplos_es_un_reservorio_por_clase():
    m = MemoriaEjemplos(5, por_clase=3, semilla=0)
    Xd = np.arange(100, dtype=float).reshape(20, 5)
    m.observar(Xd, np.repeat([0, 1], 10))
    assert {c: len(L) for c, L in m.mem.items()} == {0: 3, 1: 3}
    Xg, yg = m.generar(40)
    for x, c in zip(Xg, yg):
        assert any(np.array_equal(x, Xd[j]) for j in range(10 * c, 10 * c + 10))
    assert m.floats() == 6 * 5


def test_corrida_corta_de_h3c_sueno_registra_suenos(monkeypatch):
    rng = np.random.default_rng(7)
    Xtr = rng.random((2000, 784)).astype(np.float32)
    ytr = rng.integers(0, 10, 2000)
    Xte = rng.random((300, 784)).astype(np.float32)
    yte = rng.integers(0, 10, 300)
    monkeypatch.setitem(X.BANCOS, "smnist_mir", dict(X.BANCOS["smnist_mir"], por_tarea=50, ocultas=(16, 16)))
    r = X.correr("smnist_mir", "h3c_sueno", {"eta": 0.1, "k": 2, "umbral": 10, "repasos_por_unidad": 4},
                 0, "med", datos=(Xtr, ytr, Xte, yte))
    s = r["sueno"]
    assert s["suenos"] > 0 and s["repasos"] > 0 and s["asambleas"] >= 10
    assert set(s) >= {"repasos_por_muestra", "contextos_abiertos", "floats_memoria"}
    r2 = X.correr("smnist_mir", "h3c_er", {"eta": 0.1, "umbral": 10, "repasos_por_unidad": 4, "por_clase": 5},
                  0, "med", datos=(Xtr, ytr, Xte, yte))
    assert r2["sueno"]["floats_memoria"] == 10 * 5 * 784


def test_criterios_de_la_cuarta_prueba_son_los_preinscritos():
    crit = json.loads((RAIZ / "results" / "externo" / "criterios_etapa5_sueno_1.json").read_text())
    assert crit["calibracion"]["grilla"] == X.GRILLA_SUENO
    assert tuple(crit["calibracion"]["semillas"]) == X.SEMILLAS_CAL_SUENO
    assert crit["semillas_medicion"] == list(X.SEMILLAS_MEDICION)
    assert crit["parametros_fijos"]["k"] == X.FIJOS_SUENO["k"]
    assert crit["parametros_fijos"]["prioridad"] is X.FIJOS_SUENO["prioridad"]
    h = Hipocampo(10, 1, 0)
    fij = crit["parametros_fijos"]
    assert (h.n_max, h.n_min, h.theta_ctx, h.l) == (fij["n_max"], fij["n_min"], fij["theta_ctx"], fij["l_ccipca"])
    assert crit["criterio_principal"]["banco"] == "smnist_mir"
    assert set(crit["control_de_dano"]["bancos"]) == {"pmnist_agem", "pmnist_hlop"}
    assert set(set(Sueno(10, 0).__dict__)) >= {"hip", "presion"}


def test_diagnostico_con_salida_en_logodds_usa_el_sueno_y_la_salida_del_default():
    r = X.construir("h3c_lo_sueno", [20, 8, 6, 4], {"eta": 0.1, "k": 2, "umbral": 5, "repasos_por_unidad": 4}, 3)
    assert r.regla_salida == "logodds" and r.sueno is not None
    s = X.construir("h3c_sueno", [20, 8, 6, 4], {"eta": 0.1, "k": 2, "umbral": 5, "repasos_por_unidad": 4}, 3)
    assert s.regla_salida == "h3c"


def test_criterios_del_sueno_con_logodds_son_los_preinscritos():
    crit = json.loads((RAIZ / "results" / "externo" / "criterios_etapa5_sueno_2.json").read_text())
    assert crit["semillas"]["smnist_mir"] == [10, 29]
    assert crit["semillas"]["pmnist_agem"] == [0, 9] and crit["semillas"]["pmnist_hlop"] == [0, 9]
    assert crit["criterio_principal"]["banco"] == "smnist_mir"
    assert crit["no_inferioridad"]["margen_puntos"] == 2
    # la única diferencia con el sueño de la sexta prueba es la regla de la salida
    for banco in ("smnist_mir", "pmnist_agem", "pmnist_hlop"):
        assert X.hp_medicion_sueno(banco, "h3c_lo_sueno") == X.hp_medicion_sueno(banco, "h3c_sueno")
