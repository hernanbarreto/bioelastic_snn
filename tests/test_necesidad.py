"""Tests del cerebro de dos compartimentos que anticipa con compuerta de necesidad
(bioelastic/mundo/cerebro.py) y del experimento de la etapa 7 (experiments/exp_necesidad.py)."""
import builtins
import os
import pathlib
import socket
import subprocess
import sys
import time

import numpy as np
import pytest

from bioelastic.mundo import Agente, Genoma, Mundo, config
from bioelastic.mundo.agente import indices_sentidos, n_entrada
from bioelastic.mundo.cerebro import MODOS, CerebroDendritico, CerebroTasas, params_cerebro

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "experiments"))
os.environ.setdefault("NECESIDAD", "2")
import exp_necesidad as X  # noqa: E402

G = Genoma.defecto().valores()


def _cerebro(modo, **kw):
    return CerebroDendritico(20, 6, G, np.random.default_rng(0), modo=modo, ocultas=(8, 8), por_clase=2,
                             params=params_cerebro(T=10), semilla=3, **kw)


def _x(k):
    x = np.zeros(20)
    x[k % 4] = 1.0
    x[4 + (k + 1) % 4] = 1.0
    x[19] = 1.0
    return x


def _pesos(c):
    return [w.copy() for w in c.net.W[1:]]


def _igual(a, b):
    return all(np.array_equal(x, y) for x, y in zip(a, b))


def test_modos_y_validacion():
    assert set(MODOS) == {"necesidad", "siempre", "azar", "congelado", "reservorio"}
    with pytest.raises(ValueError):
        _cerebro("otro")


def test_interfaz_y_gasto_contado():
    c = _cerebro("siempre")
    c.resultado(0, False, 1.0)
    V = c.percibir(_x(0), None)
    assert np.isfinite(V)
    assert c.prediccion().shape == (4,) and abs(c.prediccion().sum() - 1) < 1e-9
    a = c.actuar(np.zeros(6), 1.0)
    assert 0 <= a < 6
    c.aprender(0.5, 1.0)
    spk, syn = c.actividad()
    assert spk == c.cuenta["spk_percibir"] and syn >= 0


def test_sin_necesidad_no_hay_presentacion_ni_cambio():
    """N = 0: la presentación de aprender no corre (no cuesta spikes) y W no cambia."""
    c = _cerebro("necesidad")
    c.percibir(_x(0), None)
    w0 = _pesos(c)
    for k in range(30):
        c.resultado(k % 4, True, 0.0)
        c.percibir(_x(k), None)
    assert _igual(w0, _pesos(c))
    assert c.cuenta["eventos"] == 0 and c.cuenta["spk_aprender"] == 0 and c.cuenta["syn_red"] == 0


def test_con_necesidad_aprende_y_cobra():
    c = _cerebro("necesidad")
    c.percibir(_x(0), None)
    w0 = _pesos(c)
    for k in range(20):
        c.resultado(k % 4, True, 1.0)
        c.percibir(_x(k), None)
    assert not _igual(w0, _pesos(c))
    assert c.cuenta["eventos"] == 20 and c.cuenta["spk_aprender"] > 0 and c.cuenta["syn_red"] > 0


def test_la_probabilidad_del_evento_sigue_a_la_necesidad():
    c = _cerebro("necesidad")
    c.percibir(_x(0), None)
    for k in range(400):
        c.resultado(k % 4, True, 0.25)
        c.percibir(_x(k), None)
    assert 0.17 < c.cuenta["eventos"] / c.cuenta["validos"] < 0.33


def test_sin_objetivo_no_aprende():
    """Si la fuente cambió (valido False) no hay qué comparar: no aprende aunque haya necesidad."""
    c = _cerebro("siempre")
    c.percibir(_x(0), None)
    w0 = _pesos(c)
    c.resultado(1, False, 1.0)
    assert _igual(w0, _pesos(c)) and c.cuenta["eventos"] == 0


def test_azar_con_probabilidad_fija_ignora_la_necesidad():
    c = _cerebro("azar", p_azar=0.0)
    c.percibir(_x(0), None)
    w0 = _pesos(c)
    for k in range(20):
        c.resultado(k % 4, True, 1.0)
        c.percibir(_x(k), None)
    assert _igual(w0, _pesos(c))
    c = _cerebro("azar", p_azar=1.0)
    c.percibir(_x(0), None)
    c.resultado(1, True, 0.0)
    assert c.cuenta["eventos"] == 1


def test_congelado_no_cambia_nada():
    c = _cerebro("congelado")
    c.percibir(_x(0), None)
    w0 = _pesos(c)
    for k in range(20):
        c.resultado(k % 4, True, 1.0)
        c.percibir(_x(k), None)
        c.actuar(np.zeros(6), 1.0)
        c.aprender(1.0, 1.0)
    assert _igual(w0, _pesos(c))
    assert not c.W_a.w.any() and not c.w_c.w.any()
    assert c.cuenta["syn_red"] == 0 and c.cuenta["syn_lectura"] == 0


def test_reservorio_solo_aprende_la_salida():
    c = _cerebro("reservorio")
    c.percibir(_x(0), None)
    w0 = _pesos(c)
    for k in range(20):
        c.resultado(k % 4, True, 1.0)
        c.percibir(_x(k), None)
    w1 = _pesos(c)
    assert _igual(w0[:-1], w1[:-1])
    assert not np.array_equal(w0[-1], w1[-1])


def test_cambio_menor_que_la_resolucion_no_ocurre():
    c = _cerebro("siempre", resolucion=1.0)
    c.percibir(_x(0), None)
    w0 = _pesos(c)
    c.resultado(2, True, 1.0)
    assert _igual(w0, _pesos(c)) and c.cuenta["syn_red"] == 0


def test_aprende_una_secuencia_simple():
    """Un ciclo de período 2 (3 -> 2 -> 3): el cerebro que aprende siempre lo anticipa (lento: unas
    2000 presentaciones, ver README 6.4)."""
    c = CerebroDendritico(20, 6, G, np.random.default_rng(0), modo="siempre", ocultas=(16, 16),
                          params=params_cerebro(T=20), semilla=1)
    ac = []
    s = [3, 2]
    for t in range(2400):
        cur, prev = s[t % 2], s[(t + 1) % 2]
        x = np.zeros(20)
        x[0] = 1
        x[3 + cur] = 1
        x[7 + prev] = 1
        x[19] = 1
        if t:
            c.resultado(cur, True, 1.0)
        c.percibir(x, None)
        ac.append(int(np.argmax(c.prediccion()) == prev))
    assert np.mean(ac[-300:]) > 0.8 and np.mean(ac[-300:]) > np.mean(ac[:300]) + 0.2


def test_indices_sentidos_apuntan_a_la_corriente_sensorial():
    K = 3
    ag = Agente(semilla=0, K=K)
    m = Mundo(config(fuentes=("real", "real", "ruido"), firmas=(0, 3, -1)), semilla=0)
    i = m.agregar_agente(ag)
    m.paso()
    o = m.observar(i)
    idx = indices_sentidos(K)
    assert len(idx) == K + 14 and idx.max() < n_entrada(K)
    x = ag._entrada(o, ag.s, int(np.argmax(o.fuente)), np.zeros(4))
    np.testing.assert_array_equal(x[idx], np.concatenate([o.fuente, o.simbolo, o.previo, o.recuerdo,
                                                         o.contexto]))


def _agente_cerebro(modo="necesidad", K=3, semilla=0):
    fab = lambda n_in, n_acc, g, rng: CerebroDendritico(n_in, n_acc, g, rng, modo=modo, ocultas=(8, 8),
                                                        por_clase=2, params=params_cerebro(T=10), semilla=semilla,
                                                        sentidos=indices_sentidos(K))
    return Agente(semilla=semilla, K=K, aprendiz=fab)


def test_agente_con_cerebro_que_predice_no_usa_la_tabla():
    K = 3
    m = Mundo(config(fuentes=("real", "real", "ruido"), firmas=(0, 3, -1), capacidad=0), semilla=1)
    ag = _agente_cerebro("siempre", K)
    i = m.agregar_agente(ag)
    assert ag.predice
    T0 = ag.curio.T.copy()
    for _ in range(200):
        if i not in m.agentes:
            break
        m.paso()
    np.testing.assert_array_equal(ag.curio.T, T0)
    assert ag._pred is ag.red.prediccion()
    assert ag.red.cuenta["eventos"] > 0
    assert abs(m.balance()) < 1e-9


def test_agente_por_defecto_sigue_con_la_tabla():
    m = Mundo(config(), semilla=0)
    ag = Agente(semilla=0)
    m.agregar_agente(ag)
    for _ in range(50):
        m.paso()
    assert not ag.predice and ag.curio.actualizaciones > 0


def test_cerebro_sin_canales_externos_en_ejecucion(monkeypatch):
    m = Mundo(config(fuentes=("real", "real", "ruido"), firmas=(0, 3, -1), capacidad=0), semilla=2)
    m.agregar_agente(_agente_cerebro("siempre"))

    def boom(*a, **k):
        raise AssertionError("canal externo")
    for mod, nombre in [(builtins, "open"), (builtins, "print"), (socket, "socket"), (time, "time"),
                        (time, "perf_counter"), (time, "monotonic"), (os, "urandom"), (os, "getpid"),
                        (os, "system"), (subprocess, "Popen")]:
        monkeypatch.setattr(mod, nombre, boom)
    for _ in range(100):
        m.paso()


# ---------------------------------------------------------------- experimento
def test_vida_corta_y_crianza(tmp_path):
    d = {**X.DISENO, "horizonte": 300, "crianza": {"pasos": 300, "E_cria": 0.9, "racion_max": 0.01},
         "p_azar": 0.2}
    for cond in ("a", "c", "e", "f"):
        r = X.vida(cond, 100, d)
        assert r["vida"] == 300 and not r["murio"]
        assert r["racion"] > 0 and r["energia_total"] > 0
        assert r["energia_aprender_por_paso"] >= 0
    assert X.vida("c", 100, d)["energia_aprender"] == 0


def test_regla_simetrica():
    A = [{"vida": 10 + k, "murio": True} for k in range(10)]
    B = [{"vida": 5 + k, "murio": True} for k in range(10)]
    c = X.comparar(A, B)
    assert c["media"] == 5 and c["ic95"][0] == 5 and X.gana(c) and X.no_peor(c)
    c = X.comparar(B, A)
    assert not X.gana(c) and not X.no_peor(c)
    S = [{"vida": 30, "murio": False} for _ in range(10)]
    M = [{"vida": 30 - k % 2, "murio": bool(k % 2)} for k in range(10)]
    c = X.comparar(M, S)
    assert c["mcnemar_b_sobrevive_a_no"] == 5 and c["p_b_mejor"] < 0.05 and not X.no_peor(c)


# ---------------------------------------------------------------- necesidad 2: mundo de orden 2
def test_tabla_de_un_simbolo_ignora_el_anterior():
    c = X.CuriosidadUnSimbolo(G, 3)
    c.paso(0, 1, 2)
    c.paso(0, 2, 3)
    np.testing.assert_array_equal(c.prediccion(0, 0, 2), c.prediccion(0, 3, 2))


def test_potencia_de_necesidad_2():
    p = X.potencia(n_max=40)
    assert p["a-d"]["n_minimo_t_no_central"] == 33


# ---------------------------------------------------------------- cerebro en tasas (H3c)
def _tasas(modo, **kw):
    return CerebroTasas(20, 6, G, np.random.default_rng(0), modo=modo, ocultas=(8, 8), semilla=3, **kw)


def _pesos_t(c):
    return [w.copy() for w in c.red.W[1:]]


def test_tasas_compuerta_y_modos():
    c = _tasas("necesidad")
    c.percibir(_x(0), None)
    w0 = _pesos_t(c)
    for k in range(20):
        c.resultado(k % 4, True, 0.0)
        c.percibir(_x(k), None)
    assert all(np.array_equal(a, b) for a, b in zip(w0, _pesos_t(c))) and c.cuenta["eventos"] == 0
    for k in range(20):
        c.resultado(k % 4, True, 1.0)
        c.percibir(_x(k), None)
    assert not all(np.array_equal(a, b) for a, b in zip(w0, _pesos_t(c))) and c.cuenta["eventos"] == 20
    r = _tasas("reservorio")
    r.percibir(_x(0), None)
    w0 = _pesos_t(r)
    for k in range(10):
        r.resultado(k % 4, True, 1.0)
        r.percibir(_x(k), None)
    w1 = _pesos_t(r)
    assert all(np.array_equal(a, b) for a, b in zip(w0[:-1], w1[:-1])) and not np.array_equal(w0[-1], w1[-1])
    z = _tasas("congelado")
    z.percibir(_x(0), None)
    w0 = _pesos_t(z)
    z.resultado(1, True, 1.0)
    assert all(np.array_equal(a, b) for a, b in zip(w0, _pesos_t(z))) and z.cuenta["spk_aprender"] == 0


def test_tasas_cobra_los_spikes_esperados():
    c = _tasas("siempre")
    c.percibir(_x(1), None)
    e = c.red.forward(c._x_prev)
    esperado = round(10 * (1 + 3 * 0.5) * float(sum(x.sum() for x in e[1:])))
    assert c.actividad()[0] == esperado and c.k_spk == 25.0


def test_tasas_igual_al_banco_de_conjunciones():
    """Con resolución 0 y aprendiendo siempre, el cerebro en tasas reproduce la variante H3c del
    banco (exp_conjunciones.RateSym, sym) y su conteo de spikes esperados."""
    import exp_conjunciones as B
    X, Y = B.flujo(0, 2400)
    c = CerebroTasas(17, 7, G, np.random.default_rng(1), modo="siempre", eta=0.1, semilla=20_000, resolucion=0.0)
    ok = []
    for t in range(2400):
        if t:
            c.resultado(int(Y[t - 1]), True, 1.0)
        c.percibir(X[t], None)
        ok.append(int(np.argmax(c.pred) == Y[t]))
    r = B.correr("sym", 0, 0.1, n=2400)
    assert round(float(np.mean(ok)), 4) == r["ventanas"][0]
    assert abs(c.cuenta["spk_percibir"] / 2400 - r["spikes_por_inferencia"]) < 1.0
