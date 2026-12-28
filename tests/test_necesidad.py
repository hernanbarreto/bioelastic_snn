"""Tests del cerebro en tasas con compuertas de necesidad (bioelastic/mundo/cerebro.py) y del
experimento de la etapa 4 en el mundo (experiments/exp_necesidad.py)."""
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
from bioelastic.mundo.cerebro import COMPUERTAS, DEFECTO_040, PLASTICIDADES, CerebroTasas

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "experiments"))
os.environ.setdefault("NECESIDAD", "3")
import exp_conjunciones as B  # noqa: E402
import exp_necesidad as X  # noqa: E402

G = Genoma.defecto().valores()


def _c(compuerta="siempre", plasticidad="completa", **kw):
    """Las pruebas de cada compuerta: sin período crítico y sin la suficiencia, que también la cierra."""
    kw = {**DEFECTO_040, "periodo_critico": 0, **kw}
    return CerebroTasas(20, 6, G, np.random.default_rng(0), plasticidad=plasticidad, compuerta=compuerta,
                        ocultas=(8, 8), semilla=3, **kw)


def _x(k):
    x = np.zeros(20)
    x[k % 4] = 1.0
    x[4 + (k + 1) % 4] = 1.0
    x[19] = 1.0
    return x


def _pesos(c):
    return [w.copy() for w in c.red.W[1:]]


def _igual(a, b):
    return all(np.array_equal(x, y) for x, y in zip(a, b))


def _vivir(c, n, necesidad=1.0, E=None, valido=True):
    c.percibir(_x(0), None)
    for k in range(n):
        c.resultado(k % 4, valido, necesidad, E if E is None or np.isscalar(E) else E[k])
        c.percibir(_x(k), None)


def test_validacion():
    assert set(PLASTICIDADES) == {"completa", "reservorio", "congelada"}
    assert set(COMPUERTAS) == {"siempre", "deficit", "azar", "alostatica", "alostatica_sorpresa",
                               "alostatica_informacion"}
    with pytest.raises(ValueError):
        _c(compuerta="otra")
    with pytest.raises(ValueError):
        _c(plasticidad="otra")


def test_compuerta_de_informacion_con_histeresis():
    """g3: nace en «aprender» (N = 1 aunque no haya hambre); pasa a «consolidado» con el error bajo y
    estable (N = max(alostática, kappa err)); vuelve a «aprender» ante un error inesperado."""
    c = _c("alostatica_informacion", theta=0.6, delta=0.05, kappa=0.5)
    E_eq = G.E_eq
    assert c.aprendiendo and c.probabilidad_evento(0.0, E_eq) == 1.0
    c.percibir(_x(0), None)
    # error bajo y estable: la predicción acierta con p alta
    c.pred = np.array([0.97, 0.01, 0.01, 0.01])
    for _ in range(3000):
        c.resultado(0, True, 0.0, E_eq)
        c.pred = np.array([0.97, 0.01, 0.01, 0.01])
    assert not c.aprendiendo and c.error < 0.1
    p = c.probabilidad_evento(0.0, E_eq)
    assert abs(p - 0.5 * c.error) < 1e-12 and p < 0.1
    assert c.probabilidad_evento(0.0, 0.0) == 1.0           # el hambre sigue mandando
    # cambio de reglas: el símbolo que llega deja de ser el predicho
    n = 0
    while not c.aprendiendo and n < 200:
        c.resultado(1, True, 0.0, E_eq)
        c.pred = np.array([0.97, 0.01, 0.01, 0.01])
        n += 1
    assert c.aprendiendo and n < 50 and c.error - c.error_lento > c.delta
    assert c.cuenta["modo_aprender"] > 0


def test_interfaz_y_gasto():
    c = _c()
    c.resultado(0, False, 1.0)
    assert np.isfinite(c.percibir(_x(0), None))
    assert abs(c.prediccion().sum() - 1) < 1e-9
    assert 0 <= c.actuar(np.zeros(6), 1.0) < 6
    c.aprender(0.5, 1.0)
    spk, syn = c.actividad()
    assert spk == c.cuenta["spk_percibir"] and syn >= 0


def test_deficit_sin_necesidad_no_aprende_y_con_necesidad_si():
    c = _c("deficit")
    w0 = _pesos(c)
    _vivir(c, 20, necesidad=0.0)
    assert _igual(w0, _pesos(c)) and c.cuenta["eventos"] == 0 and c.cuenta["spk_aprender"] == 0
    _vivir(c, 20, necesidad=1.0)
    assert not _igual(w0, _pesos(c)) and c.cuenta["eventos"] == 20


def test_la_probabilidad_sigue_a_la_necesidad():
    c = _c("deficit")
    _vivir(c, 400, necesidad=0.25)
    assert 0.17 < c.cuenta["eventos"] / c.cuenta["validos"] < 0.33


def test_siempre_azar_y_sin_objetivo():
    c = _c("siempre")
    _vivir(c, 10, necesidad=0.0)
    assert c.cuenta["eventos"] == 10
    z = _c("azar", p_azar=0.0)
    _vivir(z, 10, necesidad=1.0)
    assert z.cuenta["eventos"] == 0
    v = _c("siempre")
    w0 = _pesos(v)
    _vivir(v, 10, valido=False)
    assert _igual(w0, _pesos(v)) and v.cuenta["eventos"] == 0


def test_congelada_y_reservorio():
    z = _c(plasticidad="congelada")
    w0 = _pesos(z)
    for k in range(10):
        z.resultado(k % 4, True, 1.0)
        z.percibir(_x(k), None)
        z.actuar(np.zeros(6), 1.0)
        z.aprender(1.0, 1.0)
    assert _igual(w0, _pesos(z)) and not z.W_a.w.any() and z.cuenta["syn_lectura"] == 0
    r = _c(plasticidad="reservorio")
    w0 = _pesos(r)
    _vivir(r, 10)
    w1 = _pesos(r)
    assert _igual(w0[:-1], w1[:-1]) and not np.array_equal(w0[-1], w1[-1])


def test_resolucion():
    c = _c(resolucion=10.0)
    w0 = _pesos(c)
    _vivir(c, 3)
    assert _igual(w0, _pesos(c)) and c.cuenta["syn_red"] == 0


def test_spikes_esperados():
    c = _c()
    c.percibir(_x(1), None)
    e = c.red.forward(c._x_prev)
    assert c.k_spk == 25.0
    assert c.actividad()[0] == round(25.0 * float(sum(x.sum() for x in e[1:])))


def test_compuerta_alostatica_se_adelanta_al_deficit():
    """Con energía sobre el equilibrio (sin hambre presente) pero bajando, la alostática abre y la
    del déficit no; con energía constante, no abre."""
    E_eq = G.E_eq
    E = [E_eq + 0.1 - 0.001 * k for k in range(300)]
    a = _c("alostatica", tau=300.0)
    d = _c("deficit")
    _vivir(a, 300, necesidad=0.0, E=E)
    _vivir(d, 300, necesidad=0.0, E=E)
    assert a.balance < 0 and a.cuenta["eventos"] > 0 and d.cuenta["eventos"] == 0
    quieto = _c("alostatica", tau=300.0)
    _vivir(quieto, 100, necesidad=0.0, E=E_eq + 0.1)
    assert quieto.cuenta["eventos"] == 0


def test_compuerta_sorpresa_suma_la_necesidad_de_informacion():
    c = _c("alostatica_sorpresa", kappa=0.5)
    c.error = 0.6
    assert abs(c.probabilidad_evento(0.0, G.E_eq + 0.1) - 0.3) < 1e-12
    c.error = 0.0
    assert c.probabilidad_evento(0.0, G.E_eq + 0.1) == 0.0
    s = _c("alostatica_sorpresa", kappa=1.0)
    _vivir(s, 50, necesidad=0.0, E=G.E_eq + 0.1)
    assert s.cuenta["eventos"] > 0 and 0.0 <= s.error <= 1.0


def test_igual_al_banco_de_conjunciones():
    """Con resolución 0 y aprendiendo siempre, reproduce la variante H3c del banco y su conteo."""
    X_, Y_ = B.flujo(0, 2400)
    c = CerebroTasas(17, 7, G, np.random.default_rng(1), eta=0.1, semilla=20_000, resolucion=0.0,
                     compuerta="siempre", salida="h3c", modos=0.0, retro=None)
    ok = []
    for t in range(2400):
        if t:
            c.resultado(int(Y_[t - 1]), True, 1.0)
        c.percibir(X_[t], None)
        ok.append(int(np.argmax(c.pred) == Y_[t]))
    r = B.correr("sym", 0, 0.1, n=2400)
    assert round(float(np.mean(ok)), 4) == r["ventanas"][0]
    assert abs(c.cuenta["spk_percibir"] / 2400 - r["spikes_por_inferencia"]) < 1.0


def test_indices_sentidos():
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


def test_cerebro_por_defecto_del_agente():
    """Necesidad 6: el cerebro en tasas con plasticidad completa, período crítico de 4 000 pasos y
    después la compuerta g3 es el del agente por defecto; el aprendiz mínimo queda con
    aprendiz="minimo" para reproducir las fases 1 a 4; el precio por spike del mundo es el de la
    etapa 4."""
    from bioelastic.mundo.aprendiz import AprendizLIF
    ag = Agente(semilla=0, K=7)
    r = ag.red
    assert isinstance(r, CerebroTasas) and ag.predice
    assert (r.plasticidad, r.compuerta, r.periodo_critico) == ("completa", "alostatica_informacion", 4000)
    assert (r.theta, r.delta, r.tau, r.kappa, 1 / r.a_lento) == (0.7, 0.05, 1000.0, 0.5, 1000.0)
    np.testing.assert_array_equal(r.sentidos, indices_sentidos(7))
    assert Agente(semilla=0, congelado=True).red.plasticidad == "congelada"
    m = Agente(semilla=0, aprendiz="minimo")
    assert isinstance(m.red, AprendizLIF) and not m.predice
    assert config().por_spike == 1.0e-6
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
    import exp_mundo as M
    assert M.config().por_spike == 2.0e-5 and not M.Vida(0).ag.predice
    assert X.fabrica("e", 0, X.diseno(), 3) == "minimo"


def _agente(compuerta="siempre", K=3, semilla=0):
    fab = lambda n_in, n_acc, g, rng: CerebroTasas(n_in, n_acc, g, rng, compuerta=compuerta, ocultas=(8, 8),
                                                   periodo_critico=0,
                                                   semilla=semilla, sentidos=indices_sentidos(K))
    return Agente(semilla=semilla, K=K, aprendiz=fab)


def test_agente_con_cerebro_que_predice():
    m = Mundo(config(fuentes=("real", "real", "ruido"), firmas=(0, 3, -1), capacidad=0), semilla=1)
    ag = _agente("alostatica_sorpresa")
    i = m.agregar_agente(ag)
    T0 = ag.curio.T.copy()
    for _ in range(200):
        if i not in m.agentes:
            break
        m.paso()
    np.testing.assert_array_equal(ag.curio.T, T0)
    assert ag.predice and ag._pred is ag.red.prediccion() and ag.red._E_prev is not None
    assert abs(m.balance()) < 1e-9


def test_cerebro_sin_canales_externos(monkeypatch):
    m = Mundo(config(fuentes=("real", "real", "ruido"), firmas=(0, 3, -1), capacidad=0), semilla=2)
    m.agregar_agente(_agente())

    def boom(*a, **k):
        raise AssertionError("canal externo")
    for mod, nombre in [(builtins, "open"), (builtins, "print"), (socket, "socket"), (time, "time"),
                        (time, "perf_counter"), (time, "monotonic"), (os, "urandom"), (os, "getpid"),
                        (os, "system"), (subprocess, "Popen")]:
        monkeypatch.setattr(mod, nombre, boom)
    for _ in range(100):
        m.paso()


# ---------------------------------------------------------------- experimento
def test_vida_corta():
    d = {**X.diseno(), "horizonte": 300, "crianza": {"pasos": 300, "E_cria": 0.9, "racion_max": 0.01},
         "tau": 300.0, "kappa": 0.5}
    for cond in ("b", "c", "d", "g1", "g2", "e"):
        r = X.vida(cond, 100, d)
        assert r["vida"] == 300 and not r["murio"] and r["racion"] > 0
    assert X.vida("c", 100, d)["energia_aprender"] == 0


def test_tabla_de_un_simbolo_ignora_el_anterior():
    c = X.CuriosidadUnSimbolo(G, 3)
    c.paso(0, 1, 2)
    c.paso(0, 2, 3)
    np.testing.assert_array_equal(c.prediccion(0, 0, 2), c.prediccion(0, 3, 2))


def test_regla_simetrica():
    A = [{"vida": 10 + k, "murio": True} for k in range(10)]
    B_ = [{"vida": 5 + k, "murio": True} for k in range(10)]
    c = X.comparar(A, B_)
    assert c["media"] == 5 and X.gana(c) and X.no_peor(c)
    c = X.comparar(B_, A)
    assert not X.gana(c) and not X.no_peor(c)


# ---------------------------------------------------------------- necesidad 4: prueba de salida
def test_no_inferioridad_con_margen_y_factor():
    rng = np.random.default_rng(0)
    B_ = [{"vida": 10_000 + 1000 * k, "murio": True} for k in range(40)]
    A95 = [{"vida": 0.95 * r["vida"] + rng.normal(0, 50), "murio": True} for r in B_]
    A80 = [{"vida": 0.80 * r["vida"], "murio": True} for r in B_]
    assert X.no_inferior(X.comparar(A95, B_, factor=0.9))
    assert not X.no_inferior(X.comparar(A80, B_, factor=0.9))
    # el margen absoluto: una pérdida de 0.01 con poco ruido no es inferior con margen 0.03
    P = [{"vida": 1, "murio": True, "pred_real_acierto": 0.6 + 0.001 * k} for k in range(40)]
    Q = [{**p, "pred_real_acierto": p["pred_real_acierto"] - 0.01} for p in P]
    cq = X.comparar(Q, P, "pred_real_acierto")
    assert X.no_inferior(cq, 0.03) and not X.no_inferior(cq, 0.005) and not X.no_peor(cq)


def test_estabilidad_de_la_actividad():
    ok = {"serie_actividad": [[1000, 400.0, 0.0], [2000, 450.0, 0.05], [3000, 500.0, 0.2]]}
    e = X.estabilidad(ok)
    assert e["estable"] and abs(e["razon_max"] - 1.25) < 1e-9 and e["saturadas_ultima"] == 0.2
    torpor = {"serie_actividad": [[1000, 400.0, 0.0], [2000, 150.0, 0.0]]}
    assert not X.estabilidad(torpor)["actividad"]
    saturada = {"serie_actividad": [[1000, 400.0, 0.0], [2000, 420.0, 0.3]]}
    s = X.estabilidad(saturada)
    assert s["actividad"] and not s["saturacion"] and not s["estable"]
    assert X.estabilidad({"serie_actividad": []}) is None
    assert X.estabilidad({"serie_actividad": [[1000, 6.0, None]]})["estable"]     # aprendiz mínimo


def test_serie_de_actividad_y_reservorio_con_g2():
    d = {**X.diseno(), "horizonte": 2000, "crianza": {"pasos": 300, "E_cria": 0.9, "racion_max": 0.01}}
    assert X.CONDICIONES["d_g2"] == ("reservorio", "alostatica_sorpresa")
    for cond in ("g2", "d_g2", "e"):
        r = X.vida(cond, 100, d)
        w = r["serie_actividad"]
        assert [x[0] for x in w] == [1000, 2000] and all(x[1] > 0 for x in w)
        if cond == "e":
            assert all(x[2] is None for x in w)
        else:
            assert all(0.0 <= x[2] <= 1.0 for x in w)
    assert X.vida("d_g2", 100, d)["syn_red"] > 0


def test_potencia_de_necesidad_4():
    p = X.potencia_n4()
    assert p["n"] == 272 and p["pruebas"]["vida_g2_no_inferior_a_b"]["n"] == 272
    assert p["pruebas"]["vida_g2_no_inferior_a_b"]["potencia_con_n"] >= 0.8


# ---------------------------------------------------------------- necesidad 5: compuerta g3
def test_vida_con_g3_tercios_y_modo():
    d = {**X.diseno(), "horizonte": 1500, "crianza": {"pasos": 300, "E_cria": 0.9, "racion_max": 0.01},
         "theta": 0.6, "delta": 0.05}
    assert X.CONDICIONES["g3"] == ("completa", "alostatica_informacion")
    assert X.CONDICIONES["d_g3"] == ("reservorio", "alostatica_informacion")
    for cond in ("g3", "d_g3"):
        r = X.vida(cond, 100, d)
        t = r["pred_real_acierto_tercios"]
        assert len(t) == 3 and all(0.0 <= x <= 1.0 for x in t)
        assert 0.0 < r["modo_aprender_media"] <= 1.0 and r["compuerta_media"] >= r["modo_aprender_media"] - 1e-9
    assert X.vida("b", 100, d)["modo_aprender_media"] >= 0.0


# ---------------------------------------------------------------- necesidad 6: período crítico
def test_periodo_critico_abre_del_todo_y_despues_actua_la_compuerta():
    c = _c("alostatica_informacion", theta=0.6, delta=0.05, kappa=0.5, periodo_critico=30)
    c.aprendiendo = False
    c.error = 0.1
    E_eq = G.E_eq
    c.percibir(_x(0), None)
    for k in range(30):
        c.resultado(k % 4, True, 0.0, E_eq)
        c.aprendiendo, c.error = False, 0.1
        assert c.probabilidad_evento(0.0, E_eq) == 1.0
        c.percibir(_x(k), None)
    c.resultado(0, True, 0.0, E_eq)
    c.aprendiendo, c.error = False, 0.1
    assert abs(c.probabilidad_evento(0.0, E_eq) - 0.05) < 1e-12
    assert X.CONDICIONES["pc"] == ("completa", "alostatica_informacion", {"periodo_critico": "crianza"})
    f = X.fabrica("pc", 0, {**X.diseno(), "theta": 0.7}, 3)
    from bioelastic.mundo.agente import n_entrada as _n
    assert f(_n(3), 7, G, np.random.default_rng(0)).periodo_critico == X.diseno()["crianza"]["pasos"]


def test_reaprendizaje_y_mediana_km():
    # 300 aciertos, cambio en t 301, 200 errores, después aciertos otra vez
    serie = [(t, 1) for t in range(1, 301)] + [(t, 0) for t in range(301, 501)] + [(t, 1) for t in range(501, 1001)]
    r = X.reaprendizaje(serie, [300], 1000, ventana=100, fraccion=0.9)
    assert len(r) == 1 and r[0]["previo"] == 1.0 and r[0]["caida"] == 0.0
    # la media de 100 vuelve a 0.9 cuando hay 90 aciertos después de los 200 errores
    assert r[0]["predicciones"] == 290 and r[0]["pasos"] == 290
    assert X.reaprendizaje(serie, [50], 1000, ventana=100) == []          # sin 100 previas
    cens = X.reaprendizaje(serie, [300, 450], 1000, ventana=100, fraccion=0.9)
    assert cens[0]["pasos"] is None and cens[0]["hasta"] == 450
    assert X.mediana_km([10, 20, 30, 40], [True, True, True, True]) == 20.0
    assert X.mediana_km([10, 20, 30, 40], [True, False, False, False]) is None
    assert X.mediana_km([5, 10, 15], [False, True, True]) == 10.0          # S(10) = 1/2
