"""Regulación (README 6.23): la compuerta de la acción (A) y la temperatura por la tendencia de la
utilidad (B). El default no cambia; las dos piezas son locales y generales (los mismos argumentos en
todos los mundos)."""
from __future__ import annotations

import copy
import pathlib
import sys

import numpy as np

from bioelastic.mundo.agente import Agente
from bioelastic.mundo.cerebro import CerebroTasas
from bioelastic.mundo.genoma import Genoma
from bioelastic.mundo.pong import VERSIONES, AgentePong, ConfigPong, jugar
from bioelastic.mundo.senales import Emocion

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "experiments"))


def _g():
    return Genoma.defecto().valores()


# ---------------------------------------------------------------------- B: temperatura por la tendencia
def test_temperatura_default_sigue_el_nivel_de_la_valencia():
    g = _g()
    e = Emocion(g)
    for _ in range(3000):
        e.paso(-0.2, 0.0)
    t = g.temperatura * np.exp(g.k_temp_valencia * max(-e.v, 0.0) * 5.0 - g.k_temp_activacion * e.a)
    assert abs(e.temperatura() - float(np.clip(t, 0.05, 3.0))) < 1e-12
    assert e.temperatura() > g.temperatura * 1.5      # deuda constante: la temperatura queda alta


def test_temperatura_por_tendencia_vuelve_a_la_base_con_utilidad_constante():
    """Una utilidad negativa pero constante (deuda con una política que funciona) no sube la temperatura
    a la larga; una caída de la utilidad sí."""
    g = _g()
    e = Emocion(g, tendencia=1000.0)
    for _ in range(30000):
        e.paso(-0.2, 0.0)
    base = g.temperatura * np.exp(-g.k_temp_activacion * e.a)
    assert abs(e.temperatura() - base) < 0.01
    assert e.v < -0.15                              # la valencia sigue sintiendo la deuda
    for _ in range(300):
        e.paso(-1.0, 0.0)                           # la utilidad cae
    assert e.temperatura() > base * 1.3


def test_temperatura_por_tendencia_no_cambia_ganancia_ni_umbrales():
    a, b = Emocion(_g()), Emocion(_g(), tendencia=3000.0)
    rng = np.random.default_rng(0)
    for _ in range(2000):
        r, x = float(rng.normal()), float(abs(rng.normal()))
        a.paso(r, x)
        b.paso(r, x)
    assert a.v == b.v and a.a == b.a
    assert a.ganancia() == b.ganancia() and a.umbral(1.0) == b.umbral(1.0)


# ---------------------------------------------------------------------- A: compuerta de la acción
def _cerebro(**kw):
    rng = np.random.default_rng(0)
    return CerebroTasas(12, 3, _g(), rng, semilla=0, sentidos=np.arange(10), **kw)


def test_default_sin_compuerta_de_la_accion():
    c = _cerebro()
    assert c.ca is None and "ganancia_accion" not in c.cuenta


def _vivir_pasos(c, n, delta, E=0.7):
    x = np.linspace(0, 1, 12)
    for _ in range(n):
        c.resultado(0, True, 0.0, E=E)
        c.percibir(x, None)
        c.aprender(delta, 1.0)
        c.actuar(np.zeros(3), 0.5)


def test_compuerta_de_la_accion_abierta_en_el_periodo_critico_y_despues_decae():
    c = _cerebro(compuerta_accion={"umbral": 9.0, "n0": 100.0}, periodo_critico=50)
    _vivir_pasos(c, 50, 0.01)
    assert c.ca["G"] == 1.0
    _vivir_pasos(c, 400, 0.01)                      # sin sorpresas ni hambre: la ganancia baja
    assert c.ca["G"] < 0.25
    G = c.ca["G"]
    _vivir_pasos(c, 1, 1.0)                         # un error de TD inesperado la abre
    assert c.ca["G"] == 1.0 and G < 1.0


def test_compuerta_de_la_accion_abre_con_la_necesidad_de_energia():
    c = _cerebro(compuerta_accion={"umbral": 9.0, "n0": 100.0}, periodo_critico=10)
    _vivir_pasos(c, 600, 0.01, E=0.7)
    assert c.ca["G"] < 0.2
    _vivir_pasos(c, 5, 0.01, E=0.1)                 # hambre
    assert c.ca["G"] > 0.9


def test_compuerta_de_la_accion_escala_el_cambio_del_actor_y_del_critico():
    """Con la misma historia, el cambio de los pesos del actor y del crítico es G veces el del default."""
    a = _cerebro()
    b = _cerebro(compuerta_accion={"umbral": 9.0, "n0": 100.0}, periodo_critico=10)
    for c in (a, b):
        _vivir_pasos(c, 300, 0.01)
    b.W_a.w, b.w_c.w = a.W_a.w.copy(), a.w_c.w.copy()
    b.W_a.eleg, b.w_c.eleg, b.phi = a.W_a.eleg.copy(), a.w_c.eleg.copy(), a.phi.copy()
    wa, wc = a.W_a.w.copy(), a.w_c.w.copy()
    a.aprender(0.01, 1.0)
    b.aprender(0.01, 1.0)
    G = b.ca["G"]
    assert 0 < G < 1
    da, db = a.W_a.w - wa, b.W_a.w - wa
    m = np.abs(db) > 0
    assert m.any() and np.allclose(db[m], G * da[m])
    assert np.allclose((b.w_c.w - wc)[np.abs(b.w_c.w - wc) > 0], G * (a.w_c.w - wc)[np.abs(b.w_c.w - wc) > 0])


# ---------------------------------------------------------------------- agentes y mundos
def test_default_de_pong_no_cambia_con_las_opciones_apagadas():
    cfg = ConfigPong()
    r0 = jugar(AgentePong(cfg, 3), cfg, 3, 1500)
    VERSIONES["_prueba_apagadas"] = dict(compuerta_accion=None, tendencia=0.0)
    try:
        r1 = jugar(AgentePong(cfg, 3, "_prueba_apagadas"), cfg, 3, 1500)
    finally:
        del VERSIONES["_prueba_apagadas"]
    assert r0["eventos"] == r1["eventos"] and r0["gasto"] == r1["gasto"]


def test_versiones_de_la_regulacion():
    import exp_regulacion as ER
    assert ER.version("rga_u9_n1000") == {"compuerta_accion": {"umbral": 9, "n0": 1000}}
    assert ER.version("rgb_3000") == {"tendencia": 3000.0}
    assert ER.version("rgab_u4_n300_t1000") == {"compuerta_accion": {"umbral": 4, "n0": 300}, "tendencia": 1000.0}
    assert ER.version("default") is None
    f = {"compuerta_accion": {"umbral": 9, "n0": 1000}, "tendencia": 3000.0}
    assert ER.version("rgab", f) == f and ER.version("rga", f) == {"compuerta_accion": f["compuerta_accion"]}
    ER.registrar(["rgab_u4_n300_t1000"])
    try:
        ag = AgentePong(ConfigPong(), 0, "rgab_u4_n300_t1000")
        assert ag.emo.tendencia == 1000.0 and ag.red.ca["n0"] == 300.0
    finally:
        del VERSIONES["rgab_u4_n300_t1000"]


def test_w4_pasa_la_tendencia_al_agente_y_la_compuerta_al_cerebro():
    import exp_necesidad as EN
    d = copy.deepcopy(EN.diseno())
    d.update(compuerta_accion={"umbral": 9.0, "n0": 1000.0}, tendencia=3000.0,
             eta_modos=0.3, eps_modos=0.3)
    f = EN.fabrica("rgab", 0, d, 3)
    assert f.tendencia == 3000.0
    from bioelastic.mundo.agente import n_entrada
    red = f(n_entrada(3), 7, _g(), np.random.default_rng(0))
    assert red.ca is not None and red.ca["umbral"] == 9.0
    ag = Agente(semilla=0, K=3, tendencia=f.tendencia)
    assert ag.emo.tendencia == 3000.0
    assert Agente(semilla=0, K=3).emo.tendencia == 0.0


def test_los_bancos_no_tienen_actor_critico_ni_temperatura():
    """El acierto en línea de los bancos no depende de A ni de B: el código de los bancos no usa el
    cerebro del mundo ni la Emocion (la red de los bancos es la misma por construcción)."""
    txt = (RAIZ / "experiments" / "exp_externo.py").read_text()
    assert "bioelastic.mundo" not in txt and "Emocion" not in txt and "CerebroTasas" not in txt


def test_el_examen_unico_acepta_las_dos_piezas():
    """examen.py (README 5.9) pasa el cerebro a pong.VERSIONES y a la condición de W4: la compuerta de la
    acción llega al cerebro y la tendencia a la Emocion del agente, en Pong, en los juegos y en W4; en los
    bancos, sin equivalente, quedan «no aplica»."""
    import examen as EX
    import exp_necesidad as EN
    c = {"nombre": "_prueba_rg", "cerebro": {"compuerta_accion": {"umbral": 9, "n0": 1000}, "tendencia": 3000.0}}
    v = EX.registrar_version(c)
    try:
        ag = AgentePong(ConfigPong(), 0, v)
        assert ag.emo.tendencia == 3000.0 and ag.red.ca["n0"] == 1000.0
    finally:
        del VERSIONES[v]
    d = copy.deepcopy(EX.diseno_w4())
    spec = {"periodo_critico": "crianza", "salida": "logodds", "eta": "eta_modos", "modos": "eps_modos",
            **c["cerebro"]}
    EN.CONDICIONES["_prueba_rg"] = ("completa", "alostatica_informacion", spec)
    try:
        f = EN.fabrica("_prueba_rg", 0, d, 3)
        from bioelastic.mundo.agente import n_entrada
        assert f.tendencia == 3000.0 and f(n_entrada(3), 7, _g(), np.random.default_rng(0)).ca is not None
    finally:
        del EN.CONDICIONES["_prueba_rg"]
    cr = EX.criterios()
    assert EX.externo_aprendiz(c, "smnist_mir", cr) is None
