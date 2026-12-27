"""Etapa 5, octava prueba (séptima en sus criterios): el sueño con repaso generativo en el cerebro del mundo
(bioelastic/mundo/cerebro.py, CerebroTasas(sueno=...)) y su experimento en W4
(experiments/exp_necesidad.py: su, su_<r>, validar_olvido_su, calibrar_su, veredicto_su)."""
import json
import os
import pathlib
import sys

import numpy as np

from bioelastic.mundo import Genoma
from bioelastic.mundo.cerebro import CerebroTasas

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "experiments"))
os.environ.setdefault("NECESIDAD", "3")
import exp_necesidad as X  # noqa: E402

CRIT = RAIZ / "results" / "mundo" / "criterios_necesidad_su.json"


def _cerebro(sueno=None, semilla=0):
    g = Genoma.defecto().valores()
    return CerebroTasas(17, 7, g, np.random.default_rng(semilla), semilla=semilla, periodo_critico=10 ** 9,
                        compuerta="siempre", sueno=sueno)


def _vivir(cb, pasos, semilla=1):
    rng = np.random.default_rng(semilla)
    acts = []
    for t in range(pasos):
        x = (rng.random(17) < 0.3).astype(float)
        cb.resultado(int(rng.integers(4)), True, 0.5, E=0.5)
        cb.percibir(x, None)
        cb.aprender(0.1, 1.0)
        acts.append(cb.actuar(np.zeros(7), 1.0))
    return acts


def test_sin_suenos_el_cerebro_es_el_mismo():
    a = _cerebro()
    b = _cerebro({"k": 3, "umbral": 1e12, "repasos_por_unidad": 2})
    assert _vivir(a, 300) == _vivir(b, 300)
    for l in range(1, a.red.L + 1):
        assert np.array_equal(a.red.W[l], b.red.W[l]) and np.array_equal(a.red.b[l], b.red.b[l])
    assert b.cuenta["suenos"] == 0 and len(b.hip.asambleas) > 0


def test_dormida_la_red_espera_no_percibe_y_repasa():
    cb = _cerebro({"k": 3, "umbral": 5, "repasos_por_unidad": 4, "repasos_por_paso": 3, "n_min": 2})
    _vivir(cb, 60)
    assert cb.cuenta["suenos"] > 0 and cb.cuenta["repasos"] > 0
    # forzar un sueño y verificar la conducta dormida
    while not cb.durmiendo:
        _vivir(cb, 1, semilla=cb.cuenta["pasos"])
    spk0 = cb.cuenta["spk_percibir"]
    W0 = [w.copy() for w in cb.red.W[1:]]
    wa0 = cb.W_a.w.copy()
    p0 = cb.pendientes
    cb.resultado(0, True, 0.5, E=0.5)            # un paso de sueño: repasa
    assert cb.pendientes == max(0, p0 - 3)
    if cb.durmiendo:
        cb.percibir(np.ones(17), None)
        assert cb.cuenta["spk_percibir"] == spk0       # sin percepción
        assert cb.actuar(np.zeros(7), 1.0) == 0          # espera
        cb.aprender(1.0, 1.0)
        assert np.array_equal(cb.W_a.w, wa0)           # el actor no aprende
    assert any(not np.array_equal(w, v) for w, v in zip(W0, cb.red.W[1:]))
    assert cb.cuenta["spk_sueno"] > 0 and cb.cuenta["syn_sueno"] > 0
    assert cb.cuenta["pasos_dormido"] > 0


def test_una_vida_corta_con_sueno_registra_su_costo():
    d = json.loads(CRIT.read_text())["diseno"]
    d["horizonte"] = 1500
    d["crianza"] = dict(d["crianza"], pasos=500)
    d["sueno"] = dict(d["sueno"], umbral=5)
    r = X.vida("su_2", 3, d)
    assert r["vida"] > 0 and r["suenos"] > 0 and r["repasos"] > 0
    assert 0 < r["fraccion_dormido"] < 1 and r["energia_sueno"] > 0
    assert r["energia_aprender"] >= r["energia_sueno"]
    assert r["asambleas"] >= 1


def test_criterios_del_sueno_en_w4_son_los_preinscritos():
    c = json.loads(CRIT.read_text())
    assert c["semillas_medicion"] == list(range(2242, 2514))
    assert c["validez"]["semillas"] == list(range(520, 580)) and c["validez"]["margen_caida"] == 0.1
    assert c["calibracion"]["semillas"] == list(range(580, 600))
    assert set(c["validez"]["semillas"]).isdisjoint(c["calibracion"]["semillas"])
    assert c["margenes"] == {"vida": 0.1, "anticipacion": 0.03}
    lo = json.loads((RAIZ / "results" / "mundo" / "criterios_necesidad_lo.json").read_text())["diseno"]
    assert {k: v for k, v in c["diseno"].items() if k != "sueno"} == lo
    assert X.CONDICIONES["su"][2]["sueno"] == "sueno_mundo"


def test_el_hipocampo_guardado_en_disco_conserva_sus_episodios():
    """Los episodios están por el id de su asamblea, que al volver del disco es otro."""
    import pickle

    from bioelastic.dendritas.repaso import HipocampoEpisodico
    rng = np.random.default_rng(0)
    h = HipocampoEpisodico(12, 3)
    for k in range(200):
        h.observar(rng.random((1, 12)), np.array([k % 3]))
    q = pickle.loads(pickle.dumps(h))
    assert sum(len(v) for v in q.episodios.values()) == sum(len(v) for v in h.episodios.values()) > 0
    assert [len(q.validos(a)) for a in q.asambleas] == [len(h.validos(a)) for a in h.asambleas]
    X = rng.random((60, 12))
    for x in X:
        for z in (h, q):
            z.observar(x[None], np.array([1]))
    assert [[e.x.tobytes() for e in q.validos(a)] for a in q.asambleas] == [[e.x.tobytes() for e in h.validos(a)] for a in h.asambleas]
