"""Sacar cada pieza del default (registro 6.38): qué hace cada interruptor."""
import pathlib
import sys

import numpy as np
import pytest
from bases import SIN_RAMAS

from bioelastic.dendritas.repaso import HipocampoEpisodico
from bioelastic.mundo import Genoma
from bioelastic.mundo import pong as P
from bioelastic.mundo.cerebro import SACABLES, SUENO_DEFECTO, CerebroTasas

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))

G = Genoma.defecto().valores()


def _red(**kw):
    """Sin ramas: sin reactivación no se combina con las ramas."""
    return CerebroTasas(6, 3, G, np.random.default_rng(0), sentidos=np.arange(4), **{**SIN_RAMAS, "periodo_critico": 100, **kw})


def _vivir(c, E=0.5, pasos=700):
    """Un flujo fijo de percepciones y premios, con la energía impuesta: el gasto no cambia lo que viene."""
    rng = np.random.default_rng(1)
    for t in range(pasos):
        x = np.r_[rng.random(4), 0.7, 1.0]
        c.resultado(int(x[0] * 4) if t else 0, t > 0, 0.0, E=E)
        c.percibir(x, None)
        c.aprender(float(rng.normal()), 1.3)
        c.actuar(np.zeros(3), 0.5)
    return c


def _iguales(a, b, exacto=True):
    A, B = ([*c.red.W[1:], *c.red.b[1:], c.W_a.w, c.w_c.w] for c in (a, b))
    return all(np.array_equal(x, y) if exacto else np.allclose(x, y, atol=1e-3) for x, y in zip(A, B))


@pytest.fixture(scope="module")
def base():
    return _vivir(_red())


def test_todas_las_piezas_se_pueden_sacar_y_un_nombre_errado_avisa(base):
    for p in SACABLES:
        c = _vivir(_red(sin=(p,)), pasos=120)
        assert all(np.isfinite(w).all() for w in c.red.W[1:])
    assert _iguales(base, _vivir(_red(sin=())))
    with pytest.raises(ValueError):
        _red(sin=("otra",))
    with pytest.raises(ValueError):
        _red(sin=("modos_2",), ocultas=(8,))


def test_sin_reactivar_aprende_lo_mismo_y_gasta_menos(base):
    """La segunda propagación repite cuentas ya hechas: entre percibir y aprender no cambia ningún peso."""
    c = _vivir(_red(sin="reactivacion"))
    assert _iguales(base, c) and base.cuenta["sondas"] > 0
    assert c.cuenta["syn_red"] == base.cuenta["syn_red"] and c.cuenta["spk_percibir"] == base.cuenta["spk_percibir"]
    assert c.cuenta["spk_aprender"] < 0.5 * base.cuenta["spk_aprender"]


def test_sin_rafaga_aprende_lo_mismo_y_cada_unidad_paga_solo_sus_eventos(base):
    c = _vivir(_red(sin="rafaga"))
    assert _iguales(base, c, exacto=False)
    assert c.cuenta["spk_percibir"] == pytest.approx(0.4 * base.cuenta["spk_percibir"], rel=0.01)


def test_sin_sesgos_quedan_en_cero(base):
    assert all(np.abs(b).max() > 0 for b in base.red.b[1:])
    assert all((b == 0).all() for b in _vivir(_red(sin="sesgos")).red.b[1:])


def test_sin_modos_en_una_capa_los_otros_circuitos_nacen_iguales():
    a, b = _red(), _red(sin="modos_1")
    assert sorted(b.vm.circ) == [2, 3] and all(np.array_equal(a.vm.circ[l].H, b.vm.circ[l].H) for l in (2, 3))
    assert _iguales(_vivir(_red(modos=0.0)), _vivir(_red(sin=("modos_1", "modos_2", "modos_salida"))))


def test_lo_que_el_actor_y_el_critico_no_leen_no_pesa(base):
    c = _vivir(_red(sin="rasgos_critico"))
    assert (c.w_c.w[:, 6:] == 0).all() and np.abs(c.W_a.w[:, 6:]).max() > 0
    c = _vivir(_red(sin="rasgos_actor"))
    assert (c.W_a.w[:, 6:] == 0).all() and np.abs(c.w_c.w[:, 6:]).max() > 0
    c = _vivir(_red(sin="no_sensorial"))
    assert (c.phi[4:6] == 0).all() and (c.W_a.w[:, 4:6] == 0).all() and (base.phi[4:6] > 0).all()


def test_la_compuerta_sin_cada_necesidad():
    def p(sin=(), E=0.5, aprendiendo=False, balance=0.0, error=0.4):
        c = _red(sin=sin)
        c.cuenta["pasos"], c.aprendiendo, c.balance, c.error = 101, aprendiendo, balance, error
        return c.probabilidad_evento(0.0, E)
    h = 2 * (G.E_eq - 0.5) / G.E_eq
    assert p() == pytest.approx(h) and p(aprendiendo=True) == 1.0
    assert p("energia") == pytest.approx(0.2) and p("energia", E=-5.0) == pytest.approx(0.2)
    assert p("informacion", E=1.0, aprendiendo=True) == 0.0 and p("informacion") == pytest.approx(h)
    assert p(("energia", "informacion"), E=-5.0, aprendiendo=True) == 0.0
    assert p("modo", E=1.0, aprendiendo=True) == pytest.approx(0.2)
    assert p(E=1.0, balance=-0.01) == 1.0 and p("prevista", E=1.0, balance=-0.01) == pytest.approx(0.2)


def test_sin_norma_el_paso_no_mira_la_percepcion_de_ahora():
    c = _red(sin="norma_paso")
    _vivir(c, pasos=5)
    n = c._norma0
    assert _vivir(c, pasos=50)._norma0 == n > 1.0


def test_los_genes_llegan_al_agente_de_los_juegos_y_al_de_w4(monkeypatch):
    import examen as EX
    import exp_necesidad as XN
    monkeypatch.setitem(P.VERSIONES, "_sin_emocion", {"genes": {"k_temp_valencia": 0.0, "k_temp_activacion": 0.0, "k_plast_activacion": 0.0}})
    ag = P.AgentePong(P.ConfigPong(), 0, "_sin_emocion")
    ag.emo.v, ag.emo.a = -0.8, 2.0
    assert ag.emo.temperatura() == 0.5 and ag.emo.ganancia() == 1.0 and ag.g.lam == G.lam
    d = EX.condicion_w4({"cerebro": {"genes": {"lam": 0.0, "eta_critico": 0.0}}}, "_sin_traza")
    r = XN.vida("_sin_traza", 15999, {**d, "horizonte": 300})
    assert r["vida"] == 300 and np.isfinite(r["pred_real_acierto"])


def test_las_partes_del_hipocampo_se_sacan():
    x = np.full((1, 20), 0.5)
    def ver(**k):
        h = HipocampoEpisodico(20, 0, **k)
        for y in (0, 0, 1):
            h.observar(x, np.array([y]))
        return h
    h = ver()
    assert (h.confirmados, h.refutados, h.n_episodios()) == (1, 1, 2)
    h = ver(separacion=False)
    assert (h.confirmados, h.refutados, h.n_episodios()) == (1, 1, 2) and next(iter(h.indice)) == bytes([128] * 20)
    h = ver(indice=False)
    assert (h.confirmados, h.refutados, h.n_episodios(), len(h.indice)) == (0, 0, 3, 0)
    c = _red(sueno={**SUENO_DEFECTO, "prioridad": False, "theta_ctx": 1e9})
    assert c.hip.prioridad is False and c.hip.theta_ctx == 1e9
