"""Repasar sin dormir (candidata; bioelastic/dendritas/goteo.py)."""
import numpy as np
import pytest

from bioelastic.dendritas.goteo import Goteo
from bioelastic.mundo import desafios as D
from bioelastic.mundo.cerebro import SUENO_DEFECTO
from bioelastic.mundo.pong import VERSIONES


@pytest.fixture
def versiones():
    antes = dict(VERSIONES)
    yield VERSIONES
    VERSIONES.clear()
    VERSIONES.update(antes)


def _red(versiones, sueno, semilla=4, juego="pong", **kw):
    versiones["r"] = dict(sueno=sueno, **kw)
    return D.agente(semilla, "r"), D.MundoDesafios([{"juego": juego, "pasos": 90000}], semilla)


def _jugar(ag, m, pasos, hacer=None):
    o = m.observar()
    for _ in range(pasos):
        a = ag.paso(o)
        o = m.paso(a, ag.spikes, ag.sinapsis)
        if hacer:
            hacer()


def _pesos(r):
    return [w.copy() for w in (r.W_a.w, r.w_c.w, *r.red.W[1:], *r.red.b[1:])]


def test_la_tasa_sube_con_el_olvido_baja_sin_el_y_en_calma_es_cero():
    g = Goteo(1.0, 8.0, por_paso=4, tope=100)
    tasas = []
    for N in (0.0, 0.05, 0.05, 0.05, 0.05, 0.05, 0.015, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0):
        g.sonda(N, 0.02, 0.01)
        tasas.append(g.rho)
    assert tasas == [0, 1, 2, 4, 8, 8, 8, 4, 2, 1, 0.5, 0.25, 0.125, 0]
    g.evento(1000)
    assert g.toca() == 0
    g.rho = 0.5
    assert [(g.evento(), g.toca())[1] for _ in range(6)] == [0, 1, 0, 1, 0, 1]
    g.rho = 8.0
    g.evento(5)
    assert [g.toca() for _ in range(11)] == [4] * 10 + [0]              # la cuota se paga de a poco
    g.rho, g.al_maximo = 8.0, 100
    g.cuota = 100.0
    assert [g.toca(h) for h in (0.0, 0.125, 0.2, 1.0)] == [4, 2, 0, 0]    # con menos reserva paga menos
    g.al_maximo = 100
    assert g.sonda(0.05, 0.02, 0.01) and g.rho == 4.0 and g.al_maximo == 0      # repasar no lo repara: se habitúa


def test_sin_olvido_la_vida_es_la_que_no_duerme_y_con_olvido_no_para(versiones):
    """Con rho en 0, los pesos son los del default que todavía no durmió. Con olvido repasa y no deja de percibir ni de actuar."""
    R = []
    for s in (SUENO_DEFECTO, {**SUENO_DEFECTO, "goteo": True}):
        ag, m = _red(versiones, {**s, "theta_on": 9.0})                  # sin alarma: ni un repaso, y las mismas sondas
        _jugar(ag, m, 1500)
        assert ag.red.cuenta["repasos"] == 0
        R.append(_pesos(ag.red))
    assert all(np.array_equal(a, b) for a, b in zip(*R))
    r = ag.red
    m.j.m.E = 0.7
    r.balance = 0.0
    r.got.rho, r.got.cuota = 2.0, 0.0
    r.got.sonda = lambda *a: False                                       # que la sonda no la mueva
    e0, ps = r.cuenta["eventos"], []

    def ver():
        m.j.m.E, r.balance = 0.7, 1.0
        ps.append((r.pred.copy(), r.durmiendo))
    _jugar(ag, m, 300, ver)
    assert r.cuenta["pasos_dormido"] == 0 and not any(d for _, d in ps) and np.ptp([p for p, _ in ps], axis=0).max() > 0
    assert abs(r.cuenta["repasos"] - 2 * (r.cuenta["eventos"] - e0)) <= 10 and r.cuenta["repasos"] > 100


def test_con_hambre_se_debe_y_despues_se_paga(versiones):
    ag, m = _red(versiones, {**SUENO_DEFECTO, "goteo": True})
    _jugar(ag, m, 1200)
    r = ag.red
    r.got.rho, r.got.cuota, r.got.sonda = 1.0, 0.0, lambda *a: False

    def pobre():
        m.j.m.E = 0.1
    m.j.m.E = 0.1
    _jugar(ag, m, 100, pobre)
    n, debe = r.cuenta["repasos"], r.got.cuota
    assert debe > 20 and n == 0

    def rica():
        m.j.m.E, r.balance = 0.7, 1.0
    rica()
    _jugar(ag, m, 60, rica)
    assert r.cuenta["repasos"] > n + 20 and r.got.cuota < 3


def test_en_reposo_termina_lo_pendiente_y_queda_en_calma(versiones):
    ag, m = _red(versiones, {**SUENO_DEFECTO, "goteo": True}, suficiencia=True, ramas=dict(maximo=4, donde="accion"), periodo_critico=0)
    _jugar(ag, m, 1500)
    r = ag.red
    r.ram.minimo = 10 ** 9
    r.ram.guardar(True)
    r.suf.premio, r.suf.costo, r.suf.cerrada, r.suf.A, r.suf.h = 0.15, 0.1, True, 0.0, 1e9
    w = _pesos(r)
    r.got.rho = r.got.cuota = 0.0

    def rica():
        m.j.m.E, r.balance = 0.7, 1.0
    rica()
    _jugar(ag, m, 300, rica)
    assert all(np.array_equal(a, b) for a, b in zip(w, _pesos(r)))        # sin olvido pendiente no se mueve nada
    r.got.rho = 2.0
    r.sn.vig.sondear = lambda *a: setattr(r.sn.vig, "N", 0.0)             # la sonda dice que ya está
    _jugar(ag, m, 1200, rica)
    q = r.cuenta["repasos"]
    assert q > 100 and r.got.rho == 0.0 and r.sabe
    assert np.array_equal(w[0], r.W_a.w) and not np.array_equal(w[2], r.red.W[1])           # movió la corteza y no la acción
    _jugar(ag, m, 300, rica)
    assert r.cuenta["repasos"] == q


def test_lo_que_el_hipocampo_no_cobraba(versiones):
    """La cuenta se lleva siempre; se paga solo si se pide, y entonces el mundo cobra eso y nada más."""
    X = {}
    for c in (False, True):
        ag, m = _red(versiones, {**SUENO_DEFECTO, "cobra_hipocampo": c})
        _jugar(ag, m, 60)
        X[c] = ag.red
    a, b = X[False], X[True]
    assert a.hip_sin_cobrar == b.hip_sin_cobrar and a.hip.guardados == a.hip.n_episodios() > 0
    s, y = b.hip_sin_cobrar["spk_giro"], b.hip_sin_cobrar["syn_guardar"]
    assert s == round(b.k_spk * 16) * b.cuenta["eventos"] and 17 * b.hip.guardados <= y <= 40 * b.hip.guardados
    assert b.cuenta["spk_aprender"] - a.cuenta["spk_aprender"] == s and b.cuenta["syn_red"] - a.cuenta["syn_red"] == y
    assert D.agente(0, "sin_sueno").red.hip_sin_cobrar["spk_giro"] == 0


def test_opciones_malas(versiones):
    for s in ({**SUENO_DEFECTO, "goteo": {"inicial": 0.0}}, {**SUENO_DEFECTO, "goteo": True, "reposo": True}):
        with pytest.raises(ValueError):
            _red(versiones, s, suficiencia=True)
