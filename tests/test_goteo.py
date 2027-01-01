"""Repasar sin dormir (candidata; CerebroTasas(sueno={..., "goteo": True})): la misma alarma del olvido, sin bloque."""
import numpy as np
import pytest
from bases import QUIETA

from bioelastic.mundo import desafios as D
from bioelastic.mundo.cerebro import SUENO_DEFECTO
from bioelastic.mundo.pong import VERSIONES

GOTA = {**SUENO_DEFECTO, "goteo": True}


@pytest.fixture
def versiones():
    antes = dict(VERSIONES)
    yield VERSIONES
    VERSIONES.clear()
    VERSIONES.update(antes)


def _red(versiones, sueno, semilla=4, **kw):
    versiones["r"] = dict(QUIETA, sueno=sueno, **kw)
    return D.agente(semilla, "r"), D.MundoDesafios([{"juego": "pong", "pasos": 90000}], semilla)


def _jugar(ag, m, pasos, E=None, hacer=None):
    """Con E, la energía queda fija en ese valor."""
    def fija():
        if E is not None:
            m.j.m.E, m.j.o = E + m.j.m.cfg.basal, m.j.o._replace(E=E)
            m._obs = m._obs._replace(E=E)
    fija()
    for _ in range(pasos):
        a = ag.paso(m.observar())
        m.paso(a, ag.spikes, ag.sinapsis)
        fija()
        if hacer:
            hacer()


def _pesos(r):
    return [w.copy() for w in (r.W_a.w, r.w_c.w, *r.red.W[1:], *r.red.b[1:])]


def _alarma(r, revisiones):
    """Suena la alarma; la revisión dice que está reparado a la enésima vez."""
    r._alarma, r._repasos_alarma, r._chequeo = True, 0, 0
    quedan = [revisiones]

    def rechequear(_):
        quedan[0] -= 1
        return quedan[0] <= 0
    r.sn.vig.rechequear = rechequear


def test_sin_alarma_la_vida_es_la_misma(versiones):
    R = []
    for s in (SUENO_DEFECTO, GOTA):
        ag, m = _red(versiones, {**s, "theta_on": 9.0})
        _jugar(ag, m, 1500)
        assert ag.red.cuenta["repasos"] == 0 and ag.red.cuenta["sondas"] > 5
        R.append(_pesos(ag.red))
    assert all(np.array_equal(a, b) for a, b in zip(*R))


def test_con_alarma_repasa_viviendo_hasta_reparar_y_en_calma_no(versiones):
    ag, m = _red(versiones, {**GOTA, "theta_on": 9.0})
    _jugar(ag, m, 1200)
    r = ag.red
    _alarma(r, 6)
    vio = []
    _jugar(ag, m, 40, 0.7, lambda: vio.append((r.durmiendo, r.pred.copy(), r.cuenta["repasos"], r.cuenta["eventos"])))
    assert not any(v[0] for v in vio) and r.cuenta["pasos_dormido"] == 0 and np.ptp([v[1] for v in vio], axis=0).max() > 0
    assert [v[2] for v in vio[:12]] == [min(120, 10 * (i + 1)) for i in range(12)]           # 10 por paso, y revisa cada 20
    assert vio[-1][2] == 120 and not r._alarma and vio[-1][3] > vio[0][3] + 10               # reparado, para; y nunca dejó de aprender


def test_gasta_solo_lo_que_sobra(versiones):
    ag, m = _red(versiones, {**GOTA, "theta_on": 9.0})
    _jugar(ag, m, 1200)
    r = ag.red
    for E, m_paso in ((0.7, 10), (0.69125, 5), (0.68, 0), (-3.0, 0)):             # hambre 0, 0.025, más de 0.05 y deuda
        _alarma(r, 10 ** 6)
        n = r.cuenta["repasos"]
        _jugar(ag, m, 5, E)
        assert r.cuenta["repasos"] - n == 5 * m_paso and r._alarma


def test_si_repasar_no_repara_se_habitua_en_el_tope(versiones):
    ag, m = _red(versiones, {**GOTA, "theta_on": 9.0, "max_repasos": 100})
    _jugar(ag, m, 1200)
    r = ag.red
    veces = []
    r.sn.vig.habituar = lambda: veces.append(1)
    _alarma(r, 10 ** 6)
    _jugar(ag, m, 30, 0.7)
    assert r.cuenta["repasos"] == 100 and veces == [1] and not r._alarma


def test_en_reposo_termina_lo_pendiente_y_no_toca_la_accion(versiones):
    ag, m = _red(versiones, GOTA, suficiencia=True, ramas=dict(maximo=4, donde="accion"), periodo_critico=0)
    _jugar(ag, m, 1500)
    r = ag.red
    r.ram.minimo = 10 ** 9
    r.ram.guardar(True)
    r.suf.premio, r.suf.costo, r.suf.cerrada, r.suf.A, r.suf.h, r._alarma = 0.15, 0.1, True, 0.0, 1e9, False
    w = _pesos(r)
    _jugar(ag, m, 200, 0.7)
    assert all(np.array_equal(a, b) for a, b in zip(w, _pesos(r)))                # en calma, nada
    q = r.cuenta["repasos"]
    _alarma(r, 4)
    _jugar(ag, m, 200, 0.7)
    assert r.sabe and r.cuenta["repasos"] == q + 80 and np.array_equal(w[0], r.W_a.w) and not np.array_equal(w[2], r.red.W[1])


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
    versiones["sin_sueno"] = {**QUIETA, "sueno": None}
    assert D.agente(0, "sin_sueno").red.hip_sin_cobrar["spk_giro"] == 0


def test_opciones_malas(versiones):
    for s in ({**GOTA, "reserva": 0.0}, {**GOTA, "reposo": True}, {**GOTA, "seguro": False}):
        with pytest.raises(ValueError):
            _red(versiones, s, suficiencia=True)


@pytest.mark.parametrize("solo", [False, True])
def test_lo_que_ya_sabe_no_se_repasa(versiones, solo):
    """En reposo y con la alarma encendida. Con solo_aprende juega con la corteza guardada tal cual; sin él, se aleja de ella. Cuando vuelve a aprender, repasa."""
    ag, m = _red(versiones, {**GOTA, "theta_on": 9.0, "solo_aprende": solo}, suficiencia=True, ramas={"maximo": 8, "reconoce": "ver"})
    _jugar(ag, m, 4200, 0.7)
    r = ag.red
    r.suf.premio = max(r.suf.premio, 0.1)
    r.ram.guardar(True)
    r.suf.poner(True)
    assert r.sabe
    antes, n = [w.copy() for w in r.red.W[1:]], r.cuenta["repasos"]
    _alarma(r, 10 ** 6)
    _jugar(ag, m, 20, 0.7)
    assert r.sabe and (r.cuenta["repasos"] == n) is solo
    assert all(np.array_equal(a, b) for a, b in zip(antes, r.red.W[1:])) is solo
    r.suf.poner(False)
    _jugar(ag, m, 5, 0.7)
    assert r.cuenta["repasos"] > n
