"""El sueño que restituye la actividad de la corteza (candidata; bioelastic/dendritas/restituir.py)."""
import pathlib
import sys

import numpy as np
import pytest
from bases import QUIETA

from bioelastic.dendritas.restituir import Restitucion
from bioelastic.dendritas.tope import ACOTADO
from bioelastic.mundo import desafios as D
from bioelastic.mundo.cerebro import SUENO_DEFECTO
from bioelastic.mundo.pong import VERSIONES

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))


@pytest.fixture
def versiones():
    antes = dict(VERSIONES)
    yield VERSIONES
    VERSIONES.clear()
    VERSIONES.update(antes)


def _jugar(ag, m, pasos, hacer=None):
    o = m.observar()
    for _ in range(pasos):
        a = ag.paso(o)
        o = m.paso(a, ag.spikes, ag.sinapsis)
        if hacer:
            hacer()


def _pesos(r):
    return [r.W_a.w, r.w_c.w, *r.red.W[1:], *r.red.b[1:]]


def _red(versiones, semilla=3, juego="carro", pasos=2500, sueno=None, **kw):
    versiones["r"] = dict(sueno={**SUENO_DEFECTO, "restituye": "todas", **(sueno or {})}, **{**QUIETA, "eta": 0.3, **kw})          # la tasa con que se midió la pieza
    ag, m = D.agente(semilla, "r"), D.MundoDesafios([{"juego": juego, "pasos": 90000}], semilla)
    _jugar(ag, m, pasos)
    return ag, m


def _dormir(r, repasos):
    r.pendientes = repasos
    while r.pendientes:
        r._dormir_paso()


def _todos(r):
    return [e for L in r.hip.episodios.values() for e in L if not e.refutado and e.h is not None]


def _lejos(r, eps, zona=slice(None)):
    A = [np.concatenate(r.red.forward((e.x / 255.0).astype(np.float32))[1:-1]) for e in eps]
    return float(np.mean([np.abs(e.h / 255.0 - a)[zona].mean() for e, a in zip(eps, A)]))


def test_guardar_la_actividad_no_cambia_la_vida_y_dormir_si(versiones):
    R = {}
    for k, extra in (("no", {}), ("todas", {"restituye": "todas"}), ("leidas", {"restituye": "leidas"})):
        versiones["r"] = dict(sueno={**SUENO_DEFECTO, **extra})
        ag, m = D.agente(5, "r"), D.MundoDesafios([{"juego": "carro", "pasos": 5000}], 5)
        _jugar(ag, m, 2500)
        assert ag.red.cuenta["pasos_dormido"] == 0
        a = [w.copy() for w in _pesos(ag.red)]
        _dormir(ag.red, 100)
        assert np.array_equal(a[0], ag.red.W_a.w) and np.array_equal(a[1], ag.red.w_c.w)       # la acción no cambia al dormir
        R[k] = a, [w.copy() for w in _pesos(ag.red)]
    for k in ("todas", "leidas"):
        assert all(np.array_equal(x, y) for x, y in zip(R["no"][0], R[k][0]))
        assert not np.array_equal(R["no"][1][2], R[k][1][2])
    assert D.agente(0, "default").red.rest is None


@pytest.mark.parametrize("ocultas", [(32, 32), (24, 24, 24, 24)])
@pytest.mark.parametrize("modo", ["todas", "ultima"])
def test_dormir_devuelve_la_actividad_de_entonces(versiones, modo, ocultas):
    """El sueño del default corre la actividad de las ocultas aunque repase lo que ya sabía. El que restituye la sostiene en las capas que
    restituye, con dos o con cuatro ocultas."""
    q = {}
    for k in (modo, None):
        ag, _ = _red(versiones, sueno={"restituye": modo}, ocultas=ocultas)
        r, E = ag.red, _todos(ag.red)
        capas = r.rest.capas
        act = lambda: [r.red.forward((e.x / 255.0).astype(np.float32)) for e in E]  # noqa: E731, B023
        antes = act()
        if k is None:
            r.rest = None
        _dormir(r, 3000)
        q[k] = [np.mean([np.abs(a[l] - b[l]).mean() for a, b in zip(antes, act())]) for l in capas]
    assert all(a < (0.7 if modo == "todas" else 0.9) * b for a, b in zip(q[modo], q[None]))      # sola, la última corre detrás de las de abajo


def test_lo_que_nadie_lee_queda_como_en_el_default(versiones):
    R = Restitucion([5, 4, 3, 2], "leidas")
    W = np.zeros((3, 7))
    W[:, 0] = 2.0                       # igual para todos los actos: no elige nada
    W[0, 1], W[1, 5] = 1.0, 0.5
    g = R.lectura([W, 0 * W])
    assert g[0] == 0 and g[1] == 1 and g[5] == 0.5 and np.count_nonzero(g) == 2

    class E:
        h = np.full(7, 255, np.uint8)
    e = [None, np.full(4, 0.25, np.float32), np.full(3, 0.5, np.float32), None]
    d0 = [None, np.full(4, 0.1, np.float32), np.full(3, 0.1, np.float32), None]
    d = R.deltas(list(d0), e, [E], g)
    assert np.allclose(d[1], [0.1, 0.75, 0.1, 0.1]) and np.allclose(d[2], [0.1, 0.5 * 0.5 + 0.05, 0.1])
    assert all(np.array_equal(a, b) for a, b in zip(R.deltas(list(d0), e, [None], g)[1:3], d0[1:3]))
    assert R.distancia(e, [E], g)[0] == pytest.approx((0.75 + 0.5 * 0.5) / 1.5)
    ag, _ = _red(versiones, sueno={"restituye": "leidas"}, suficiencia=True, ramas=dict(maximo=4, donde="accion"))
    r = ag.red
    r.ram.guardar(True)
    r.ram.R[0].pesos[0][:, r.n_entrada + 7] += [50.0, 0.0, 0.0]                     # solo la lee una rama guardada
    assert r._lectura().argmax() == 7


def test_en_reposo_se_renueva_y_a_prueba_no(versiones):
    ag, m = _red(versiones, suficiencia=True, ramas=dict(maximo=4, donde="accion"), periodo_critico=0)
    r = ag.red
    r.ram.minimo = 10 ** 9
    r.ram.guardar(True)
    r.suf.premio, r.suf.costo, r.suf.cerrada, r.suf.A, r.suf.h = 0.15, 0.1, True, 0.0, 1e9
    for e in _todos(r):
        e.h[:] = 0
    r.ram.prueba, r.ram.van = True, -1e9
    n = r.hip.n_episodios()
    _jugar(ag, m, 200)
    assert all(not e.h.any() for e in _todos(r))
    r.ram.prueba = False
    _jugar(ag, m, 200)
    frescos = [e for e in _todos(r) if e.h.any()]
    assert len(frescos) > 5 and _lejos(r, frescos) < 0.03 and r.hip.n_episodios() == n
    assert r.cuenta["pasos_dormido"] == 0


def test_la_memoria_cuenta_la_actividad_y_respeta_el_tope(versiones):
    b = {}
    for modo in (None, "ultima", "todas"):
        ag, _ = _red(versiones, sueno={"restituye": modo})
        h = ag.red.hip
        b[modo] = h.bytes_memoria()
        assert h.n_act == {None: 0, "ultima": 32, "todas": 64}[modo]
        assert b[modo] == b[None] + h.n_act * h.n_episodios()
    from bioelastic.dendritas.tope import bytes_corteza
    ag, m = _red(versiones, sueno={"acotado": dict(ACOTADO)}, pasos=100)
    r, maximo = ag.red, []
    _jugar(ag, m, 6000, lambda: maximo.append(r.hip.bytes_memoria()))
    assert 0.8 * bytes_corteza(r.red) < max(maximo) <= bytes_corteza(r.red) and r.hip.soltados > 0
    assert all(e.h is not None for L in r.hip.episodios.values() for e in L)            # también después de soltar y fundir
    _dormir(r, 200)
    assert r.cuenta["repasos_con_actividad"] == r.cuenta["repasos"] > 0


def test_con_la_sonda_olvidar_incluye_responder_distinto(versiones):
    ag, _ = _red(versiones, sueno={"sonda_actividad": True})
    r = ag.red
    r.sn.vig.sondear(r.hip, r._error_sonda)
    a = next(x for x in r.hip.maduras())
    X = r.hip.muestras_de(a, 4, np.random.default_rng(0))
    con = r._error_sonda(X, np.full(4, a.clase))
    r.rest.sonda = False
    sin = r._error_sonda(X, np.full(4, a.clase))
    d = [np.abs(e.h / 255.0 - np.concatenate(r.red.forward((e.x / 255.0).astype(np.float32))[1:-1])).mean() for e in r.hip.tocados]
    assert np.allclose(con - sin, d, atol=1e-6) and (con > sin).all()


def test_en_los_bancos(versiones):
    import examen as EX
    import exp_externo as XE
    rng = np.random.default_rng(1)
    mu = 0.8 * np.eye(12)
    X = np.concatenate([np.clip(mu[c % 12] + 0.15 * rng.standard_normal((200, 12)), 0, 1) for c in range(8)]).astype(np.float32)
    y = np.repeat(np.arange(8) % 4, 200)
    W = {}
    for k, extra in (("no", {}), ("todas", {"restituye": "todas"}), ("ultima", {"restituye": "ultima", "sonda_actividad": True})):
        net = XE.construir("h3c_lo_vm_se", [12, 16, 16, 4], {"eta": 0.3, "eps": 0.3, **EX.hp_sueno(), **extra}, 0)
        for i in range(0, len(y), 10):
            net.train_batch(X[i:i + 10], y[i:i + 10])
        assert net.sueno.repasos > 0
        W[k] = net.W[1].copy()
    assert not np.array_equal(W["no"], W["todas"])
    with pytest.raises(ValueError, match="lea"):
        XE.construir("h3c_lo_vm_se", [12, 16, 4], {"eta": 0.3, "eps": 0.3, **EX.hp_sueno(), "restituye": "leidas"}, 0)


def test_opciones_malas(versiones):
    for s in ({"restituye": "algunas"}, {"restituye": "todas", "memoria": "generativa"}):
        versiones["r"] = dict(sueno={**SUENO_DEFECTO, **s})
        with pytest.raises(ValueError):
            D.agente(0, "r")
