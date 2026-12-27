"""Hipocampo con tope (candidata; bioelastic/dendritas/tope.py): apagado es el sueño del default, y con tope la memoria no crece."""
import pathlib
import sys

import numpy as np
import pytest

from bioelastic.dendritas.repaso import SuenoPorNecesidad
from bioelastic.dendritas.tope import bytes_corteza
from bioelastic.mundo import pong as P
from bioelastic.mundo.cerebro import SUENO_DEFECTO

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
NEUTRO = {"tope": None, "fundir": False, "revisar": "sondas", "reloj": "eventos"}


def su(bytes_=10_000, n=12, **ac):
    return SuenoPorNecesidad(n, 0, theta_on=0.02, muestras=4, memoria="episodica", por_asamblea=50, n_dg=512, k_dg=16,
                             margen_fiel=1e9, bytes_corteza=bytes_, acotado=ac)


def ver(s, X, y, err=0.5):
    for x, c in zip(X, y):
        s.vigilia(x[None], np.array([c]))
        s.hip.error_real([c], [err])


def nube(centro, m, rng, n=12, ancho=0.15):
    mu = np.zeros(n)
    mu[centro] = 0.8
    return np.clip(mu + ancho * rng.standard_normal((m, n)), 0, 1)


def test_con_todo_apagado_es_el_sueno_del_default_en_pong():
    R = []
    for ac in (None, NEUTRO):
        s = dict(SUENO_DEFECTO, theta_on=-1.0, **({} if ac is None else {"acotado": ac}))      # duerme en cada rato seguro
        P.VERSIONES["prueba_tope"] = {"sueno": s}
        ag = P.AgentePong(P.ConfigPong(), 5, "prueba_tope")
        r = P.jugar(ag, P.ConfigPong(), 5, 6000, serie=2500)
        R.append((r["eventos"], r["E_final"], r["serie"], ag.red.red.W[3].tolist(), ag.red.cuenta["pasos_dormido"],
                  ag.red.cuenta["spk_sonda"]))
    del P.VERSIONES["prueba_tope"]
    assert R[0] == R[1]


def test_con_todo_apagado_es_el_sueno_del_default_en_los_bancos():
    import examen as EX
    import exp_externo as XE
    rng = np.random.default_rng(1)
    X = np.concatenate([nube(c % 12, 200, rng) for c in range(8)]).astype(np.float32)
    y = np.repeat(np.arange(8) % 4, 200)
    R = []
    for ac in ({}, {"acotado": NEUTRO}):
        net = XE.construir("h3c_lo_vm_se", [12, 16, 4], {"eta": 0.3, "eps": 0.3, **EX.hp_sueno(), **ac}, 0)
        for i in range(0, len(y), 10):
            net.train_batch(X[i:i + 10], y[i:i + 10])
        R.append((net.W[1].copy(), net.sueno.repasos, net.sueno.vig.muestras_sonda))
    assert R[0][1] > 0 and R[0][1:] == R[1][1:] and np.array_equal(R[0][0], R[1][0])


def test_la_memoria_nunca_pasa_el_tope_ni_en_una_vida_que_abre_contextos_sin_parar():
    rng = np.random.default_rng(0)
    s = su(4000, tope=1.0)
    for t in range(60):
        ver(s, nube(t % 12, 40, rng, ancho=0.1 + 0.002 * t), np.full(40, t % 3))
        assert s.hip.bytes_memoria() <= 4000
    assert s.hip.contextos_abiertos > 10 and s.hip.soltados > 0
    libre = su(4000, tope=None)
    for t in range(60):
        ver(libre, nube(t % 12, 40, rng, ancho=0.1 + 0.002 * t), np.full(40, t % 3))
    assert libre.hip.bytes_memoria() > 4000


def test_suelta_primero_lo_que_la_corteza_demostro_sostener_y_deja_el_piso():
    rng = np.random.default_rng(0)
    s = su(10**9, tope=1.0, fundir=False)
    ver(s, nube(0, 40, rng), np.zeros(40, int))
    ver(s, nube(6, 40, rng), np.ones(40, int))
    firme, floja = s.hip.asambleas
    s.hip.pruebas[id(firme)] = 9
    eps, otros = (s.hip.episodios[id(a)] for a in (firme, floja))
    n_firme, n_floja = len(eps), len(otros)
    for _ in range(20):
        s.hip._soltar_uno()
    assert len(otros) == n_floja and len(eps) == n_firme - 20
    s.hip.limite = 1
    while any(len(v) > 4 for v in s.hip.episodios.values()):
        assert s.hip._soltar_uno()
        assert all(len(v) >= 4 for v in s.hip.episodios.values())


def test_consolidada_es_la_que_aguanta_ausente_y_no_la_recien_aprendida():
    rng = np.random.default_rng(0)
    s = su(10**9, tope=1.0, fundir=False)
    ver(s, nube(0, 40, rng), np.zeros(40, int), err=0.0)
    ver(s, nube(6, 40, rng), np.ones(40, int), err=0.0)
    h, a, b = s.hip, *s.hip.asambleas
    s.vig.sondear(h, lambda X, y: np.zeros(len(y)))
    assert h.pruebas == {}                          # la corteza las acierta, pero las dos están presentes: no prueba nada
    ver(s, nube(6, 200, rng), np.ones(200, int), err=0.0)
    a.ref = 0.0
    for k in range(3):
        s.vig.sondear(h, lambda X, y: np.zeros(len(y)))
        assert h.pruebas[id(a)] == k + 1 and id(b) not in h.pruebas
    assert h._peso(a) == 0.25 and h._peso(b) == 1.0
    s.vig.sondear(h, lambda X, y: np.ones(len(y)))
    assert h.pruebas[id(a)] == 0


def test_los_refutados_salen_antes():
    rng = np.random.default_rng(0)
    s = su(10**9, tope=1.0)
    X = nube(0, 30, rng)
    ver(s, X, np.zeros(30, int))
    a = s.hip.asambleas[0]
    s.hip.episodios[id(a)][7].refutado = True
    s.hip._soltar_uno()
    assert len(s.hip.episodios[id(a)]) == 29 and not any(e.refutado for e in s.hip.episodios[id(a)])


@pytest.mark.parametrize("fundir", [True, False])
def test_un_contexto_que_vuelve_se_reconoce(fundir):
    rng = np.random.default_rng(0)
    s = su(10**9, tope=None, fundir=fundir)
    for t in range(12):                             # dos lugares que se turnan, el mismo símbolo
        ver(s, nube(0 if t % 2 == 0 else 6, 60, rng), np.zeros(60, int))
    h = s.hip
    assert h.contextos_abiertos >= 4
    if fundir:
        assert h.fundidas == h.contextos_abiertos - 1 and len(h.asambleas) == 2
        assert all(len(h.episodios[id(a)]) <= 50 for a in h.asambleas)
        assert {id(e) for L in h.episodios.values() for e in L} == {id(e) for e in h.indice.values()}
    else:
        assert h.fundidas == 0 and len(h.asambleas) == h.contextos_abiertos + 1


def test_dormida_revisa_con_el_repaso_sin_sondear():
    rng = np.random.default_rng(0)
    s = su(10**9, tope=None, fundir=False)
    ver(s, nube(0, 40, rng), np.zeros(40, int))
    ver(s, nube(6, 300, rng), np.ones(300, int))
    a = s.hip.asambleas[0]
    a.ref = 0.0
    llamadas = []

    def error(X, y):
        llamadas.append(len(y))
        return np.full(len(y), 0.9)
    assert s.vig.sondear(s.hip, error)
    n = len(llamadas)
    assert not s.vig.rechequear(error)              # sin repasos no hay noticias: sigue
    for _ in range(12):
        X, y = s.generar(20)
        s.hip.repaso_error(np.zeros(20))
        if s.vig.rechequear(error):
            break
    assert s.vig.N <= s.vig.theta_off and len(llamadas) == n


def test_el_reloj_sondea_menos_cuando_la_corteza_deja_de_cambiar_y_vuelve_si_cambia():
    v = su(10**9, reloj="cambio").vig
    cuenta = lambda c, n: sum(v.vigilia(1, c) for _ in range(n))  # noqa: E731
    al_principio, quieta, despues = cuenta(1.0, 5000), cuenta(0.05, 5000), cuenta(1.0, 5000)
    assert al_principio == 50 and quieta <= 5 and despues >= 45


def test_opciones_desconocidas_fallan():
    with pytest.raises(ValueError):
        su(1, techo=3)
    with pytest.raises(ValueError):
        SuenoPorNecesidad(4, 0, acotado={})


def test_el_tope_sale_de_los_pesos_de_la_corteza():
    P.VERSIONES["prueba_tope"] = {"sueno": {**SUENO_DEFECTO, "acotado": {"tope": 1.0}}}
    red = P.AgentePong(P.ConfigPong(), 0, "prueba_tope").red
    del P.VERSIONES["prueba_tope"]
    assert red.hip.limite == bytes_corteza(red.red) == 4 * (19 * 32 + 32 * 32 + 32 * 4 + 68)


def test_brazos_de_la_curva(monkeypatch):
    import exp_tope as T
    monkeypatch.setattr(T, "crit", lambda c=T.crit(): {**c, "fijado": {"reloj": "eventos", "suelta": "firme"}})
    B = T.brazos_banco("smnist_mir")
    assert set(B) == {"hoy", "tope1", "mitad", "cuarto", "decimo", "mitad_azar", "cuarto_azar", "decimo_azar"}
    assert B["hoy"] is None and "tope" not in B["tope1"] and B["decimo"]["tope"] * 1913640 == pytest.approx(47320)
    assert set(T.brazos_banco("pmnist_agem")) == {"hoy", "tope1", "mitad", "cuarto", "decimo", "decimo_azar"}
