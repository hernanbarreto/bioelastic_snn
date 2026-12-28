"""Sacar cada pieza del default (README 6.38): qué hace cada interruptor, y la regla con que se decide."""
import json
import pathlib
import sys

import numpy as np
import pytest

from bioelastic.dendritas.repaso import HipocampoEpisodico
from bioelastic.mundo import Genoma
from bioelastic.mundo import pong as P
from bioelastic.mundo.cerebro import DEFECTO_040, SACABLES, CerebroTasas

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "experiments"))
import exp_necesaria as N  # noqa: E402

G = Genoma.defecto().valores()


def _red(**kw):
    """Sobre la 0.4.0: sin reactivación no se combina con las ramas."""
    return CerebroTasas(6, 3, G, np.random.default_rng(0), sentidos=np.arange(4), **{**DEFECTO_040, "periodo_critico": 100, **kw})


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


def test_los_genes_llegan_al_agente_de_los_juegos_y_al_de_w4():
    P.VERSIONES["_nec_prueba"] = N.cerebro("emocion")
    try:
        ag = P.AgentePong(P.ConfigPong(), 0, "_nec_prueba")
    finally:
        del P.VERSIONES["_nec_prueba"]
    ag.emo.v, ag.emo.a = -0.8, 2.0
    assert ag.emo.temperatura() == 0.5 and ag.emo.ganancia() == 1.0 and ag.g.lam == G.lam
    r = N.vida("w4", "traza_critico", 15999, pasos=300)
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
    c = _red(sueno={**N.cerebro("sueno_prioridad")["sueno"], "theta_ctx": 1e9})
    assert c.hip.prioridad is False and c.hip.theta_ctx == 1e9


def test_las_condiciones_se_construyen_y_las_semillas_no_se_pisan():
    C = N.criterios()
    for c, k in C["condiciones"].items():
        kw = dict(k["cerebro"])
        kw.pop("genes", None)
        _red(**kw)
        assert set(k["mundos"]) <= set(C["semillas"]["entera"]) and k["saca"]
        assert set(k.get("si_dana", [])) | set(k.get("par", [])) <= set(C["condiciones"])
    S = C["semillas"]
    for m, (a, b) in S["entera"].items():
        assert S["ampliada"][m][0] == a >= 16000 and b < S["ampliada"][m][1] <= S["red_reducida"].get(m, [17000])[0]
    assert all(15000 <= a < b <= 16000 for a, b in S["piloto"].values())
    assert set(S["red_reducida"]) & {"smnist_mir", "pmnist_agem"} == set()      # enmienda 2: ahí las dos redes serían la misma
    R = S["red_reducida"]
    assert max(b for m, (_, b) in R.items() if m not in N.DESAFIOS) <= S["partes"]["carro"][0] < S["partes"]["carro"][1] <= R["desafios"][0]
    assert R["desafios"][1] <= R["calle"][0] < R["calle"][1] <= min(a for k in ("desafios_piezas", "confirmacion") for a, _ in S[k].values())
    assert max(b for _, b in S["desafios_piezas_ampliada"].values()) <= min(a for a, _ in S["confirmacion"].values())


def test_el_tamano_alcanza_para_demostrar_que_no_se_pierde_nada():
    T = N.tabla_potencia()
    informadas = {f"{m}:{x}" for m, xs in N.criterios()["medidas"]["informadas"].items() for x in xs}
    assert all(v2[0] >= 0.8 for c, v in T.items() if c not in informadas for k, v2 in v.items() if k.startswith("n"))
    assert N.potencia(0.109, 0.0198, 320, 0.978) >= 0.8         # la tasa final de Pong, en la red reducida
    x = np.random.default_rng(0).normal(0, 7400, (4000, 100))
    simulada = np.mean([N.juzgar(d, np.zeros(100), 2860, 0.978)["juicio"] == "no pierde" for d in x])
    assert simulada == pytest.approx(T["w4:vida"]["n100"][0], abs=0.02)


def test_cerca_del_techo_manda_el_error():
    C = N.criterios()
    assert N.margen(C, "pong:tasa_final", 0.96) == pytest.approx(0.02)
    assert N.margen(C, "smnist_mir:final", 0.80) == pytest.approx(0.08)
    assert N.margen(C, "w4:anticipacion", 0.95) == pytest.approx(0.025) and N.margen(C, "w4:anticipacion", 0.90) == 0.03
    assert N.margen(C, "w4:vida", 28600.0) == pytest.approx(2860) and N.margen(C, "carro:gasto", -9e-4) == pytest.approx(9e-5)


def test_el_veredicto():
    C = N.criterios()
    def J(**k):
        no = {x: {"juicio": "no pierde"} for x in ("vida", "anticipacion", "anticipacion_inicial", "reglas_nuevas", "gasto")}
        return {"w4": {**no, **{x: {"juicio": v} for x, v in k.items()}}}
    assert N.veredicto(J(), C) == "sobra" and N.veredicto(J(), C, "corta") == "faltan vidas"
    assert N.veredicto(J(gasto="pierde"), C) == "hace falta" == N.veredicto(J(vida="pierde"), C, "corta")
    assert N.veredicto(J(vida="en duda"), C) == "faltan vidas"
    # enmienda 2: con una pérdida demostrada, aunque sea menor que el margen, la pieza queda
    k = J()
    k["w4"]["gasto"]["ic"] = [-3.0, -1.0]
    assert N.veredicto(k, C) == "queda" and N.veredicto(k, C, "corta") == "faltan vidas"
    r = np.random.default_rng(0)
    b = r.normal(100, 5, 50)
    assert N.juzgar(b - 20 + r.normal(0, 3, 50), b, 10, 0.978)["juicio"] == "pierde"
    j = N.juzgar(b - 4 + r.normal(0, 3, 50), b, 10, 0.978)
    assert j["juicio"] == "no pierde" and j["pierde_menos_que_el_margen"]
    assert N.juzgar(b[:4] + [30, -30, 30, -40], b[:4], 10, 0.978)["juicio"] == "en duda"


def test_la_red_reducida_junta_las_que_sobran():
    C = N.criterios()
    k = N.fijar_reducida(["reactivacion", "reactivacion_rafaga", "modo", "temperatura"], C)
    assert k["piezas"] == ["reactivacion_rafaga", "modo", "temperatura"]
    assert k["cerebro"] == {"sin": ["modo", "rafaga", "reactivacion"], "genes": C["condiciones"]["temperatura"]["cerebro"]["genes"]}
    with pytest.raises(ValueError):
        N.fijar_reducida(["una_capa", "una_capa_32"], C)
