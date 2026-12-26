"""Versión nueva (regla 9 de README 2.5): los tres resultados del juicio y el default sin tocar."""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
import exp_version as XV  # noqa: E402


def test_juicio_de_la_regla_9():
    r = np.random.default_rng(0).normal(0, 1, 200)
    r -= r.mean()
    j = lambda m, s, n=200: XV.juicio(m + s * r[:n], 14.0, 0.1, 0.95)["juicio"]  # noqa: E731
    assert j(0.0, 1.0) == "no daña" and j(-0.5, 1.0) == "no daña"      # una pérdida menor no veta
    assert j(-3.0, 1.0) == "daña"
    assert j(-1.3, 8.0) == "faltan vidas"


def test_el_default_de_la_version_es_el_default():
    import exp_pong as XP
    a = XV.vida_pong("default", 3, pasos=3000)
    b = XP.una_vida("default", 3, 3000, 10000, False, desde=50000, fija=50000)
    for k in ("sesion", "E_final", "spikes_por_paso", "serie"):
        np.testing.assert_equal(a[k], b[k])
    assert a["cuenta"]["pasos_dormido"] == 0


def test_cada_pieza_apagada_deja_al_default_bit_a_bit():
    from bioelastic.mundo.juegos import AgenteCerebro, vivir
    from bioelastic.mundo.pong import VERSIONES
    mod, cfg, mundo = XV.JUEGOS["montana"]

    def vida(**kw):
        VERSIONES["prueba_version"] = kw
        ag = AgenteCerebro(mod.Interfaz, 4, "prueba_version")
        r = vivir(ag, mundo(cfg(), 4), 5000)
        return r["E_final"], r["spikes_por_paso"], ag.red.W_a.w.copy(), ag.red.red.W[1].copy()

    base = vida()
    for kw in (dict(explorar=0.0, silencio=True), dict(sueno=None), dict(sueno=None, explorar=0.0, silencio=False)):
        np.testing.assert_equal(vida(**kw), base)


def test_la_version_junta_con_una_pieza_sin_actuar_es_la_otra_sola():
    """Sin sondas el sueño no hace nada: junta es el silencio solo, bit a bit. Las dos piezas no se pisan."""
    from bioelastic.mundo.juegos import AgenteCerebro, vivir
    from bioelastic.mundo.pong import VERSIONES
    mod, cfg, mundo = XV.JUEGOS["carro"]
    sin_sondas = {**XV.PIEZAS["junta"], "sueno": {**XV.SUENO["sueno"], "n_sonda": 10**9}}
    R = []
    for kw in (sin_sondas, XV.PIEZAS["silencio"]):
        VERSIONES["prueba_version"] = kw
        ag = AgenteCerebro(mod.Interfaz, 4, "prueba_version")
        r = vivir(ag, mundo(cfg(), 4), 5000)
        R.append((r["episodios"], r["E_final"], ag.red.W_x.copy(), ag.red.W_a.w.copy()))
    np.testing.assert_equal(R[0], R[1])


def test_la_version_junta_duerme_y_explora():
    from bioelastic.mundo.genoma import Genoma
    from bioelastic.mundo.cerebro import CerebroTasas
    kw = {**XV.PIEZAS["junta"], "sueno": {**XV.SUENO["sueno"], "theta_on": -1.0, "n_ausente": 1}}
    c = CerebroTasas(10, 3, Genoma.defecto().valores(), np.random.default_rng(0), semilla=0, sentidos=np.arange(8), **kw)
    r = np.random.default_rng(1)
    for t in range(2500):
        x = np.zeros(10)
        x[r.integers(8)] = 1.0
        c.resultado(int(r.integers(4)), True, 0.0, E=0.7)      # la energía llena: ratos seguros
        c.percibir(x, None)
        c.aprender(0.0, 1.0)
        c.actuar(np.zeros(3), 0.5)
    assert c.cuenta["pasos_dormido"] > 0 and np.abs(c.W_x).sum() > 0
    assert np.isfinite(c.W_a.w).all() and np.isfinite(c.W_x).all()
