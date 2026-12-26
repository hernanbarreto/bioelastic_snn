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
