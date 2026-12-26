"""Modo de bajo consumo (candidata, línea de energía): CerebroTasas(bajo_consumo=...)."""
import json
import pathlib
import sys

import numpy as np
import pytest

from bioelastic.mundo import Genoma
from bioelastic.mundo.cerebro import CerebroTasas

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "experiments"))
import exp_bajo_consumo as B  # noqa: E402

G = Genoma.defecto().valores()


def _red(**kw):
    return CerebroTasas(6, 3, G, np.random.default_rng(0), sentidos=np.arange(4), **kw)


def _vivir(c, E, pasos=600):
    rng = np.random.default_rng(1)
    for _ in range(pasos):
        c.resultado(int(rng.integers(4)), True, 0.0, E=E)
        c.percibir(rng.random(6), None)
        c.actuar(np.zeros(3), 0.5)
    return c


def test_con_la_energia_llena_es_el_default_bit_a_bit():
    a, b = _vivir(_red(), G.E_eq), _vivir(_red(bajo_consumo={"kappa": 1.0}), G.E_eq)
    assert b.red.umbral == 0.0
    assert all(np.array_equal(a.red.W[l], b.red.W[l]) for l in a.capas)
    assert a.cuenta["spk_percibir"] == b.cuenta["spk_percibir"]


def test_la_deuda_sube_el_umbral_y_baja_los_spikes():
    a, b = _vivir(_red(), -5.0), _vivir(_red(bajo_consumo={"kappa": 1.0, "tau": 100.0}), -5.0)
    assert b.red.umbral == pytest.approx(1.0, abs=0.01)
    assert b.cuenta["spk_percibir"] < 0.9 * a.cuenta["spk_percibir"]
    e = b.red.forward(np.full(4, 0.5, np.float32))
    b.red.umbral = 0.0
    e0 = b.red.forward(np.full(4, 0.5, np.float32))
    assert (e[1] < e0[1]).all()                         # todas las ocultas de la primera capa bajan


def test_al_salir_de_la_deuda_vuelve():
    b = _vivir(_red(bajo_consumo={"kappa": 1.0, "tau": 50.0}), -5.0, 300)
    b.balance = 0.0
    b._E_prev = G.E_eq
    assert _vivir(b, G.E_eq, 1000).red.umbral < 1e-6


def test_el_control_fijo_no_mira_la_energia():
    assert _vivir(_red(bajo_consumo={"kappa": 0.7, "fijo": True}), G.E_eq).red.umbral == 0.7


def test_condiciones_y_criterios():
    c = json.loads(B.CRIT.read_text())
    assert [B.cerebro(n)["bajo_consumo"]["kappa"] for n in c["calibracion"]["grilla"]] == [0.5, 1.0, 2.0]
    assert B.cerebro("chico20") == {"ocultas": (20, 20)} and B.cerebro("default") == {}
    assert c["medicion"]["w4"] == [4672, 4771]
