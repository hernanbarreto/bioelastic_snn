"""Compuerta del lado perceptivo (`ChainRule.credit`, encendida por defecto): la percepción
no aprende del posterior mientras la regla no explica los datos; mientras tanto, observa."""
import sys
from pathlib import Path

import numpy as np

from bioelastic.posterior import ChainRule

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))


def _oh(d):
    return np.eye(10)[d] * 0.999 + 0.0001


def _episodios(r, rng, n_ep):
    for _ in range(n_ep):
        n = int(rng.integers(1, 4)); A = rng.integers(10, size=n); B = rng.integers(10, size=n)
        digs = []; c = 0
        for a, b in zip(A, B):
            s = int(a + b + c); digs.append(s % 10); c = s // 10
        r.learn([_oh(a) for a in A], [_oh(b) for b in B], digs, c)


def test_regla_sin_aprender_cierra_el_credito_y_aprendida_lo_abre():
    r = ChainRule(seed=0)
    assert r.credit_gate is not None                        # encendida por defecto
    assert r.credit < 1e-3                                   # al nacer: casi uniforme
    _episodios(r, np.random.default_rng(0), 3000)
    assert r.confidence > 0.85                               # con el suavizado (alpha) de la tabla
    assert r.credit > 0.7


def test_sin_compuerta_credito_uno_y_misma_regla():
    a, b = ChainRule(seed=1), ChainRule(seed=1, credit_gate=None)
    assert b.credit == 1.0
    _episodios(a, np.random.default_rng(1), 200); _episodios(b, np.random.default_rng(1), 200)
    assert np.array_equal(a.T, b.T) and np.array_equal(a.E, b.E)   # la medida no toca la regla


def test_regla_al_azar_no_gana_confianza():
    """Con dígitos sin relación con lo percibido la regla no se vuelve segura: el crédito
    sigue cerrado."""
    r = ChainRule(seed=2)
    rng = np.random.default_rng(2)
    for _ in range(1500):
        n = int(rng.integers(1, 4))
        r.learn([_oh(int(x)) for x in rng.integers(10, size=n)], [_oh(int(x)) for x in rng.integers(10, size=n)],
                [int(x) for x in rng.integers(10, size=n)], int(rng.integers(2)))
    assert r.credit < 0.05


class _Per:
    def __init__(self):
        self.ensenadas, self.observadas = [], []

    def ensenar(self, img, sym):
        self.ensenadas.append(img)

    def observar(self, img):
        self.observadas.append(img)


def _correr_cadena(th, per, n_ep=30):
    import exp_integration3 as e3
    cc = e3.CreditoCadena(regla="aprendida", modo="muestreo", seed=0)
    rng = np.random.default_rng(3)
    for e in range(n_ep):
        cc.empezar(); th.reset()
        for i in range(2):
            p = np.full(10, 0.1)
            cc.cols.append(((f"a{e}{i}", f"b{e}{i}"), (p, p), int(rng.integers(10)), (0, 0), (0, 0)))
        cc._per = per
        cc.fin(th, int(rng.integers(2)))
    return cc


def test_cadena_con_regla_sin_aprender_solo_observa():
    per = _Per()
    cc = _correr_cadena(ChainRule(seed=0), per)
    assert len(per.ensenadas) == 0 and len(per.observadas) == 120
    assert cc.n["observadas"] == 120


def test_cadena_sin_compuerta_ensena_todo():
    per = _Per()
    _correr_cadena(ChainRule(seed=0, credit_gate=None), per)
    assert len(per.ensenadas) == 120 and len(per.observadas) == 0
