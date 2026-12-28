"""Cuánto acierta una rama en lo suyo (acierta.py) y los recuerdos que lo juzgan (ramas.py, juzga)."""
from __future__ import annotations

import numpy as np
import pytest

from bioelastic.mundo.acierta import Acierta
from bioelastic.mundo.ramas import Ramas


def _vive(q: Acierta, p: float, n: int, r) -> int | None:
    """En cuántos resultados dejó de ser lo suyo, o None."""
    for i in range(n):
        if q.vive(bool(r.random() < p)):
            return i + 1
    return None


def test_lo_suyo_casi_nunca_deja_de_serlo():
    for p in (0.6, 0.75, 0.95):
        assert sum(_vive(Acierta(), p, 2000, np.random.default_rng(s)) is not None for s in range(20)) <= 1, p


def test_cuando_deja_de_servir_lo_nota_en_pocos_resultados():
    r, t = np.random.default_rng(0), []
    for _ in range(20):
        q = Acierta()
        assert _vive(q, 0.95, 200, r) is None
        t.append(_vive(q, 0.1, 60, r))
    assert None not in t and np.median(t) <= 12


def test_que_sea_mas_dificil_no_lo_hace_otro():
    n = 0
    for s in range(20):
        r, q = np.random.default_rng(s), Acierta()
        _vive(q, 0.95, 200, r)
        n += _vive(q, 0.7, 300, r) is not None
    assert n <= 2


def test_a_prueba_dos_fallos_no_descartan_a_la_que_acierta_casi_siempre():
    q = Acierta()
    _vive(q, 0.95, 300, np.random.default_rng(1))
    q.abre()
    assert [q.a_prueba(x) for x in (True,) * 8 + (False,)][-1] is not False
    q.abre()
    assert False in [q.a_prueba(False) for _ in range(6)]


def test_una_nueva_no_sirve_ni_deja_de_servir():
    q = Acierta()
    assert q.suya == 0.5 and not q.sirve
    assert _vive(q, 0.05, 400, np.random.default_rng(2)) is None and not q.sirve


def test_juzga_pide_lo_que_necesita():
    with pytest.raises(ValueError):
        Ramas([np.zeros(2)], 3, juzga=True)
