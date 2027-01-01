"""Qué líneas son de la misma cosa, por grupo (marco.py: marco_grupo y efecto_grupo). Apagado no cambia nada; en Python y en Rust, la misma vida."""
import os
import pathlib
import sys

import numpy as np
import pytest

from bioelastic.mundo.marco import MarcoPropio

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))


def _marco(**k):
    """Una cosa en las líneas 0 a 2 y otra en 3 a 5. Nunca se vieron encendidas juntas la 2 y la 3, y por azar quedaron algo atadas."""
    m = MarcoPropio(6, 3, [(0, 2)], onda=4, **k)
    for a, d in ((0, -1), (2, 1)):
        for c in (0, 3):
            for i in range(3):
                if 0 <= i + d < 3:
                    m.S[a, c + i, c + i + d] = 0.9
    m.S[2, 2, 3] = m.S[0, 3, 2] = 0.4
    m.juntas[:3, 3:] = m.juntas[3:, :3] = True
    m.juntas[2, 3] = m.juntas[3, 2] = False
    m.W[0] = [-1, 0, 1, 5, 6, 7]
    m.visto[:] = 50
    return m


def test_la_onda_no_pasa_a_otra_cosa():
    a, b = _marco(), _marco(grupo=True)
    for m in (a, b):
        m._ondear(1)
    assert not np.array_equal(a.W[0, 3:], [5, 6, 7])                # de a pares, la onda tira de la otra cosa
    assert np.array_equal(b.W[0], [-1, 0, 1, 5, 6, 7])              # por grupo, cada mapa queda como estaba
    assert b.otra_cosa(2, 3) and b.otra_cosa(3, 2) and not b.otra_cosa(1, 2) and not b.otra_cosa(3, 4)


@pytest.mark.parametrize("efecto,lee", [(False, 2), (True, 1)])
def test_lee_lo_que_se_movio_aunque_recien_empiece(efecto, lee):
    """La línea 4 pasa a la 3: el acto fue para atrás. A la vez se apaga la 2, que es de otra cosa y por las coordenadas está más cerca."""
    m = _marco(efecto=efecto)
    m.juntas[:] = False
    m.lenta[0] = [0, 2, 4.5, 5, 6, 7]
    m.obedece[0, 3] = 1.0
    m.antes = np.isin(np.arange(6), (2, 4))
    z = np.arange(6) == 3
    m._comparar(z, np.flatnonzero(z))
    assert [e[1] for e in m.efectos] == [lee]


def test_lo_viejo_sirve_para_leer():
    """Con la duda solo para leer, `juntas` empieza de nuevo y el efecto se lee igual bien."""
    for duda, lee in (("", 2), ("lee", 1)):
        m = _marco(duda=duda)
        m.juntas[2, 3] = m.juntas[3, 2] = True
        m.otra_situacion()
        assert not m.juntas.any()
        m.lenta[0], m.obedece[0, 3], m.antes, z = [0, 2, 4.5, 5, 6, 7], 1.0, np.isin(np.arange(6), (2, 4)), np.arange(6) == 3
        m._comparar(z, np.flatnonzero(z))
        assert [e[1] for e in m.efectos] == [lee]


def test_lo_viejo_vale_mientras_explique():
    """Al abrir otra rama, `juntas` queda en duda. Se sueltan solo los pares que no dejan de dónde vino lo que se encendió."""
    m = _marco(duda="todo")
    m.otra_situacion()
    ve = lambda *q: m.ver(np.isin(np.arange(6), q).astype(float), 0)  # noqa: E731
    ve(1, 4)
    ve(0, 3)                                                       # las dos cosas se movieron: 1 a 0 y 4 a 3
    assert m.juntas[0, 4] and m.juntas[3, 1] and not m.juntas[0, 1]
    ve(5)                                                          # 5 pudo venir de la 3; la 0 es de otra cosa
    assert m.juntas[5, 0]
    ve(0)                                                          # en otro juego, la 5 y la 0 son lugares de la misma cosa
    assert not m.juntas[5, 0] and m.juntas[5, 1]


@pytest.mark.parametrize("grupos", [{}, {"marco_grupo": True}, {"efecto_grupo": True}, {"marco_duda": "todo"}, {"marco_duda": "lee"}, {"marco_grupo": True, "marco_duda": "lee"}])
def test_iguales_en_el_nucleo(grupos):
    if os.environ.get("OPENBLAS_CORETYPE") != "Haswell":
        pytest.skip("pide OPENBLAS_CORETYPE=Haswell")
    from bioelastic.mundo import nucleo
    if nucleo.shutil.which("cargo") is None and not nucleo._SO.exists():
        pytest.skip("sin núcleo")
    from test_version07 import _corto, _vida
    X, C = _corto()
    X.CONDICIONES["_grupo"] = {**X.CONDICIONES["hr_todo"], **grupos}
    a, b = (_vida(f("corto", "_grupo", 5, C)) for f in (X.vivir, X.vivir_nucleo))
    assert a == b
    if "marco_duda" not in grupos or "marco_grupo" in grupos:      # en esta vida corta la duda no tiene qué corregir
        assert (a == _vida(X.vivir_nucleo("corto", "hr_todo", 5, C))) == (not grupos)
