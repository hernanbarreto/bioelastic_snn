"""Las piezas que se confirman sobre la 0.8.0, apagadas: cada interruptor cambia solo lo suyo, y encendidas, juntas y de a una, Python y Rust dan la misma vida."""
import numpy as np
import pytest
import test_version08 as V

from bioelastic.mundo.cerebro import resolver

EJES = {"marco_ejes": ((0, 2),)}
PIEZAS = {"duda": {"marco_duda": True}, "grupo": {"marco_grupo": True}, "pobre": {"examen": {"pobre": True}}, "curiosa": {"examen": {"curiosa": True}}, "cuna": {"cuna": True},
          "menos": {"examen": {"despierta": False, "copia": False}}, "arreglos": {"examen": {"corta": True, "solo_aprende": True}}, "insiste": {"examen": {"insiste": True}}}
DONDE = {"pobre": "suficiencia", "corta": "suficiencia", "curiosa": "ramas", "copia": "ramas", "despierta": "ramas", "insiste": "ramas", "solo_aprende": "sueno"}


def juntas(*n: str) -> dict:
    """Los argumentos de varias piezas a la vez: las del examen van en un solo diccionario."""
    out, e = {}, {}
    for x in n:
        out.update({k: v for k, v in PIEZAS[x].items() if k != "examen"})
        e.update(PIEZAS[x].get("examen", {}))
    return {**out, "examen": e} if e else out


@pytest.mark.parametrize("pieza", DONDE)
def test_cada_interruptor_cambia_solo_lo_suyo(pieza):
    vale = pieza not in ("copia", "despierta")
    base, con = resolver(EJES), resolver({**EJES, "examen": {pieza: vale}})
    assert con == {**base, DONDE[pieza]: {**base[DONDE[pieza]], pieza: vale}}


@pytest.mark.parametrize("n", [*((x,) for x in PIEZAS), tuple(PIEZAS)], ids=lambda n: "+".join(n))
def test_iguales_en_el_nucleo(n):
    V._sin_nucleo()
    X, C = V._corto()
    X.CONDICIONES["e2"] = juntas(*n)
    a, b = X.vivir("corto", "e2", 5, C), X.vivir_nucleo("corto", "e2", 5, C)
    assert V._vida(a) == V._vida(b)


def test_sin_la_copia_gasta_menos():
    """El primer bloque que mejora se paga solo con la copia."""
    from bioelastic.mundo.ramas import Ramas
    from bioelastic.mundo.suficiencia import Suficiencia
    for copia in (True, False):
        r, s = Ramas([np.ones((2, 2))], 4, practica=True, directa=True, reconoce="ver", contrasta=True, copia=copia), Suficiencia()
        s.es_mejor = True
        assert r.paso(s, False, False)[0] == (r.n if copia else 0)
