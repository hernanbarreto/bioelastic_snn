"""Sin evidencia no se declara conforme (suficiencia.py, evidencia): donde no hay energía que contar aprende aparte, y al volver repone lo que estaba."""
from __future__ import annotations

import numpy as np
import pytest

from bioelastic.mundo.cerebro import CerebroTasas
from bioelastic.mundo.genoma import Genoma
from bioelastic.mundo.suficiencia import Suficiencia

RECUERDOS = {"maximo": 8, "reconoce": "ver", "practica": True, "directa": True, "contrasta": True, "vuelve": True, "mejora": True}
JUEGO, NUEVO = ((0, 1, 2), (0, 1, 2)), ((3, 4, 5), (2, 0, 1))


def test_un_rato_es_el_doble_de_lo_que_suele_pasar_entre_dos_consecuencias():
    s = Suficiencia(evidencia=True)
    for t in range(4000):
        s.paso(0.5 if t % 40 == 0 else -0.01, 0.01)
    espera = next(k for k in range(1, 1000) if s.a_oscuras())
    assert 60 <= espera + 39 <= 100


def _red(evidencia: bool) -> CerebroTasas:
    return CerebroTasas(10, 3, Genoma.defecto().valores(), np.random.default_rng(4), semilla=4, sentidos=np.arange(8), sueno=None, periodo_critico=200,
                        suficiencia={"evidencia": evidencia}, ramas=RECUERDOS)


def _ver(red, lineas, simbolos, n: int, E: float | None) -> None:
    """Una secuencia que se repite: cada línea anuncia el símbolo que viene."""
    for t in range(n):
        x = np.zeros(10)
        x[lineas[t % len(lineas)]] = 1.0
        red.percibir(x, None)
        red.aprender(0.0, 1.0)
        red.resultado(simbolos[t % len(lineas)], True, 1.0, E=E)


def _que_sabe(evidencia: bool = True, practicando: bool = False) -> CerebroTasas:
    red = _red(evidencia)
    _ver(red, *JUEGO, 3000, 1.0)
    red.suf.cerrada, red.suf.premio, red.suf.intervalo, red.suf.hace = True, 1.0, 50, 0          # lo que sabe le alcanza
    red.ram.guardar(True)
    if practicando:
        _ver(red, *JUEGO, 5, 1.0)
    assert red.ram.practicando == practicando
    return red


def _pesos(red) -> list[np.ndarray]:
    return [w.copy() for w in red.ram.R[0].pesos]


def _iguales(a, b) -> bool:
    return all(np.array_equal(x, y) for x, y in zip(a, b))


@pytest.mark.parametrize("practicando", [False, True])
def test_a_oscuras_aprende_aparte_y_al_volver_repone_la_que_estaba(practicando):
    red = _que_sabe(practicando=practicando)
    sabia, e0 = _pesos(red), red.cuenta["eventos"]
    _ver(red, *NUEVO, 1500, None)
    assert red.cuenta["eventos"] - e0 > 1300 and red.error < 0.4 and not red.sabe
    assert _iguales(sabia, _pesos(red))
    _ver(red, *JUEGO, 1, 1.0)
    assert red.suf.cerrada and red.ram.actual is red.ram.R[0] and _iguales(sabia, red.sinapsis_de_rama()) and len(red.ram.R) == 2


def test_sin_la_pieza_en_reposo_no_aprende_nada():
    red = _que_sabe(evidencia=False)
    e0 = red.cuenta["eventos"]
    _ver(red, *NUEVO, 1500, None)
    assert red.cuenta["eventos"] == e0 and red.error > 0.4


def test_otra_vez_a_oscuras_sigue_en_lo_que_habia_aprendido():
    red = _que_sabe()
    _ver(red, *NUEVO, 4000, None)
    _ver(red, *JUEGO, 2500, 1.0)
    _ver(red, *NUEVO, 60, None)
    assert red.ram.actual is red.ram.R[1] and not red.suf.cerrada and red.error < 0.6


def test_si_a_oscuras_ve_lo_mismo_no_guarda_otra():
    red = _que_sabe()
    red.ram.R[0].rango = 0.5
    sabia = _pesos(red)
    _ver(red, *JUEGO, 1000, None)
    _ver(red, *JUEGO, 1, 1.0)
    assert len(red.ram.R) == 1 and _iguales(sabia, red.sinapsis_de_rama())


def test_donde_hay_energia_es_la_misma_red():
    a, b = _red(False), _red(True)
    for red in (a, b):
        for t in range(1500):
            x = np.zeros(10)
            x[t % 8] = 1.0
            red.percibir(x, None)
            red.aprender(0.1 * (t % 3 - 1), 1.0)
            red.resultado(t * 7 % 4, True, 0.5, E=1.0 + 0.1 * (t % 5 == 0))
    assert a._syn == b._syn and _iguales(a.sinapsis_de_rama(), b.sinapsis_de_rama())
